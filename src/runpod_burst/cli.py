#!/usr/bin/env python3
"""runpod-burst — Zero-dependency CLI for ephemeral RunPod GPU bursts.

Automates the full cloud compute loop from your local machine using ``runpodctl``
(v3.1.1+), ``ssh``, and ``rsync``:

  1. Provisions a GPU pod (or reuses ``--pod-id``) with direct SSH (``22/tcp``)
     and optional RunPod Network Volume, waiting until ``sshd`` answers.
  2. Syncs your project directory via ``rsync`` and uploads the lightweight
     worker + resumable queue runner into ``/workspace/.runpod-burst/``.
  3. Runs optional ``bootstrap_cmd`` and starts your command or sequential
     job queue detached via ``nohup setsid``.
  4. Streams live logs (``Ctrl+C`` detaches safely; re-attach anytime).
  5. Pulls configured output directories + ``manifest.json`` back via ``rsync``.
  6. Applies ``--on-finish`` (default: ``terminate`` for $0 ongoing billing;
     auto-downgrades to ``stop`` on failure), backed up by a pod-side ``EXIT``
     trap auto-stop delay if your local machine disconnects or sleeps.
"""

from __future__ import annotations

import argparse
import importlib.resources
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from runpod_burst import __version__
from runpod_burst.config import (
    DEFAULT_CONFIG_FILENAME,
    STARTER_CONFIG_TOML,
    BurstConfig,
    PullMapping,
    build_env,
    load_config,
)

MIN_RUNPODCTL_VERSION = (3, 1, 1)


@dataclass
class SshTarget:
    host: str
    port: int
    user: str = "root"
    key_path: str | None = None

    def ssh_base(self, extra_opts: list[str] | None = None) -> list[str]:
        cmd = [
            "ssh",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=6",
            "-p", str(self.port),
        ]
        if self.key_path:
            cmd += ["-i", self.key_path]
        if extra_opts:
            cmd += extra_opts
        cmd.append(f"{self.user}@{self.host}")
        return cmd

    def rsync_ssh_cmd(self) -> str:
        parts = [
            "ssh",
            "-o", "StrictHostKeyChecking=accept-new",
            "-p", str(self.port),
        ]
        if self.key_path:
            parts += ["-i", self.key_path]
        return " ".join(shlex.quote(p) for p in parts)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def parse_semver(text: str) -> tuple[int, int, int] | None:
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", text)
    if not m:
        return None
    return (int(m[1]), int(m[2]), int(m[3]))


def default_ssh_key() -> str | None:
    for name in ("id_ed25519", "id_rsa"):
        p = Path.home() / ".ssh" / name
        if p.is_file():
            return str(p)
    return None


def resolve_project_root(config_arg: str | None) -> Path:
    if config_arg:
        return Path(config_arg).expanduser().resolve().parent
    return Path.cwd().resolve()


def apply_env_and_cli_overrides(
    cfg: BurstConfig,
    args: argparse.Namespace,
    env: dict[str, str],
) -> BurstConfig:
    """Layer precedence: CLI flags > .env.runpod > runpod-burst.toml > defaults."""
    if not cfg.network_volume_id:
        vol_env = env.get("RUNPOD_NETWORK_VOLUME_ID", "").strip()
        if vol_env:
            cfg.network_volume_id = vol_env
    if not cfg.data_center_id:
        dc_env = env.get("RUNPOD_DATA_CENTER_ID", "").strip()
        if dc_env:
            cfg.data_center_id = dc_env

    for attr in (
        "gpu_id",
        "gpu_count",
        "image",
        "template_id",
        "min_cuda_version",
        "cloud_type",
        "data_center_id",
        "network_volume_id",
        "volume_gb",
        "container_disk_gb",
        "bootstrap_cmd",
    ):
        val = getattr(args, attr, None)
        if val is not None:
            setattr(cfg, attr, val)

    extra_pulls = getattr(args, "pull", None) or []
    for raw in extra_pulls:
        if ":" in raw:
            remote, local = raw.split(":", 1)
            cfg.pull_paths.append(PullMapping(remote=remote, local=local))
        else:
            cfg.pull_paths.append(PullMapping(remote=raw, local=raw))

    extra_env = getattr(args, "env", None) or []
    for item in extra_env:
        if "=" not in item:
            raise SystemExit(f"Invalid --env value (expected KEY=VALUE): {item}")
        k, v = item.split("=", 1)
        cfg.env[k] = v

    return cfg


def run_runpodctl(
    args: list[str],
    env: dict[str, str],
    expect_json: bool = True,
) -> Any:
    """Invoke runpodctl and return parsed JSON (or stdout text)."""
    cmd = ["runpodctl", *args]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"Command failed ({' '.join(cmd)}): {err}")
    out = proc.stdout.strip()
    if not expect_json:
        return out
    if not out:
        return {}
    try:
        return json.loads(out)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Expected JSON from `{' '.join(cmd)}`, got:\n{out[:400]}"
        ) from exc


def parse_ssh_info(info: dict[str, Any], default_key: str | None = None) -> SshTarget:
    """Extract SshTarget from `runpodctl pod get <id>` or `runpodctl ssh info <id>` JSON."""
    # Shape 0: runpodctl v3.1+ `pod get` nested {"ssh": {"ip": ..., "port": ..., "ssh_command": ...}}
    if isinstance(info.get("ssh"), dict):
        ssh_obj = info["ssh"]
        if ssh_obj.get("ip") or ssh_obj.get("host") or ssh_obj.get("ssh_command"):
            info = ssh_obj

    # Shape 1: direct fields {host/ip, port, user, key}
    host = info.get("host") or info.get("ip") or info.get("publicIp")
    port = info.get("port") or info.get("sshPort")
    user = info.get("user") or "root"
    key = info.get("key") or info.get("keyPath") or default_key

    # Shape 2: command string e.g. "ssh -i ~/.ssh/id_ed25519 root@1.2.3.4 -p 22022"
    cmd_str = info.get("command") or info.get("sshCommand") or info.get("ssh_command") or ""
    if (not host or not port) and cmd_str:
        m_user_host = re.search(r"(\w+)@([0-9a-zA-Z.\-]+)", cmd_str)
        m_port = re.search(r"-p\s+(\d+)", cmd_str)
        m_key = re.search(r"-i\s+(\S+)", cmd_str)
        if m_user_host:
            user = m_user_host[1]
            host = host or m_user_host[2]
        if m_port:
            port = port or int(m_port[1])
        if m_key:
            key = key or os.path.expanduser(m_key[1])

    # Shape 3: pod get runtime.ports [{privatePort: 22, publicPort: ..., ip: ...}]
    if not host or not port:
        ports = (info.get("runtime") or {}).get("ports") or []
        for p in ports:
            if int(p.get("privatePort", 0)) == 22 and p.get("ip") and p.get("publicPort"):
                host = host or p["ip"]
                port = port or int(p["publicPort"])
                break

    # Shape 4: REST v2 portMappings {"22": 22022} + publicIp
    if (not host or not port) and info.get("publicIp") and isinstance(info.get("portMappings"), dict):
        pm = info["portMappings"]
        if "22" in pm:
            host = host or info["publicIp"]
            port = port or int(pm["22"])

    if not host or not port:
        raise RuntimeError(
            f"Could not parse direct SSH host/port from RunPod response: {json.dumps(info)[:400]}"
        )
    return SshTarget(host=str(host), port=int(port), user=str(user), key_path=key)


def build_pod_create_cmd(cfg: BurstConfig, pod_name: str) -> list[str]:
    """Construct `runpodctl pod create ...` arguments."""
    cmd = [
        "pod", "create",
        "--name", pod_name,
        "--gpu-id", cfg.gpu_id,
        "--gpu-count", str(cfg.gpu_count),
        "--min-cuda-version", cfg.min_cuda_version,
        "--ports", "22/tcp",
        "--container-disk-in-gb", str(cfg.container_disk_gb),
        "--wait",
    ]
    if cfg.template_id:
        cmd += ["--template-id", cfg.template_id]
    else:
        cmd += ["--image", cfg.image]

    if cfg.cloud_type and cfg.cloud_type != "SECURE":
        cmd += ["--cloud-type", cfg.cloud_type]
    if cfg.data_center_id:
        cmd += ["--data-center-ids", cfg.data_center_id]

    if cfg.network_volume_id:
        cmd += [
            "--network-volume-id", cfg.network_volume_id,
            "--volume-mount-path", cfg.workspace,
        ]
    else:
        cmd += [
            "--volume-in-gb", str(cfg.volume_gb),
            "--volume-mount-path", cfg.workspace,
        ]
    return cmd


def build_worker_remote_cmd(
    cfg: BurstConfig,
    args: argparse.Namespace,
    batch_id: str,
    remote_queue_path: str | None,
) -> str:
    """Build the remote bash invocation for /workspace/.runpod-burst/worker.sh."""
    runner_dir = f"{cfg.workspace}/.runpod-burst"
    env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(cfg.env.items()))
    parts = [
        "bash", f"{runner_dir}/worker.sh",
        "--workspace", cfg.workspace,
        "--project-dir", cfg.project_dir,
        "--results-root", cfg.results_dir,
        "--runner-dir", runner_dir,
        "--batch-id", batch_id,
    ]
    if cfg.bootstrap_cmd:
        parts += ["--bootstrap-cmd", cfg.bootstrap_cmd]
    if remote_queue_path:
        parts += ["--queue", remote_queue_path]
    else:
        parts += ["--cmd", args.cmd]
        if args.job_name:
            parts += ["--job-name", args.job_name]
        if args.artifact_glob:
            parts += ["--artifact-glob", args.artifact_glob]
        if args.post_cmd:
            parts += ["--post-cmd", args.post_cmd]
    if args.pod_auto_stop_delay >= 0:
        parts += ["--auto-stop-delay-sec", str(args.pod_auto_stop_delay)]

    cmd_str = " ".join(shlex.quote(p) for p in parts)
    return f"{env_prefix} {cmd_str}" if env_prefix else cmd_str


def _asset_paths() -> tuple[Path, Path]:
    """Return local filesystem paths to packaged worker.sh and queue_runner.py."""
    pkg_dir = Path(__file__).resolve().parent
    worker = pkg_dir / "assets" / "worker.sh"
    runner = pkg_dir / "queue_runner.py"
    if not worker.is_file():
        with importlib.resources.as_file(
            importlib.resources.files("runpod_burst").joinpath("assets/worker.sh")
        ) as p:
            worker = Path(p)
    return worker, runner


# ---------------------------------------------------------------------------
# Sync, SSH readiness, streaming, download
# ---------------------------------------------------------------------------
def sync_project_to_pod(
    target: SshTarget,
    project_root: Path,
    cfg: BurstConfig,
    dry_run: bool = False,
) -> None:
    """Rsync configured project paths and the internal runner scripts to the pod."""
    runner_dir = f"{cfg.workspace}/.runpod-burst"
    mkdir_cmd = target.ssh_base() + [
        f"mkdir -p {shlex.quote(cfg.project_dir)} {shlex.quote(cfg.results_dir)} {shlex.quote(runner_dir)} && "
        "(command -v rsync >/dev/null 2>&1 || "
        "(command -v apt-get >/dev/null 2>&1 && DEBIAN_FRONTEND=noninteractive apt-get update -qq && "
        "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq rsync))"
    ]
    rsync_cmd = ["rsync", "-az", "--no-o", "--no-g", "--delete", "-e", target.rsync_ssh_cmd()]
    for ex in cfg.sync_excludes:
        rsync_cmd += ["--exclude", ex]

    sources: list[str] = []
    for raw in cfg.sync_paths:
        if raw in (".", "./"):
            sources.append(f"{project_root}/")
        else:
            p = (project_root / raw).resolve()
            if not p.exists():
                raise FileNotFoundError(f"Configured sync path does not exist: {p}")
            sources.append(str(p))

    rsync_cmd += [*sources, f"{target.user}@{target.host}:{cfg.project_dir}/"]

    worker_local, runner_local = _asset_paths()
    upload_runner_cmd = [
        "rsync", "-az", "--no-o", "--no-g", "-e", target.rsync_ssh_cmd(),
        str(worker_local),
        str(runner_local),
        f"{target.user}@{target.host}:{runner_dir}/",
    ]

    if dry_run:
        print("[dry-run] SSH mkdir:", " ".join(mkdir_cmd))
        print("[dry-run] RSYNC project:", " ".join(rsync_cmd))
        print("[dry-run] RSYNC runner:", " ".join(upload_runner_cmd))
        return

    subprocess.run(mkdir_cmd, check=True)
    subprocess.run(rsync_cmd, check=True)
    subprocess.run(upload_runner_cmd, check=True)


def upload_file_to_pod(
    target: SshTarget,
    local_path: Path,
    remote_path: str,
    dry_run: bool = False,
) -> None:
    remote_dir = str(Path(remote_path).parent)
    mkdir_cmd = target.ssh_base() + [f"mkdir -p {shlex.quote(remote_dir)}"]
    rsync_cmd = [
        "rsync", "-az", "--no-o", "--no-g", "-e", target.rsync_ssh_cmd(),
        str(local_path),
        f"{target.user}@{target.host}:{remote_path}",
    ]
    if dry_run:
        print(f"[dry-run] Upload {local_path} -> {remote_path}")
        return
    subprocess.run(mkdir_cmd, check=True)
    subprocess.run(rsync_cmd, check=True)


def pull_results_from_pod(
    target: SshTarget,
    cfg: BurstConfig,
    project_root: Path,
    batch_id: str | None,
    dry_run: bool = False,
) -> Path:
    """Download batch metadata (manifest, logs, STATUS) and all configured pull_paths."""
    local_results = (project_root / cfg.local_results_dir).resolve()
    src_results = f"{cfg.results_dir}/"
    if batch_id:
        src_results = f"{cfg.results_dir}/{batch_id}/"
        local_results = local_results / batch_id

    meta_cmd = [
        "rsync", "-az", "--no-o", "--no-g", "-e", target.rsync_ssh_cmd(),
        f"{target.user}@{target.host}:{src_results}",
        f"{local_results}/",
    ]
    if dry_run:
        print("[dry-run] Pull metadata:", " ".join(meta_cmd))
    else:
        local_results.mkdir(parents=True, exist_ok=True)
        subprocess.run(meta_cmd, check=True)

    for mapping in cfg.pull_paths:
        remote_src = (
            mapping.remote
            if mapping.remote.startswith("/")
            else f"{cfg.project_dir}/{mapping.remote}"
        )
        local_dst = (
            Path(mapping.local).expanduser()
            if Path(mapping.local).is_absolute()
            else (project_root / mapping.local)
        )
        rsync_cmd = ["rsync", "-az", "--no-o", "--no-g", "--progress", "-e", target.rsync_ssh_cmd()]
        for ex in cfg.pull_excludes:
            rsync_cmd += ["--exclude", ex]
        dst_str = f"{local_dst}/" if mapping.remote.endswith("/") else str(local_dst)
        rsync_cmd += [f"{target.user}@{target.host}:{remote_src}", dst_str]

        if dry_run:
            print("[dry-run] Pull artifact:", " ".join(rsync_cmd))
        else:
            if mapping.remote.endswith("/"):
                local_dst.mkdir(parents=True, exist_ok=True)
            else:
                local_dst.parent.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run(rsync_cmd)
            if proc.returncode != 0:
                print(
                    f"[runpod-burst] WARNING: pull failed for {remote_src} (exit={proc.returncode}); continuing.",
                    file=sys.stderr,
                )

    return local_results


def get_ssh_target(
    pod_id: str,
    env: dict[str, str],
    key_override: str | None = None,
    wait_timeout_sec: int = 600,
    poll_interval_sec: int = 5,
) -> SshTarget:
    """Poll RunPod until direct SSH host/port is populated and sshd accepts connections."""
    key = key_override or default_ssh_key()
    deadline = time.monotonic() + wait_timeout_sec
    last_err = ""
    attempt = 0
    while True:
        attempt += 1
        target: SshTarget | None = None
        for rp_cmd in (["pod", "get", pod_id], ["ssh", "info", pod_id]):
            try:
                info = run_runpodctl(rp_cmd, env, expect_json=True)
                target = parse_ssh_info(info, default_key=key)
                break
            except Exception as exc:
                last_err = str(exc)

        if target is not None:
            probe = subprocess.run(
                target.ssh_base(["-o", "BatchMode=yes", "-o", "ConnectTimeout=5"]) + ["true"],
                capture_output=True,
                text=True,
            )
            if probe.returncode == 0:
                return target
            last_err = probe.stderr.strip() or f"ssh exited {probe.returncode}"

        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Timed out waiting {wait_timeout_sec}s for SSH on pod {pod_id}. Last error: {last_err}"
            )
        if attempt == 1 or attempt % 6 == 0:
            print(f"[runpod-burst] Waiting for pod {pod_id} SSH ({last_err[:120]})...", flush=True)
        time.sleep(poll_interval_sec)


def wait_and_stream(target: SshTarget, cfg: BurstConfig, pod_id: str, batch_id: str) -> str:
    """Stream worker log until STATUS is no longer RUNNING. Ctrl+C detaches safely."""
    remote_log = f"{cfg.results_dir}/{batch_id}/worker.log"
    remote_status = f"{cfg.results_dir}/{batch_id}/STATUS"
    remote_watch = (
        f"touch {shlex.quote(remote_log)}; "
        f"tail -n +1 -F {shlex.quote(remote_log)} & TAIL_PID=$!; "
        f"while true; do "
        f"  st=$(cat {shlex.quote(remote_status)} 2>/dev/null || echo RUNNING); "
        f"  if [ \"$st\" != \"RUNNING\" ]; then "
        f"    sleep 1; kill $TAIL_PID 2>/dev/null || true; "
        f"    echo \"__FINAL_STATUS__:$st\"; exit 0; "
        f"  fi; "
        f"  sleep 3; "
        f"done"
    )
    final_status = "UNKNOWN"
    try:
        proc = subprocess.Popen(
            target.ssh_base() + [remote_watch],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.startswith("__FINAL_STATUS__:"):
                final_status = line.split(":", 1)[1].strip()
                proc.terminate()
                break
            sys.stdout.write(line)
            sys.stdout.flush()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    except KeyboardInterrupt:
        print(f"\n[runpod-burst] Detached from live stream (job continues on pod {pod_id}).")
        print(f"[runpod-burst] Re-attach anytime: runpod-burst attach {pod_id} --batch-id {batch_id}")
        return "DETACHED"
    return final_status


def apply_on_finish(pod_id: str, policy: str, env: dict[str, str], dry_run: bool = False) -> None:
    if policy == "keep":
        print(f"[runpod-burst] Leaving pod {pod_id} running (--on-finish keep). Remember to stop/terminate it!")
        return
    action = "delete" if policy == "terminate" else "stop"
    if dry_run:
        print(f"[dry-run] runpodctl pod {action} {pod_id}")
        return
    print(f"[runpod-burst] Executing --on-finish {policy}: `runpodctl pod {action} {pod_id}`...")
    run_runpodctl(["pod", action, pod_id], env, expect_json=False)
    print(f"[runpod-burst] Pod {pod_id} {policy}d.")


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------
def cmd_init(args: argparse.Namespace) -> int:
    target = Path(args.output).expanduser().resolve()
    if target.exists() and not args.force:
        raise SystemExit(f"{target} already exists (use --force to overwrite).")
    target.write_text(STARTER_CONFIG_TOML, encoding="utf-8")
    print(f"Created {target}")
    print("Next: edit [pod], [sync], [remote], and [pull], then test with `runpod-burst run --cmd 'nvidia-smi' --dry-run`.")
    return 0


def cmd_setup(args: argparse.Namespace) -> int:
    project_root = resolve_project_root(args.config)
    env = build_env(project_root)
    ok = True
    print(f"=== runpod-burst v{__version__} Local Setup Check ===")

    for tool in ("ssh", "rsync", "curl"):
        path = shutil.which(tool)
        print(f"  {tool:10s}: {'OK (' + path + ')' if path else 'MISSING'}")
        if not path:
            ok = False

    rp = shutil.which("runpodctl")
    if not rp:
        ok = False
        print("  runpodctl : MISSING")
        print("              Install: curl -sSL https://raw.githubusercontent.com/runpod/runpodctl/main/install.sh | sudo bash")
    else:
        ver_raw = run_runpodctl(["version"], env, expect_json=False)
        ver = parse_semver(ver_raw)
        if ver and ver >= MIN_RUNPODCTL_VERSION:
            print(f"  runpodctl : OK ({ver_raw.splitlines()[0]})")
        else:
            ok = False
            print(f"  runpodctl : TOO OLD ({ver_raw.splitlines()[0]} < 3.1.1) — run `runpodctl update`")

    has_key = bool(env.get("RUNPOD_API_KEY"))
    if has_key:
        print("  API key   : OK (RUNPOD_API_KEY loaded)")
    else:
        ok = False
        print("  API key   : MISSING — create at https://console.runpod.io/user/settings")
        print(f"              Save to {project_root / '.env.runpod'} (or ~/.env.runpod): RUNPOD_API_KEY=rpa_...")

    key = default_ssh_key()
    if key:
        print(f"  SSH key   : OK ({key})")
    else:
        ok = False
        print("  SSH key   : MISSING — run:")
        print("              ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N ''")
        print("              runpodctl ssh add-key --key-file ~/.ssh/id_ed25519.pub")

    if rp and has_key:
        try:
            keys = run_runpodctl(["ssh", "list-keys"], env, expect_json=True)
            count = len(keys) if isinstance(keys, list) else len(keys.get("keys", []))
            if count > 0:
                print(f"  RunPod SSH: OK ({count} public key(s) registered on account)")
            else:
                ok = False
                print("  RunPod SSH: NONE registered — run: runpodctl ssh add-key --key-file ~/.ssh/id_ed25519.pub")
        except Exception as exc:
            ok = False
            print(f"  RunPod SSH: CHECK FAILED ({exc})")

    print()
    if ok:
        print("Ready! Try a free dry-run:")
        print("  runpod-burst run --cmd 'nvidia-smi' --dry-run")
        return 0
    print("Fix the items above, then re-run `runpod-burst setup`.")
    return 1


def cmd_gpus(args: argparse.Namespace) -> int:
    env = build_env(resolve_project_root(args.config))
    rp_args = ["gpu", "list"]
    if args.include_unavailable:
        rp_args.append("--include-unavailable")
    data = run_runpodctl(rp_args, env, expect_json=True)
    gpus = data if isinstance(data, list) else data.get("gpus") or data.get("data") or []
    needle = (args.filter or "").lower()
    print(f"{'GPU ID':34s} {'VRAM':>6s} {'Secure':>8s} {'Comm':>8s} {'Stock':>8s}  Data Centers")
    print("-" * 92)
    matched = 0
    for g in gpus:
        gid = str(g.get("gpuId") or g.get("id") or g.get("displayName") or "")
        disp = str(g.get("displayName") or "")
        if needle and needle not in gid.lower() and needle not in disp.lower():
            continue
        vram = f"{g.get('memoryInGb', '?')}GB"
        sec = g.get("securePricePerHr", g.get("securePrice"))
        com = g.get("communityPricePerHr", g.get("communityPrice"))
        sec_s = f"${sec:.2f}" if isinstance(sec, (int, float)) else "-"
        com_s = f"${com:.2f}" if isinstance(com, (int, float)) else "-"
        stock = str(g.get("stockStatus") or ("Yes" if g.get("available") else "None"))
        dcs = [
            f"{d.get('dataCenterId')}({d.get('stockStatus', '?')})"
            for d in (g.get("dataCenterAvailability") or [])
            if d.get("dataCenterId")
        ]
        dc_s = ", ".join(dcs[:4]) + (" ..." if len(dcs) > 4 else "")
        print(f"{gid:34s} {vram:>6s} {sec_s:>8s} {com_s:>8s} {stock:>8s}  {dc_s}")
        matched += 1
    if matched == 0:
        print(f"(No GPUs matched filter '{args.filter}' — try --include-unavailable or --filter '')")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    env = build_env(resolve_project_root(args.config))
    pods = run_runpodctl(["pod", "list", "--all"], env, expect_json=True)
    items = pods if isinstance(pods, list) else pods.get("pods") or []
    if not items:
        print("No pods found on your RunPod account.")
        return 0
    print(f"{'POD ID':18s} {'NAME':24s} {'STATUS':12s} {'GPU':26s}")
    print("-" * 84)
    for p in items:
        pid = str(p.get("id", ""))
        name = str(p.get("name", ""))[:24]
        status = str(p.get("runtimeStatus") or p.get("desiredStatus") or "?")
        gpu = str(p.get("gpuTypeId") or (p.get("machine") or {}).get("gpuDisplayName") or "?")
        print(f"{pid:18s} {name:24s} {status:12s} {gpu:26s}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    if not args.cmd and not args.queue:
        raise SystemExit("Error: specify either --cmd '<SHELL_CMD>' or --queue <PATH>.")
    if args.queue and not Path(args.queue).is_file():
        raise SystemExit(f"Error: queue file not found: {args.queue}")

    project_root = resolve_project_root(args.config)
    env = build_env(project_root)
    cfg = load_config(Path(args.config) if args.config else None, project_root)
    cfg = apply_env_and_cli_overrides(cfg, args, env)

    batch_id = args.batch_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    pod_name = args.pod_name or f"{cfg.pod_name_prefix}-{batch_id}"

    create_cmd = build_pod_create_cmd(cfg, pod_name)
    remote_queue_path = (
        f"{cfg.results_dir}/{batch_id}/queue{Path(args.queue).suffix}"
        if args.queue
        else None
    )
    worker_cmd = build_worker_remote_cmd(cfg, args, batch_id, remote_queue_path)

    if args.dry_run:
        print("=== DRY RUN (no pod created, no charges) ===")
        if args.pod_id:
            print(f"[dry-run] Reuse existing pod: {args.pod_id}")
        else:
            print("[dry-run] Create pod:")
            print("  runpodctl", " ".join(shlex.quote(c) for c in create_cmd))
        dummy = SshTarget(host="<POD_IP>", port=22000, key_path=args.ssh_key or default_ssh_key())
        sync_project_to_pod(dummy, project_root, cfg, dry_run=True)
        if args.queue and remote_queue_path:
            upload_file_to_pod(dummy, Path(args.queue), remote_queue_path, dry_run=True)
        print("[dry-run] Detached worker launch:")
        print(f"  {worker_cmd}")
        pull_results_from_pod(dummy, cfg, project_root, batch_id, dry_run=True)
        apply_on_finish(args.pod_id or "<POD_ID>", args.on_finish, env, dry_run=True)
        return 0

    if not shutil.which("runpodctl"):
        raise SystemExit("runpodctl not found. Run `runpod-burst setup` first.")

    created_new_pod = False
    if args.pod_id:
        pod_id = args.pod_id
        print(f"[runpod-burst] Reusing existing pod {pod_id}...")
    else:
        print(f"[runpod-burst] Provisioning pod '{pod_name}' ({cfg.gpu_id}, CUDA >= {cfg.min_cuda_version})...")
        created = run_runpodctl(create_cmd, env, expect_json=True)
        pod_id = created.get("id") or created.get("podId")
        if not pod_id:
            raise RuntimeError(f"Pod creation did not return an id: {json.dumps(created)[:400]}")
        created_new_pod = True
        print(f"[runpod-burst] Pod {pod_id} created; waiting for SSH readiness...")

    try:
        target = get_ssh_target(
            pod_id,
            env,
            key_override=args.ssh_key,
            wait_timeout_sec=args.ssh_wait_timeout,
        )
        print(f"[runpod-burst] SSH target: {target.user}@{target.host}:{target.port}")

        print("[runpod-burst] Syncing project to pod...")
        sync_project_to_pod(target, project_root, cfg)
        if args.queue and remote_queue_path:
            print(f"[runpod-burst] Uploading queue manifest: {args.queue}")
            upload_file_to_pod(target, Path(args.queue), remote_queue_path)

        remote_log_dir = f"{cfg.results_dir}/{batch_id}"
        remote_log = f"{remote_log_dir}/worker.log"
        runner_dir = f"{cfg.workspace}/.runpod-burst"
        launch_cmd = (
            f"set -e; "
            f"mkdir -p {shlex.quote(remote_log_dir)}; "
            f"chmod +x {shlex.quote(runner_dir)}/worker.sh; "
            f"nohup setsid bash -lc {shlex.quote(worker_cmd)} > {shlex.quote(remote_log)} 2>&1 < /dev/null & "
            f"echo STARTED_PID=$!"
        )
        print(f"[runpod-burst] Starting detached worker (batch={batch_id})...", flush=True)
        subprocess.run(target.ssh_base() + [launch_cmd], check=True)
    except Exception:
        if created_new_pod and args.on_finish != "keep":
            print(
                f"[runpod-burst] Setup failed before worker started; stopping newly created pod {pod_id} to prevent idle billing...",
                file=sys.stderr,
            )
            try:
                apply_on_finish(pod_id, "stop", env)
            except Exception as cleanup_exc:
                print(f"[runpod-burst] WARNING: failed to stop pod {pod_id}: {cleanup_exc}", file=sys.stderr)
        raise

    if args.detach:
        print(f"[runpod-burst] Launched in detached mode on pod {pod_id}.")
        print(f"[runpod-burst] Re-attach: runpod-burst attach {pod_id} --batch-id {batch_id}")
        return 0

    print(f"[runpod-burst] Streaming live logs from {remote_log} (Ctrl+C detaches safely)...", flush=True)
    status = wait_and_stream(target, cfg, pod_id, batch_id)
    if status in ("DETACHED", "UNKNOWN"):
        if status == "UNKNOWN":
            print(
                f"\n[runpod-burst] SSH stream ended unexpectedly without a final status "
                f"(job may still be running on pod {pod_id})."
            )
            print(f"[runpod-burst] Pod left untouched. Re-attach: runpod-burst attach {pod_id} --batch-id {batch_id}")
        return 0

    print(f"[runpod-burst] Remote batch finished with status: {status}")
    results_dir = pull_results_from_pod(target, cfg, project_root, batch_id)
    print(f"[runpod-burst] Downloaded batch metadata to: {results_dir}")

    if status == "SUCCESS":
        apply_on_finish(pod_id, args.on_finish, env)
        return 0
    fail_policy = "stop" if args.on_finish == "terminate" else args.on_finish
    print(f"[runpod-burst] Job failed ({status}); applying '{fail_policy}' so logs remain inspectable.")
    apply_on_finish(pod_id, fail_policy, env)
    return 1


def cmd_attach(args: argparse.Namespace) -> int:
    project_root = resolve_project_root(args.config)
    env = build_env(project_root)
    cfg = load_config(Path(args.config) if args.config else None, project_root)
    cfg = apply_env_and_cli_overrides(cfg, args, env)

    target = get_ssh_target(args.pod_id, env, key_override=args.ssh_key)
    batch_id = args.batch_id
    if not batch_id:
        proc = subprocess.run(
            target.ssh_base() + [f"ls -1t {shlex.quote(cfg.results_dir)} | grep -v ACTIVE_BATCH | head -n 1"],
            capture_output=True, text=True, check=True,
        )
        batch_id = proc.stdout.strip()
        if not batch_id:
            raise SystemExit(f"No batch found under {cfg.results_dir} on pod.")
    print(f"[runpod-burst] Attaching to pod {args.pod_id}, batch {batch_id}...")
    status = wait_and_stream(target, cfg, args.pod_id, batch_id)
    if status in ("DETACHED", "UNKNOWN"):
        if status == "UNKNOWN":
            print(
                f"\n[runpod-burst] SSH stream ended unexpectedly; pod {args.pod_id} left untouched. "
                f"Retry `runpod-burst attach {args.pod_id} --batch-id {batch_id}`."
            )
        return 0
    results_dir = pull_results_from_pod(target, cfg, project_root, batch_id)
    print(f"[runpod-burst] Downloaded results to {results_dir} (status={status})")
    if status == "SUCCESS":
        apply_on_finish(args.pod_id, args.on_finish, env)
        return 0
    fail_policy = "stop" if args.on_finish == "terminate" else args.on_finish
    print(f"[runpod-burst] Remote batch failed ({status}); applying '{fail_policy}'.")
    apply_on_finish(args.pod_id, fail_policy, env)
    return 1


def cmd_pull(args: argparse.Namespace) -> int:
    project_root = resolve_project_root(args.config)
    env = build_env(project_root)
    cfg = load_config(Path(args.config) if args.config else None, project_root)
    cfg = apply_env_and_cli_overrides(cfg, args, env)

    target = get_ssh_target(args.pod_id, env, key_override=args.ssh_key)
    results_dir = pull_results_from_pod(target, cfg, project_root, args.batch_id)
    print(f"[runpod-burst] Synced results to {results_dir}")
    return 0


def cmd_pod_action(args: argparse.Namespace, action: str) -> int:
    env = build_env(resolve_project_root(args.config))
    out = run_runpodctl(["pod", action, args.pod_id], env, expect_json=False)
    print(out or f"Pod {args.pod_id}: {action} requested.")
    return 0


# ---------------------------------------------------------------------------
# CLI parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="runpod-burst",
        description="Zero-dependency CLI to burst compute/training jobs on ephemeral RunPod GPUs.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument(
        "-c", "--config",
        default=None,
        help=f"Path to project config (default: ./{DEFAULT_CONFIG_FILENAME} if present)",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sp_init = sub.add_parser("init", help=f"Generate a starter {DEFAULT_CONFIG_FILENAME} in the current directory")
    sp_init.add_argument("-o", "--output", default=DEFAULT_CONFIG_FILENAME)
    sp_init.add_argument("--force", action="store_true", help="Overwrite existing config file")
    sp_init.set_defaults(func=cmd_init)

    sp_setup = sub.add_parser("setup", help="Verify local runpodctl, API key, and SSH setup")
    sp_setup.set_defaults(func=cmd_setup)

    sp_gpus = sub.add_parser("gpus", help="List available RunPod GPUs and pricing")
    sp_gpus.add_argument("--filter", default="", help="Substring filter (e.g. 5090, H100, A100)")
    sp_gpus.add_argument("--include-unavailable", action="store_true", help="Include out-of-stock GPUs")
    sp_gpus.set_defaults(func=cmd_gpus)

    sp_status = sub.add_parser("status", help="List all pods on your RunPod account")
    sp_status.set_defaults(func=cmd_status)

    sp_run = sub.add_parser("run", help="Provision pod, sync project, run job/queue, pull artifacts, clean up")
    # Job arguments
    sp_run.add_argument("--cmd", default=None, help="Shell command to execute on the pod (single-job mode)")
    sp_run.add_argument("--job-name", default="job", help="Job name recorded in manifest.json")
    sp_run.add_argument("--artifact-glob", default=None, help="Optional glob to record newest artifact in manifest.json")
    sp_run.add_argument("--post-cmd", default=None, help="Optional shell command run after --cmd succeeds")
    sp_run.add_argument("--queue", default=None, help="JSON or YAML multi-job queue manifest")
    sp_run.add_argument("--bootstrap-cmd", default=None, help="Override remote.bootstrap_cmd from config")
    sp_run.add_argument("--env", action="append", default=[], help="Extra remote env var KEY=VALUE (repeatable)")
    sp_run.add_argument("--pull", action="append", default=[], help="Artifact path to pull: REMOTE[:LOCAL] (repeatable)")
    # Pod provisioning overrides
    sp_run.add_argument("--pod-id", default=None, help="Reuse an already-running pod ID")
    sp_run.add_argument("--pod-name", default=None)
    sp_run.add_argument("--ssh-wait-timeout", type=int, default=600)
    sp_run.add_argument("--gpu-id", default=None, help="RunPod GPU ID (e.g. 'NVIDIA GeForce RTX 5090')")
    sp_run.add_argument("--gpu-count", type=int, default=None)
    sp_run.add_argument("--min-cuda-version", default=None)
    sp_run.add_argument("--image", default=None)
    sp_run.add_argument("--template-id", default=None, help="RunPod template ID (overrides --image)")
    sp_run.add_argument("--cloud-type", choices=("SECURE", "COMMUNITY"), default=None)
    sp_run.add_argument("--data-center-id", default=None)
    sp_run.add_argument("--network-volume-id", default=None)
    sp_run.add_argument("--volume-gb", type=int, default=None)
    sp_run.add_argument("--container-disk-gb", type=int, default=None)
    # Lifecycle
    sp_run.add_argument("--batch-id", default=None)
    sp_run.add_argument("--ssh-key", default=None)
    sp_run.add_argument("--detach", action="store_true", help="Launch job and exit immediately")
    sp_run.add_argument(
        "--on-finish",
        choices=("terminate", "stop", "keep"),
        default="terminate",
        help="Action after verified download (default: terminate)",
    )
    sp_run.add_argument(
        "--pod-auto-stop-delay",
        type=int,
        default=180,
        help="Pod-side auto-stop fallback delay in seconds after worker exits (-1 to disable; default: 180)",
    )
    sp_run.add_argument("--dry-run", action="store_true", help="Print all commands without creating a pod")
    sp_run.set_defaults(func=cmd_run)

    sp_attach = sub.add_parser("attach", help="Re-attach to a running pod, download results, and clean up")
    sp_attach.add_argument("pod_id")
    sp_attach.add_argument("--batch-id", default=None)
    sp_attach.add_argument("--ssh-key", default=None)
    sp_attach.add_argument("--pull", action="append", default=[])
    sp_attach.add_argument("--on-finish", choices=("terminate", "stop", "keep"), default="terminate")
    sp_attach.set_defaults(func=cmd_attach)

    sp_pull = sub.add_parser("pull", help="Download results and configured artifacts from a pod")
    sp_pull.add_argument("pod_id")
    sp_pull.add_argument("--batch-id", default=None)
    sp_pull.add_argument("--ssh-key", default=None)
    sp_pull.add_argument("--pull", action="append", default=[])
    sp_pull.set_defaults(func=cmd_pull)

    sp_stop = sub.add_parser("stop", help="Stop a running pod (stops GPU billing, keeps disk)")
    sp_stop.add_argument("pod_id")
    sp_stop.set_defaults(func=lambda a: cmd_pod_action(a, "stop"))

    sp_term = sub.add_parser("terminate", help="Terminate (delete) a pod ($0 ongoing billing)")
    sp_term.add_argument("pod_id")
    sp_term.set_defaults(func=lambda a: cmd_pod_action(a, "delete"))

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
