"""Unit and integration tests for runpod-burst."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from runpod_burst import cli, config, queue_runner

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER_SH = REPO_ROOT / "src" / "runpod_burst" / "assets" / "worker.sh"
QUEUE_RUNNER = REPO_ROOT / "src" / "runpod_burst" / "queue_runner.py"


def test_worker_bash_syntax():
    proc = subprocess.run(["bash", "-n", str(WORKER_SH)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_load_dotenv(tmp_path: Path):
    env_file = tmp_path / ".env.runpod"
    env_file.write_text('# comment\nRUNPOD_API_KEY="rpa_test_123"\nEMPTY=\n', encoding="utf-8")
    parsed = config.load_dotenv(env_file)
    assert parsed["RUNPOD_API_KEY"] == "rpa_test_123"
    assert parsed["EMPTY"] == ""


def test_load_config_toml_and_overrides(tmp_path: Path):
    cfg_path = tmp_path / "runpod-burst.toml"
    cfg_path.write_text(
        """
[pod]
gpu_id = "NVIDIA RTX A6000"
gpu_count = 2
min_cuda_version = "12.4"
volume_gb = 80
pod_name_prefix = "myproj"

[sync]
paths = ["src", "configs"]
excludes = [".git/", "*.bin"]

[remote]
project_dir = "/workspace/myproj"
bootstrap_cmd = "uv sync"
env = { FOO = "bar" }

[pull]
paths = [{ remote = "outputs/", local = "local_out/" }]
""",
        encoding="utf-8",
    )
    cfg = config.load_config(cfg_path, tmp_path)
    assert cfg.gpu_id == "NVIDIA RTX A6000"
    assert cfg.gpu_count == 2
    assert cfg.volume_gb == 80
    assert cfg.pod_name_prefix == "myproj"
    assert cfg.sync_paths == ["src", "configs"]
    assert cfg.bootstrap_cmd == "uv sync"
    assert cfg.env["FOO"] == "bar"
    assert cfg.pull_paths[0].remote == "outputs/"
    assert cfg.pull_paths[0].local == "local_out/"

    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "run",
            "--cmd", "python train.py",
            "--gpu-id", "NVIDIA GeForce RTX 5090",
            "--env", "BAZ=1",
            "--pull", "ckpts/:./ckpts/",
        ]
    )
    env = {"RUNPOD_NETWORK_VOLUME_ID": "vol-env-1", "RUNPOD_DATA_CENTER_ID": "EU-RO-1"}
    cfg = cli.apply_env_and_cli_overrides(cfg, args, env)
    assert cfg.gpu_id == "NVIDIA GeForce RTX 5090"
    assert cfg.network_volume_id == "vol-env-1"
    assert cfg.data_center_id == "EU-RO-1"
    assert cfg.env["BAZ"] == "1"
    assert len(cfg.pull_paths) == 2


def test_build_pod_create_cmd_volume_vs_network_volume():
    cfg = config.BurstConfig()
    cmd = cli.build_pod_create_cmd(cfg, "burst-test")
    assert "--min-cuda-version" in cmd
    assert cmd[cmd.index("--min-cuda-version") + 1] == "12.8"
    assert "--ports" in cmd and "22/tcp" in cmd
    assert "--wait" in cmd
    assert "--volume-in-gb" in cmd
    assert "--network-volume-id" not in cmd

    cfg_vol = config.BurstConfig(
        network_volume_id="vol-abc123",
        data_center_id="US-TX-3",
        template_id="runpod-torch-v280",
    )
    cmd_vol = cli.build_pod_create_cmd(cfg_vol, "burst-vol")
    assert "--network-volume-id" in cmd_vol
    assert "--data-center-ids" in cmd_vol
    assert "--volume-in-gb" not in cmd_vol
    assert "--template-id" in cmd_vol
    assert "--image" not in cmd_vol


@pytest.mark.parametrize(
    "payload,expected",
    [
        ({"host": "1.2.3.4", "port": 22022, "user": "root"}, ("1.2.3.4", 22022, "root")),
        ({"command": "ssh root@5.6.7.8 -p 31337 -i ~/.ssh/id_ed25519"}, ("5.6.7.8", 31337, "root")),
        (
            {"runtime": {"ports": [{"privatePort": 22, "publicPort": 40022, "ip": "9.8.7.6"}]}},
            ("9.8.7.6", 40022, "root"),
        ),
        (
            {"publicIp": "10.20.30.40", "portMappings": {"22": 50022}},
            ("10.20.30.40", 50022, "root"),
        ),
        (
            {"runtimeStatus": "running", "ssh": {"ip": "149.36.0.86", "port": 10039, "ssh_command": "ssh root@149.36.0.86 -p 10039"}},
            ("149.36.0.86", 10039, "root"),
        ),
        (
            {"command": "ssh -i ~/.ssh/id_ed25519 root@203.0.113.7 -p 22222"},
            ("203.0.113.7", 22222, "root"),
        ),
    ],
)
def test_parse_ssh_info_shapes(payload, expected):
    target = cli.parse_ssh_info(payload)
    assert (target.host, target.port, target.user) == expected


def test_cli_init_and_dry_run(tmp_path: Path, capsys):
    cfg_file = tmp_path / "runpod-burst.toml"
    rc_init = cli.main(["init", "-o", str(cfg_file)])
    assert rc_init == 0
    assert cfg_file.is_file()

    rc_run = cli.main(
        [
            "-c", str(cfg_file),
            "run",
            "--cmd", "python train.py --epochs 5",
            "--dry-run",
        ]
    )
    assert rc_run == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out
    assert "--min-cuda-version 12.8" in out
    assert "python train.py --epochs 5" in out
    assert "runpodctl pod delete" in out


def test_queue_runner_execution_resume_and_from_job(tmp_path: Path):
    workdir = tmp_path / "proj"
    workdir.mkdir()
    results_dir = tmp_path / "results"
    manifest = results_dir / "manifest.json"

    qfile = tmp_path / "queue.json"
    qfile.write_text(
        json.dumps(
            {
                "jobs": [
                    {
                        "name": "stage1",
                        "cmd": "mkdir -p out && echo weights1 > out/model_1.pt",
                        "artifact_glob": "out/*.pt",
                    },
                    {
                        "name": "stage2",
                        "from_job": "stage1",
                        "cmd": "test -f \"$PREV_ARTIFACT\" && cp \"$PREV_ARTIFACT\" out/final.onnx",
                        "artifact_glob": "out/*.onnx",
                        "post_cmd": "test -f \"$JOB_ARTIFACT\"",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    rc = queue_runner.run_queue(qfile, workdir, results_dir, manifest)
    assert rc == 0
    assert (workdir / "out" / "final.onnx").read_text(encoding="utf-8").strip() == "weights1"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert [j["status"] for j in data["jobs"]] == ["success", "success"]
    assert data["jobs"][0]["artifact"].endswith("model_1.pt")
    assert data["jobs"][1]["artifact"].endswith("final.onnx")

    # Re-running the same queue skips both completed jobs via .done markers
    rc2 = queue_runner.run_queue(qfile, workdir, results_dir, manifest)
    assert rc2 == 0
    data2 = json.loads(manifest.read_text(encoding="utf-8"))
    assert [j["status"] for j in data2["jobs"]] == ["skipped_done", "skipped_done"]


def test_queue_runner_stops_on_failure(tmp_path: Path):
    workdir = tmp_path / "proj"
    workdir.mkdir()
    results_dir = tmp_path / "results"
    manifest = results_dir / "manifest.json"
    qfile = tmp_path / "fail.json"
    qfile.write_text(
        json.dumps(
            {
                "jobs": [
                    {"name": "bad", "cmd": "exit 7"},
                    {"name": "never", "cmd": "echo should_not_run > ran.txt"},
                ]
            }
        ),
        encoding="utf-8",
    )
    rc = queue_runner.run_queue(qfile, workdir, results_dir, manifest)
    assert rc == 7
    assert not (workdir / "ran.txt").exists()
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert len(data["jobs"]) == 1
    assert data["jobs"][0]["status"] == "failed"


# ---------------------------------------------------------------------------
# Real worker.sh execution tests (local temp workspace + stubbed runpodctl)
# ---------------------------------------------------------------------------
def _make_stub_runpodctl(bin_dir: Path, log_file: Path) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    stub = bin_dir / "runpodctl"
    stub.write_text(
        f"#!/usr/bin/env bash\necho \"$*\" >> {log_file}\nexit 0\n",
        encoding="utf-8",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)


def test_worker_sh_success_bootstrap_and_auto_stop(tmp_path: Path):
    ws = tmp_path / "workspace"
    proj = ws / "project"
    results_root = ws / "runpod_results"
    runner_dir = ws / ".runpod-burst"
    proj.mkdir(parents=True)
    runner_dir.mkdir(parents=True)
    (runner_dir / "queue_runner.py").write_text(QUEUE_RUNNER.read_text(encoding="utf-8"), encoding="utf-8")

    stub_bin = tmp_path / "bin"
    rp_log = tmp_path / "runpodctl.log"
    _make_stub_runpodctl(stub_bin, rp_log)

    env = os.environ.copy()
    env["HOME"] = str(tmp_path)
    env["PATH"] = f"{stub_bin}:{env.get('PATH', '')}"
    env["RUNPOD_POD_ID"] = "pod_test_123"

    proc = subprocess.run(
        [
            "bash", str(WORKER_SH),
            "--workspace", str(ws),
            "--project-dir", str(proj),
            "--results-root", str(results_root),
            "--runner-dir", str(runner_dir),
            "--batch-id", "b01",
            "--bootstrap-cmd", "echo bootstrapped > .boot",
            "--cmd", "test -f .boot && mkdir -p out && echo ok > out/model.onnx",
            "--job-name", "smoke",
            "--artifact-glob", "out/*.onnx",
            "--auto-stop",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert (results_root / "b01" / "STATUS").read_text(encoding="utf-8").strip() == "SUCCESS"
    manifest = json.loads((results_root / "b01" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["jobs"][0]["name"] == "smoke"
    assert manifest["jobs"][0]["artifact"].endswith("model.onnx")
    assert "pod stop pod_test_123" in rp_log.read_text(encoding="utf-8")


def test_worker_sh_failure_records_status_and_auto_stops(tmp_path: Path):
    ws = tmp_path / "workspace"
    proj = ws / "project"
    results_root = ws / "runpod_results"
    runner_dir = ws / ".runpod-burst"
    proj.mkdir(parents=True)
    runner_dir.mkdir(parents=True)
    (runner_dir / "queue_runner.py").write_text(QUEUE_RUNNER.read_text(encoding="utf-8"), encoding="utf-8")

    stub_bin = tmp_path / "bin"
    rp_log = tmp_path / "runpodctl.log"
    _make_stub_runpodctl(stub_bin, rp_log)

    env = os.environ.copy()
    env["HOME"] = str(tmp_path)
    env["PATH"] = f"{stub_bin}:{env.get('PATH', '')}"
    env["RUNPOD_POD_ID"] = "pod_fail_456"

    proc = subprocess.run(
        [
            "bash", str(WORKER_SH),
            "--workspace", str(ws),
            "--project-dir", str(proj),
            "--results-root", str(results_root),
            "--runner-dir", str(runner_dir),
            "--batch-id", "b02",
            "--cmd", "exit 42",
            "--auto-stop",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 42
    assert (results_root / "b02" / "STATUS").read_text(encoding="utf-8").strip() == "FAILED:42"
    assert "pod stop pod_fail_456" in rp_log.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Mocked full CLI lifecycle tests (run, failure downgrade, detach, attach)
# ---------------------------------------------------------------------------
def test_cmd_run_full_lifecycle_success_and_failure_downgrade(tmp_path: Path, monkeypatch):
    cfg_file = tmp_path / "runpod-burst.toml"
    cfg_file.write_text(config.STARTER_CONFIG_TOML, encoding="utf-8")

    actions: list[list[str]] = []

    def fake_run_runpodctl(rp_args, _env, expect_json=True):
        actions.append(rp_args)
        if rp_args[:2] == ["pod", "create"]:
            return {"id": "pod_mock_1"}
        return ""

    monkeypatch.setattr(cli.shutil, "which", lambda _name: "/usr/bin/runpodctl")
    monkeypatch.setattr(cli, "run_runpodctl", fake_run_runpodctl)
    monkeypatch.setattr(cli, "get_ssh_target", lambda *_a, **_kw: cli.SshTarget("1.2.3.4", 22022))
    monkeypatch.setattr(cli, "sync_project_to_pod", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli.subprocess, "run", lambda *_a, **_kw: SimpleNamespace(returncode=0))
    monkeypatch.setattr(cli, "pull_results_from_pod", lambda *_a, **_kw: tmp_path / "runpod_results" / "b1")

    # 1. Success -> terminates pod (--on-finish terminate)
    monkeypatch.setattr(cli, "wait_and_stream", lambda *_a, **_kw: "SUCCESS")
    rc = cli.main(["-c", str(cfg_file), "run", "--cmd", "echo hi", "--batch-id", "b1"])
    assert rc == 0
    assert ["pod", "delete", "pod_mock_1"] in actions

    # 2. Failure -> downgrades terminate to stop so logs remain inspectable
    actions.clear()
    monkeypatch.setattr(cli, "wait_and_stream", lambda *_a, **_kw: "FAILED:1")
    rc_fail = cli.main(["-c", str(cfg_file), "run", "--cmd", "exit 1", "--batch-id", "b2"])
    assert rc_fail == 1
    assert ["pod", "stop", "pod_mock_1"] in actions
    assert ["pod", "delete", "pod_mock_1"] not in actions

    # 3. Detached / unexpected SSH drop -> leaves pod untouched
    actions.clear()
    monkeypatch.setattr(cli, "wait_and_stream", lambda *_a, **_kw: "UNKNOWN")
    rc_unk = cli.main(["-c", str(cfg_file), "run", "--cmd", "sleep 10", "--batch-id", "b3"])
    assert rc_unk == 0
    assert all(a[:2] != ["pod", "delete"] and a[:2] != ["pod", "stop"] for a in actions)

    # 4. Pre-worker sync failure on a newly created pod -> stops pod to prevent idle billing
    actions.clear()
    monkeypatch.setattr(cli, "sync_project_to_pod", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("sync boom")))
    with pytest.raises(RuntimeError, match="sync boom"):
        cli.main(["-c", str(cfg_file), "run", "--cmd", "echo hi", "--batch-id", "b4"])
    assert ["pod", "stop", "pod_mock_1"] in actions


def test_wait_and_stream_parses_final_status_and_handles_ctrl_c(monkeypatch):
    target = cli.SshTarget("1.2.3.4", 22022)
    cfg = config.BurstConfig()

    class FakeProc:
        def __init__(self, lines):
            self.stdout = iter(lines)
            self.terminated = False

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(
        cli.subprocess,
        "Popen",
        lambda *_a, **_kw: FakeProc(["line 1\n", "__FINAL_STATUS__:SUCCESS\n", "ignored\n"]),
    )
    assert cli.wait_and_stream(target, cfg, "pod1", "b1") == "SUCCESS"

    def interrupt_gen():
        yield "running...\n"
        raise KeyboardInterrupt

    monkeypatch.setattr(cli.subprocess, "Popen", lambda *_a, **_kw: FakeProc(interrupt_gen()))
    assert cli.wait_and_stream(target, cfg, "pod1", "b1") == "DETACHED"
