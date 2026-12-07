"""Unit tests for runpod-burst."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from runpod_burst import cli, config, queue_runner

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER_SH = REPO_ROOT / "src" / "runpod_burst" / "assets" / "worker.sh"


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
