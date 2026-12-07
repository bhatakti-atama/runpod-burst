"""Configuration and .env.runpod loading for runpod-burst (stdlib only)."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_GPU = "NVIDIA GeForce RTX 5090"
DEFAULT_IMAGE = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"
DEFAULT_MIN_CUDA = "12.8"
DEFAULT_CONFIG_FILENAME = "runpod-burst.toml"

DEFAULT_EXCLUDES: list[str] = [
    ".git/",
    ".venv/",
    "**/__pycache__/",
    "**/.pytest_cache/",
    ".env",
    ".env.*",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.mp4",
    "*.bag",
    "*.db3",
    "*.mcap",
    "runpod_results/",
]


@dataclass
class PullMapping:
    remote: str
    local: str


@dataclass
class BurstConfig:
    """Resolved project configuration loaded from runpod-burst.toml (or defaults)."""

    # [pod]
    gpu_id: str = DEFAULT_GPU
    gpu_count: int = 1
    image: str = DEFAULT_IMAGE
    template_id: str | None = None
    min_cuda_version: str = DEFAULT_MIN_CUDA
    cloud_type: str = "SECURE"
    data_center_id: str | None = None
    network_volume_id: str | None = None
    volume_gb: int = 40
    container_disk_gb: int = 30
    pod_name_prefix: str = "burst"

    # [sync]
    sync_paths: list[str] = field(default_factory=lambda: ["."])
    sync_excludes: list[str] = field(default_factory=lambda: list(DEFAULT_EXCLUDES))

    # [remote]
    workspace: str = "/workspace"
    project_dir: str = "/workspace/project"
    results_dir: str = "/workspace/runpod_results"
    bootstrap_cmd: str = ""
    env: dict[str, str] = field(default_factory=lambda: {"PYTHONUNBUFFERED": "1"})

    # [pull]
    pull_paths: list[PullMapping] = field(default_factory=list)
    pull_excludes: list[str] = field(default_factory=list)
    local_results_dir: str = "runpod_results"


def load_dotenv(path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from .env.runpod without extra deps."""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            out[k] = v
    return out


def build_env(project_root: Path) -> dict[str, str]:
    """Load process env plus defaults from <project_root>/.env.runpod and ~/.env.runpod."""
    env = os.environ.copy()
    for candidate in (project_root / ".env.runpod", Path.home() / ".env.runpod"):
        for k, v in load_dotenv(candidate).items():
            env.setdefault(k, v)
    return env


def _parse_pull_paths(raw: Any) -> list[PullMapping]:
    out: list[PullMapping] = []
    if not isinstance(raw, list):
        return out
    for item in raw:
        if isinstance(item, str):
            out.append(PullMapping(remote=item, local=item))
        elif isinstance(item, dict) and "remote" in item:
            remote = str(item["remote"])
            local = str(item.get("local", remote))
            out.append(PullMapping(remote=remote, local=local))
    return out


def load_config(config_path: Path | None, project_root: Path) -> BurstConfig:
    """Load runpod-burst.toml if present, otherwise return sensible defaults."""
    cfg = BurstConfig()
    path = config_path or (project_root / DEFAULT_CONFIG_FILENAME)
    if not path.is_file():
        if config_path is not None:
            raise FileNotFoundError(f"Config file not found: {config_path}")
        return cfg

    data = tomllib.loads(path.read_text(encoding="utf-8"))

    pod = data.get("pod") or {}
    if "gpu_id" in pod:
        cfg.gpu_id = str(pod["gpu_id"])
    if "gpu_count" in pod:
        cfg.gpu_count = int(pod["gpu_count"])
    if "image" in pod:
        cfg.image = str(pod["image"])
    if "template_id" in pod and pod["template_id"]:
        cfg.template_id = str(pod["template_id"])
    if "min_cuda_version" in pod:
        cfg.min_cuda_version = str(pod["min_cuda_version"])
    if "cloud_type" in pod:
        cfg.cloud_type = str(pod["cloud_type"]).upper()
    if "data_center_id" in pod and pod["data_center_id"]:
        cfg.data_center_id = str(pod["data_center_id"])
    if "network_volume_id" in pod and pod["network_volume_id"]:
        cfg.network_volume_id = str(pod["network_volume_id"])
    if "volume_gb" in pod:
        cfg.volume_gb = int(pod["volume_gb"])
    if "container_disk_gb" in pod:
        cfg.container_disk_gb = int(pod["container_disk_gb"])
    if "pod_name_prefix" in pod and pod["pod_name_prefix"]:
        cfg.pod_name_prefix = str(pod["pod_name_prefix"])

    sync = data.get("sync") or {}
    if "paths" in sync and isinstance(sync["paths"], list):
        cfg.sync_paths = [str(p) for p in sync["paths"]]
    if "excludes" in sync and isinstance(sync["excludes"], list):
        cfg.sync_excludes = [str(e) for e in sync["excludes"]]

    remote = data.get("remote") or {}
    if "workspace" in remote:
        cfg.workspace = str(remote["workspace"])
    if "project_dir" in remote:
        cfg.project_dir = str(remote["project_dir"])
    if "results_dir" in remote:
        cfg.results_dir = str(remote["results_dir"])
    if "bootstrap_cmd" in remote:
        cfg.bootstrap_cmd = str(remote["bootstrap_cmd"])
    if "env" in remote and isinstance(remote["env"], dict):
        merged_env = dict(cfg.env)
        for k, v in remote["env"].items():
            merged_env[str(k)] = str(v)
        cfg.env = merged_env

    pull = data.get("pull") or {}
    if "paths" in pull:
        cfg.pull_paths = _parse_pull_paths(pull["paths"])
    if "excludes" in pull and isinstance(pull["excludes"], list):
        cfg.pull_excludes = [str(e) for e in pull["excludes"]]
    if "local_results_dir" in pull and pull["local_results_dir"]:
        cfg.local_results_dir = str(pull["local_results_dir"])

    return cfg


STARTER_CONFIG_TOML = """\
# runpod-burst project configuration
# Docs: https://github.com/bhatakti-atama/runpod-burst

[pod]
gpu_id = "NVIDIA GeForce RTX 5090"
gpu_count = 1
image = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"
min_cuda_version = "12.8"
cloud_type = "SECURE"
volume_gb = 40
container_disk_gb = 30
pod_name_prefix = "burst"
# Optional: persist caches/datasets across pods on a RunPod Network Volume
# network_volume_id = "vol_xxxxxxxx"
# data_center_id = "US-TX-3"

[sync]
# Local paths (relative to this config file) synced to remote.project_dir
paths = ["."]
excludes = [
  ".git/",
  ".venv/",
  "**/__pycache__/",
  "**/.pytest_cache/",
  ".env",
  ".env.*",
  "*.pt",
  "*.pth",
  "*.ckpt",
  "*.mp4",
  "runpod_results/",
]

[remote]
workspace = "/workspace"
project_dir = "/workspace/project"
results_dir = "/workspace/runpod_results"
# Optional command run once per pod boot inside remote.project_dir before jobs start
bootstrap_cmd = ""
env = { PYTHONUNBUFFERED = "1" }

[pull]
# Artifacts to rsync back after the job completes (remote paths relative to remote.project_dir unless absolute)
paths = [
  { remote = "outputs/", local = "outputs/" },
]
excludes = []
local_results_dir = "runpod_results"
"""
