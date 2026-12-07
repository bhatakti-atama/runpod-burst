#!/usr/bin/env python3
"""Sequential resumable job-queue runner executed inside a RunPod worker pod.

Reads a JSON or YAML manifest of shell jobs, executes each job inside ``--workdir``,
skips already-completed jobs via ``.done`` markers if a pod restarts mid-batch,
supports artifact chaining via ``from_job`` (exposing ``$PREV_ARTIFACT``), runs
optional ``post_cmd`` hooks (exposing ``$JOB_ARTIFACT``), and writes an atomic
``manifest.json`` summary.

Uses Python 3 stdlib only for JSON queues (PyYAML is imported lazily for YAML).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def load_queue(path: Path) -> list[dict[str, Any]]:
    """Load jobs list from a JSON or YAML queue manifest."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "PyYAML is required to read YAML queue files. "
                "Install PyYAML on the pod or use a .json queue manifest."
            ) from exc
        data = yaml.safe_load(text)

    if isinstance(data, list):
        jobs = data
    elif isinstance(data, dict) and isinstance(data.get("jobs"), list):
        jobs = data["jobs"]
    else:
        raise ValueError(f"Queue file {path} must be a list or a mapping with a 'jobs' list.")

    if not jobs:
        raise ValueError(f"Queue file {path} contains no jobs.")

    for idx, job in enumerate(jobs):
        if not isinstance(job, dict):
            raise ValueError(f"Job #{idx} must be a mapping.")
        for req in ("name", "cmd"):
            if req not in job or not str(job[req]).strip():
                raise ValueError(f"Job #{idx} is missing required field '{req}'.")
    return jobs


def newest_artifact(workdir: Path, pattern: str | None) -> Path | None:
    """Return the most recently modified file matching ``pattern`` (relative to workdir or absolute)."""
    if not pattern:
        return None
    raw = Path(pattern)
    search = str(raw) if raw.is_absolute() else str(workdir / pattern)
    matches = [Path(p) for p in glob.glob(search, recursive=True) if Path(p).is_file()]
    if not matches:
        return None
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0]


def _write_manifest(manifest_path: Path, records: list[dict[str, Any]]) -> None:
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "jobs": records,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(manifest_path)


def run_queue(
    queue_path: Path,
    workdir: Path,
    results_dir: Path,
    manifest_path: Path,
    dry_run: bool = False,
) -> int:
    jobs = load_queue(queue_path)
    results_dir.mkdir(parents=True, exist_ok=True)
    completed_artifacts: dict[str, str] = {}
    records: list[dict[str, Any]] = []

    for idx, job in enumerate(jobs):
        name = str(job["name"])
        cmd = str(job["cmd"])
        job_cwd = workdir / str(job["cwd"]) if job.get("cwd") else workdir
        artifact_glob = str(job["artifact_glob"]) if job.get("artifact_glob") else None
        safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_") or f"job{idx}"
        done_marker = results_dir / f"job_{idx:02d}_{safe_name}.done"

        prev_artifact: str | None = None
        if job.get("from_job"):
            prev_name = str(job["from_job"])
            if prev_name in completed_artifacts:
                prev_artifact = completed_artifacts[prev_name]
            elif not dry_run:
                raise RuntimeError(
                    f"Job '{name}' requested from_job='{prev_name}', "
                    f"but no artifact was recorded for '{prev_name}'."
                )

        if dry_run:
            print(f"[runpod-burst DRY-RUN] job {idx} ({name}): {cmd}", flush=True)
            records.append({"name": name, "cmd": cmd, "status": "dry_run"})
            continue

        if done_marker.exists():
            saved: dict[str, Any] = {}
            try:
                saved = json.loads(done_marker.read_text(encoding="utf-8"))
            except Exception:
                saved = {}
            art = saved.get("artifact")
            if not art and artifact_glob:
                found = newest_artifact(job_cwd, artifact_glob)
                art = str(found) if found else None
            if art:
                completed_artifacts[name] = str(art)
            print(f"[runpod-burst] Skipping already-completed job '{name}' ({done_marker.name})", flush=True)
            records.append(
                {
                    "name": name,
                    "cmd": cmd,
                    "status": "skipped_done",
                    "artifact": art,
                }
            )
            _write_manifest(manifest_path, records)
            continue

        env = os.environ.copy()
        env["JOB_NAME"] = name
        env["JOB_INDEX"] = str(idx)
        if prev_artifact:
            env["PREV_ARTIFACT"] = prev_artifact
        if isinstance(job.get("env"), dict):
            for k, v in job["env"].items():
                env[str(k)] = str(v)

        print(f"[runpod-burst] === Job {idx + 1}/{len(jobs)}: {name} ===", flush=True)
        print(f"[runpod-burst] CMD: {cmd}", flush=True)
        t0 = time.monotonic()
        rc = subprocess.call(["bash", "-lc", cmd], cwd=job_cwd, env=env)
        elapsed_s = round(time.monotonic() - t0, 1)

        art_path = newest_artifact(job_cwd, artifact_glob)
        art_str = str(art_path) if art_path else None
        record: dict[str, Any] = {
            "name": name,
            "cmd": cmd,
            "cwd": str(job_cwd),
            "elapsed_sec": elapsed_s,
            "exit_code": rc,
            "artifact": art_str,
            "status": "success" if rc == 0 else "failed",
        }

        if rc != 0:
            records.append(record)
            _write_manifest(manifest_path, records)
            print(f"[runpod-burst] Job '{name}' failed (exit={rc}). Stopping queue.", flush=True)
            return rc

        if art_str:
            completed_artifacts[name] = art_str

        post_cmd = job.get("post_cmd")
        if post_cmd:
            post_env = env.copy()
            if art_str:
                post_env["JOB_ARTIFACT"] = art_str
            print(f"[runpod-burst] Running post_cmd for '{name}': {post_cmd}", flush=True)
            post_rc = subprocess.call(["bash", "-lc", str(post_cmd)], cwd=job_cwd, env=post_env)
            record["post_cmd_exit_code"] = post_rc
            if post_rc != 0:
                record["status"] = "post_cmd_failed"
                records.append(record)
                _write_manifest(manifest_path, records)
                return post_rc

        done_marker.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        records.append(record)
        _write_manifest(manifest_path, records)
        print(
            f"[runpod-burst] Finished '{name}' in {elapsed_s}s"
            + (f" (artifact={art_str})" if art_str else ""),
            flush=True,
        )

    if dry_run:
        _write_manifest(manifest_path, records)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sequential resumable job-queue runner.")
    parser.add_argument("--queue", type=Path, required=True, help="JSON or YAML queue manifest")
    parser.add_argument("--workdir", type=Path, default=Path.cwd(), help="Working directory for jobs")
    parser.add_argument("--results-dir", type=Path, required=True, help="Directory for .done markers")
    parser.add_argument("--manifest", type=Path, required=True, help="Output manifest.json path")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    args = parser.parse_args(argv)
    return run_queue(args.queue, args.workdir, args.results_dir, args.manifest, dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
