#!/usr/bin/env bash
# runpod-burst — Generic Pod-Side Bootstrap & Detached Job Worker
#
# Uploaded automatically to /workspace/.runpod-burst/worker.sh by `runpod-burst run`.
# Features:
#   - Sources /etc/rp_environment so RUNPOD_POD_ID and pod env vars work over SSH.
#   - Persists uv/pip/torch/hf caches under /workspace/.cache (reused across pods on a Network Volume).
#   - Runs an optional project bootstrap command (--bootstrap-cmd) inside --project-dir.
#   - Runs either a single shell command (--cmd) or a sequential resumable queue (--queue).
#   - Writes STATUS (RUNNING / SUCCESS / FAILED:<code>) and manifest.json for local streaming/pull.
#   - Optional cost-safety EXIT trap (--auto-stop-delay-sec N) so idle GPUs stop automatically
#     even if your local machine disconnects or sleeps.

set -euo pipefail

ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
log() { echo "[runpod-burst $(ts)] $*" >&2; }
die() { log "ERROR: $*"; exit 1; }

# Load RunPod PID-1 environment variables when invoked over SSH (SSH shells don't inherit --env)
if [[ -f /etc/rp_environment ]]; then
  # shellcheck disable=SC1091
  set -a
  source /etc/rp_environment
  set +a
fi

WORKSPACE_ROOT="${RUNPOD_WORKSPACE:-/workspace}"
PROJECT_DIR="${WORKSPACE_ROOT}/project"
RESULTS_ROOT="${WORKSPACE_ROOT}/runpod_results"
RUNNER_DIR="${WORKSPACE_ROOT}/.runpod-burst"
BATCH_ID="$(date -u +%Y%m%d_%H%M%S)"

CMD_STR=""
JOB_NAME="job"
ARTIFACT_GLOB=""
POST_CMD=""
QUEUE_FILE=""
BOOTSTRAP_CMD=""
AUTO_STOP="false"
AUTO_STOP_DELAY_SEC="0"

usage() {
  cat <<'EOF'
Usage: worker.sh [OPTIONS]

Job mode (provide one of --cmd or --queue):
  --cmd <SHELL_CMD>             Single shell command to run inside --project-dir
  --job-name <NAME>             Name recorded in manifest.json (default: job)
  --artifact-glob <GLOB>        Optional glob (relative to project-dir) to record newest artifact
  --post-cmd <CMD>              Optional shell command run after --cmd succeeds
  --queue <PATH>                JSON or YAML sequential job queue manifest

Paths & lifecycle:
  --workspace <DIR>             Workspace root (default: /workspace)
  --project-dir <DIR>           Synced project directory (default: /workspace/project)
  --results-root <DIR>          Root directory for batch metadata (default: /workspace/runpod_results)
  --runner-dir <DIR>            Directory containing queue_runner.py (default: /workspace/.runpod-burst)
  --batch-id <ID>               Batch identifier
  --bootstrap-cmd <CMD>         Optional shell command run once inside --project-dir before jobs
  --auto-stop                   Stop pod via runpodctl on exit (success or failure)
  --auto-stop-delay-sec <SEC>   Wait N seconds before auto-stopping (lets local rsync finish)
  -h, --help                    Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cmd) CMD_STR="$2"; shift 2 ;;
    --job-name) JOB_NAME="$2"; shift 2 ;;
    --artifact-glob) ARTIFACT_GLOB="$2"; shift 2 ;;
    --post-cmd) POST_CMD="$2"; shift 2 ;;
    --queue) QUEUE_FILE="$2"; shift 2 ;;
    --workspace) WORKSPACE_ROOT="$2"; shift 2 ;;
    --project-dir) PROJECT_DIR="$2"; shift 2 ;;
    --results-root) RESULTS_ROOT="$2"; shift 2 ;;
    --runner-dir) RUNNER_DIR="$2"; shift 2 ;;
    --batch-id) BATCH_ID="$2"; shift 2 ;;
    --bootstrap-cmd) BOOTSTRAP_CMD="$2"; shift 2 ;;
    --auto-stop) AUTO_STOP="true"; shift ;;
    --auto-stop-delay-sec) AUTO_STOP_DELAY_SEC="$2"; AUTO_STOP="true"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown argument: $1" ;;
  esac
done

if [[ -z "${QUEUE_FILE}" && -z "${CMD_STR}" ]]; then
  usage
  die "Must provide either --cmd <SHELL_CMD> or --queue <PATH>."
fi

export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${WORKSPACE_ROOT}/.cache/uv}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${WORKSPACE_ROOT}/.cache/pip}"
export HF_HOME="${HF_HOME:-${WORKSPACE_ROOT}/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-${WORKSPACE_ROOT}/.cache/torch}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${WORKSPACE_ROOT}/.cache/torchinductor}"
export PATH="${HOME}/.local/bin:${PATH}"

RESULTS_DIR="${RESULTS_ROOT}/${BATCH_ID}"
mkdir -p "${RESULTS_DIR}" "${UV_CACHE_DIR}" "${PIP_CACHE_DIR}" "${HF_HOME}" "${TORCH_HOME}" "${TORCHINDUCTOR_CACHE_DIR}"

STATUS_FILE="${RESULTS_DIR}/STATUS"
MANIFEST_FILE="${RESULTS_DIR}/manifest.json"
ACTIVE_BATCH_FILE="${RESULTS_ROOT}/ACTIVE_BATCH"
echo "${BATCH_ID}" > "${ACTIVE_BATCH_FILE}"
echo "RUNNING" > "${STATUS_FILE}"

# ---------------------------------------------------------------------------
# Exit trap: record final status + optional cost-safety auto-stop
# ---------------------------------------------------------------------------
cleanup_and_maybe_stop() {
  local exit_code=$?
  if [[ "${exit_code}" -eq 0 ]]; then
    echo "SUCCESS" > "${STATUS_FILE}"
    log "Batch ${BATCH_ID} completed successfully. Manifest: ${MANIFEST_FILE}"
  else
    echo "FAILED:${exit_code}" > "${STATUS_FILE}"
    log "Batch ${BATCH_ID} FAILED with exit code ${exit_code}."
  fi

  if [[ "${AUTO_STOP}" == "true" ]]; then
    if [[ "${AUTO_STOP_DELAY_SEC}" -gt 0 ]]; then
      log "Auto-stop enabled: waiting ${AUTO_STOP_DELAY_SEC}s for local artifact download..."
      sleep "${AUTO_STOP_DELAY_SEC}"
    fi
    if [[ -f "${ACTIVE_BATCH_FILE}" ]] && [[ "$(cat "${ACTIVE_BATCH_FILE}")" != "${BATCH_ID}" ]]; then
      log "Skipping auto-stop: a newer batch ($(cat "${ACTIVE_BATCH_FILE}")) is now active on this pod."
      return 0
    fi
    if [[ -n "${RUNPOD_POD_ID:-}" ]] && command -v runpodctl >/dev/null 2>&1; then
      log "Auto-stopping RunPod pod ${RUNPOD_POD_ID} to prevent idle GPU billing..."
      runpodctl pod stop "${RUNPOD_POD_ID}" 2>/dev/null \
        || runpodctl stop pod "${RUNPOD_POD_ID}" \
        || log "WARNING: runpodctl pod stop failed (exit $?)."
    else
      log "WARNING: --auto-stop requested, but RUNPOD_POD_ID or runpodctl is unavailable."
    fi
  fi
}
trap cleanup_and_maybe_stop EXIT

# ---------------------------------------------------------------------------
# 1. Environment & GPU diagnostics
# ---------------------------------------------------------------------------
log "Starting worker (batch=${BATCH_ID}, project=${PROJECT_DIR}, results=${RESULTS_DIR})"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | while read -r line; do
    log "GPU: ${line}"
  done
else
  log "WARNING: nvidia-smi not found."
fi

[[ -d "${PROJECT_DIR}" ]] || die "Project directory not found: ${PROJECT_DIR}"
cd "${PROJECT_DIR}"

# ---------------------------------------------------------------------------
# 2. Optional user bootstrap command
# ---------------------------------------------------------------------------
if [[ -n "${BOOTSTRAP_CMD}" ]]; then
  log "Running bootstrap_cmd: ${BOOTSTRAP_CMD}"
  bash -lc "${BOOTSTRAP_CMD}"
fi

# ---------------------------------------------------------------------------
# 3. Execute single job or sequential queue via queue_runner.py
# ---------------------------------------------------------------------------
export RUNPOD_BURST_BATCH_ID="${BATCH_ID}"
export RUNPOD_BURST_RESULTS_DIR="${RESULTS_DIR}"
export RUNPOD_BURST_MANIFEST="${MANIFEST_FILE}"
export RUNPOD_BURST_PROJECT_DIR="${PROJECT_DIR}"

QUEUE_RUNNER="${RUNNER_DIR}/queue_runner.py"
[[ -f "${QUEUE_RUNNER}" ]] || die "queue_runner.py not found at ${QUEUE_RUNNER}"

if [[ -n "${QUEUE_FILE}" ]]; then
  [[ -f "${QUEUE_FILE}" ]] || die "Queue file not found: ${QUEUE_FILE}"
  log "Running sequential job queue: ${QUEUE_FILE}"
  python3 "${QUEUE_RUNNER}" \
    --queue "${QUEUE_FILE}" \
    --workdir "${PROJECT_DIR}" \
    --results-dir "${RESULTS_DIR}" \
    --manifest "${MANIFEST_FILE}"
else
  log "Running single job '${JOB_NAME}': ${CMD_STR}"
  TMP_QUEUE="${RESULTS_DIR}/single_job.json"
  python3 - "${TMP_QUEUE}" "${JOB_NAME}" "${CMD_STR}" "${ARTIFACT_GLOB}" "${POST_CMD}" <<'PY'
import json, sys
out_path, name, cmd, artifact_glob, post_cmd = sys.argv[1:]
job = {"name": name, "cmd": cmd}
if artifact_glob:
    job["artifact_glob"] = artifact_glob
if post_cmd:
    job["post_cmd"] = post_cmd
with open(out_path, "w", encoding="utf-8") as f:
    json.dump({"jobs": [job]}, f, indent=2)
PY
  python3 "${QUEUE_RUNNER}" \
    --queue "${TMP_QUEUE}" \
    --workdir "${PROJECT_DIR}" \
    --results-dir "${RESULTS_DIR}" \
    --manifest "${MANIFEST_FILE}"
fi
