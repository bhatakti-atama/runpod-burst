# runpod-burst

**Zero-dependency CLI to burst GPU training & compute jobs on ephemeral RunPod pods, pull your artifacts back, and auto-terminate so you pay $0 for idle GPUs.**

No control-plane server. No Docker build step. No heavy multi-cloud daemon. Just Python 3.11+ stdlib + `runpodctl` + `ssh` + `rsync`.

---

## What it does in one command

```bash
runpod-burst run \
  --gpu-id "NVIDIA GeForce RTX 5090" \
  --cmd "python3 train.py --epochs 20 --out outputs/" \
  --pull outputs/
```

1. **Provisions** a RunPod GPU pod with direct SSH (`22/tcp`) and waits until `sshd` accepts your key (or reuses `--pod-id`).
2. **Syncs** your project directory via `rsync` (automatically skipping `.git`, `.venv`, `__pycache__`, checkpoints, and `.env*`).
3. **Runs** your optional `bootstrap_cmd` and launches your command (or multi-job `--queue`) **detached via `nohup setsid`** so SSH drops never kill training.
4. **Streams** live logs to your terminal — press `Ctrl+C` anytime to detach safely and re-attach later with `runpod-burst attach <POD_ID>`.
5. **Pulls** your outputs, logs, and `manifest.json` back via `rsync`.
6. **Cleans up automatically** with a **dual cost-safety net**:
   - Local side: verifies download, then **terminates** the pod (`$0` ongoing billing). If the job exits non-zero, it automatically downgrades `terminate` → `stop` so your logs stay inspectable.
   - Pod side: an `EXIT` trap stops the pod after `--pod-auto-stop-delay` (default `180s`) even if your laptop sleeps or loses internet.

---

## Installation

### Prerequisites
- Python **3.11+**
- `ssh`, `rsync`, `curl`
- [`runpodctl`](https://github.com/runpod/runpodctl) **v3.1.1+**

```bash
# Install runpodctl (Linux/macOS)
curl -sSL https://raw.githubusercontent.com/runpod/runpodctl/main/install.sh | sudo bash
runpodctl version
```

### Install `runpod-burst`

```bash
# With uv (recommended)
uv tool install git+https://github.com/bhatakti-atama/runpod-burst.git

# Or with pipx / pip
pipx install git+https://github.com/bhatakti-atama/runpod-burst.git

# Or from a local clone
pip install -e .
```

*(Zero runtime dependencies. Install `runpod-burst[yaml]` if you prefer YAML over JSON for multi-job queues.)*

---

## One-Time Setup (2 minutes)

1. **Create a scoped RunPod API key** at <https://console.runpod.io/user/settings> with the following permissions *(RunPod does not allow changing scopes after a key is created)*:

   **Developer API (REST):**
   | Scope | Permissions | Why it's needed |
   | --- | --- | --- |
   | **Pods** | Read, Write | Create, inspect, stop, and terminate pods |
   | **Volumes** | Read, Write | Attach/manage Network Volumes |
   | **Templates** | Read | Resolve `--template-id` |
   | **Authentication** | Read, Write | Register and verify SSH public keys (`runpodctl ssh`) |
   | **Catalog** | Read | Query live GPU stock, pricing, and data centers (`runpod-burst gpus`) |

   **GraphQL API (`api.runpod.io/graphql`):** **Read / Write** *(required by `runpodctl`)*  
   **Serverless endpoints (`api.runpod.ai`):** None needed *(leave all other scopes unchecked)*

   Save the key in `~/.env.runpod` or `./.env.runpod`:
   ```bash
   echo 'RUNPOD_API_KEY=rpa_YOUR_KEY_HERE' > ~/.env.runpod
   chmod 600 ~/.env.runpod
   ```

2. **Register an SSH key on RunPod** (must be done *before* creating a pod):
   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N ''   # skip if you already have one
   set -a && source ~/.env.runpod && set +a
   runpodctl ssh add-key --key-file ~/.ssh/id_ed25519.pub
   ```

3. **Verify prerequisites & check live GPU stock:**
   ```bash
   runpod-burst setup
   runpod-burst gpus --filter 5090
   ```

---

## Usage

### 1. Always dry-run first (free, provisions nothing)

```bash
runpod-burst run \
  --cmd "python3 train.py --epochs 10" \
  --pull outputs/ \
  --dry-run
```

### 2. Run a single job (auto-pull + auto-terminate)

```bash
runpod-burst run \
  --gpu-id "NVIDIA GeForce RTX 5090" \
  --bootstrap-cmd "uv sync" \
  --cmd "uv run python train.py --epochs 10 --out outputs/" \
  --pull outputs/
```

### 3. Detach and re-attach later

Press `Ctrl+C` while logs are streaming (or pass `--detach`). Training keeps running on the pod, and the pod's `EXIT` trap will stop it if it finishes while you're away.

```bash
# Re-attach to stream remaining logs, pull artifacts, and terminate when done
runpod-burst attach <POD_ID>

# Or just pull artifacts at any time without stopping the pod
runpod-burst pull <POD_ID>
```

### 4. Configure your project once with `runpod-burst.toml`

Generate a starter config in your project root:

```bash
runpod-burst init
```

Edit `runpod-burst.toml` (see [`examples/runpod-burst.toml`](examples/runpod-burst.toml)):

```toml
[pod]
gpu_id = "NVIDIA GeForce RTX 5090"
image = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"
min_cuda_version = "12.8"
volume_gb = 40
# Optional: attach a Network Volume so uv/pip/HuggingFace caches persist across pods
# network_volume_id = "vol_xxxxxxxx"
# data_center_id = "US-TX-3"

[sync]
paths = ["."]
excludes = [".git/", ".venv/", "**/__pycache__/", ".env*", "*.pt", "*.mp4", "runpod_results/"]

[remote]
project_dir = "/workspace/project"
bootstrap_cmd = "uv sync"
env = { PYTHONUNBUFFERED = "1" }

[pull]
paths = [
  { remote = "outputs/", local = "outputs/" },
]
```

Now running a burst is just:

```bash
runpod-burst run --cmd "uv run python train.py"
```

Precedence order: **CLI flags > `.env.runpod` > `runpod-burst.toml` > defaults**.

### 5. Run a multi-job overnight queue (with resume + artifact chaining)

Write a JSON (zero-dep) or YAML queue manifest (see [`examples/queue.json`](examples/queue.json) / [`examples/queue.yaml`](examples/queue.yaml)):

```json
{
  "jobs": [
    {
      "name": "stage1_pretrain",
      "cmd": "python3 train.py --epochs 20 --out outputs/stage1",
      "artifact_glob": "outputs/stage1/*.pt"
    },
    {
      "name": "stage2_finetune",
      "from_job": "stage1_pretrain",
      "cmd": "python3 train.py --epochs 10 --init \"$PREV_ARTIFACT\" --out outputs/stage2",
      "artifact_glob": "outputs/stage2/*.onnx",
      "post_cmd": "echo \"Exported: $JOB_ARTIFACT\""
    }
  ]
}
```

Launch the entire burst on one pod:

```bash
runpod-burst run --queue examples/queue.json
```

- Each completed job writes a `.done` marker so re-runs skip finished stages.
- `from_job` automatically resolves the previous job's newest `artifact_glob` match and exposes it as `$PREV_ARTIFACT`.
- `post_cmd` runs after a job succeeds with `$JOB_ARTIFACT` set.
- Every run writes `runpod_results/<batch_id>/manifest.json` with timings, exit codes, and artifact paths.

---

## CLI Reference

| Command | Description |
| --- | --- |
| `runpod-burst setup` | Check `ssh`, `rsync`, `runpodctl`, `RUNPOD_API_KEY`, and registered SSH keys |
| `runpod-burst init` | Create a starter `runpod-burst.toml` in the current directory |
| `runpod-burst gpus [--filter 5090]` | Show live RunPod GPU stock, VRAM, pricing, and data centers |
| `runpod-burst status` | List all pods on your RunPod account |
| `runpod-burst run --cmd "..."` | Provision, sync, run single command, pull artifacts, and clean up |
| `runpod-burst run --queue jobs.json` | Provision, sync, run sequential resumable queue, pull, and clean up |
| `runpod-burst attach <POD_ID>` | Re-attach to a detached pod, pull results on completion, and clean up |
| `runpod-burst pull <POD_ID>` | Sync `manifest.json`, logs, and configured `[pull]` paths from a pod |
| `runpod-burst stop <POD_ID>` | Stop a pod (stops GPU billing, keeps disk) |
| `runpod-burst terminate <POD_ID>` | Delete a pod (`$0` ongoing billing) |

### Cost-Safety Flags

| Flag | Default | Behavior |
| --- | --- | --- |
| `--on-finish terminate` | `terminate` | Deletes pod after verified pull (`$0` ongoing). Auto-downgrades to `stop` if job fails. |
| `--on-finish stop` | — | Stops GPU billing after pull but keeps pod disk. |
| `--on-finish keep` | — | Leaves pod running for interactive SSH inspection. |
| `--pod-auto-stop-delay 180` | `180` (sec) | Pod-side `EXIT` trap fallback if local machine sleeps/disconnects (`-1` to disable). |
| `--dry-run` | `false` | Prints every `runpodctl`, `ssh`, and `rsync` command without creating a pod. |

---

## Where It Fits (and Why Not SkyPilot?)

`runpod-burst` intentionally targets a narrow sweet spot: **solo engineers, researchers, and small labs who already use RunPod and want a zero-dependency, single-command burst workflow**.

| Tool | Best for | Trade-off |
| --- | --- | --- |
| [`runpodctl`](https://github.com/runpod/runpodctl) | Low-level pod, volume, and SSH CRUD | No code sync, detached runner, log streaming, artifact pull, or auto-terminate loop |
| [`runpod-python` Flash](https://github.com/runpod/runpod-python) | Code-first `@app.task` / serverless Python functions | Decorator-first; awkward when you already have a normal repo, `uv`/conda env, and CLI scripts |
| [`SkyPilot`](https://github.com/skypilot-org/skypilot) / [`dstack`](https://github.com/dstackai/dstack) | Multi-cloud teams, distributed multi-node clusters, managed spot recovery | Heavy dependency tree, local API server / control plane, and state DB overhead |
| **`runpod-burst`** | **1-pod RunPod bursts & overnight queues with $0 idle billing** | **RunPod-only, single-pod sequential execution** |

### Why we didn't use SkyPilot
SkyPilot (`sky launch --down`) is great if you need multi-cloud failover, multi-node clusters, or managed spot jobs across AWS/GCP/RunPod. For a single-developer RunPod workflow, we skipped it because:
- **Zero runtime dependencies & no control plane:** `runpod-burst` is ~1,000 lines of Python stdlib wrapping `runpodctl`, `ssh`, and `rsync` — nothing to run in the background, no state database, and no multi-cloud SDK stack to maintain.
- **Direct, inspectable mechanics:** `--dry-run` prints the exact `runpodctl`, `ssh`, and `rsync` commands that will run. If anything goes wrong, you have a plain SSH target, `worker.log`, and `STATUS` file on `/workspace`.
- **Dual cost-safety net:** Verified local `rsync` pull → `terminate` (downgrading to `stop` on failure) **plus** a pod-side `EXIT` trap that stops the pod if your laptop sleeps or loses internet.

## Limitations

- **RunPod-only:** Does not abstract AWS, GCP, Lambda, or Vast.ai.
- **Single-pod, sequential queues:** Runs one pod per invocation and executes `--queue` jobs sequentially (no built-in multi-pod parallel fan-out or distributed multi-node orchestration).
- **No automatic GPU/datacenter fallback:** If your requested `--gpu-id` has no stock, creation fails immediately rather than automatically failing over to another GPU class or cloud.
- **No spot/preemption migration:** Uses on-demand pods; `.done` markers let you resume a queue on the same volume, but it does not automatically reprovision across pods on preemption.
- **Requires direct SSH (`22/tcp`) + `rsync`:** Uses direct TCP SSH for fast `rsync` transfers (auto-installs `rsync` via `apt-get` on Debian/Ubuntu pods if missing).
- **Coupled to `runpodctl` CLI:** Depends on `runpodctl` v3.1.1+ JSON output shapes (though `parse_ssh_info` supports multiple known response formats).

---

## Development

```bash
PYTHONPATH=src pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
