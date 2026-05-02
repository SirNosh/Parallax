# Parallax — Setup & Walkthrough

A complete guide to setting up, configuring, and running the Parallax edge-cloud desktop automation agent.

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Installation](#2-installation)
3. [Google Cloud Setup (Gemini 3.1 Pro)](#3-google-cloud-setup-gemini-31-pro)
4. [Local VLM Setup (vLLM + Holo2-4B)](#4-local-vlm-setup-vllm--holo2-4b)
5. [Configuration](#5-configuration)
6. [Running Parallax](#6-running-parallax)
7. [Running Tests](#7-running-tests)
8. [Architecture Overview](#8-architecture-overview)
9. [Safety Model](#9-safety-model)
10. [Crash Recovery](#10-crash-recovery)
11. [Troubleshooting](#11-troubleshooting)

---

## 1. Prerequisites

### Hardware

| Component | Requirement |
|---|---|
| **GPU** | NVIDIA GPU with >= 12 GB VRAM (tested on RTX 4070 SUPER) |
| **CUDA** | CUDA 12.1+ with cuDNN installed |
| **RAM** | 16 GB+ system memory recommended |
| **OS** | Windows 11 (DPI-aware automation relies on Win32 APIs) |
| **Display** | Single or multi-monitor — the agent auto-detects resolution and DPI |

### Software

| Tool | Version | Purpose |
|---|---|---|
| **Python** | 3.11+ | Runtime (3.11 required for `tomllib` in stdlib) |
| **pip** | Latest | Package installation |
| **Git** | Any | Version control |
| **Google Cloud CLI** (`gcloud`) | Latest | Authentication for Vertex AI |
| **PowerShell** | 5.1+ (ships with Win11) | vLLM launch script |

### Accounts

- **Google Cloud** account with billing enabled and Vertex AI API activated
- A GCP **project** with the Generative AI API (`aiplatform.googleapis.com`) enabled

---

## 2. Installation

### Clone and install

```bash
git clone <your-repo-url> parallax
cd parallax

# Create a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate     # Windows
# source .venv/bin/activate  # Linux/macOS

# Install Parallax with all dependencies
pip install -e ".[dev]"
```

This installs:
- **Runtime**: `google-genai`, `openai`, `httpx`, `pydantic`, `pyautogui`, `Pillow`, `numpy`, `structlog`
- **Dev**: `pytest`, `pytest-asyncio`, `pytest-mock`, `ruff`, `mypy`

### Verify installation

```bash
parallax --help
```

You should see:

```
usage: parallax [-h] [--config CONFIG] [--resume] [--vlm-backend {holo2,groundnext,mock}] [intent]
```

---

## 3. Google Cloud Setup (Gemini 3.1 Pro)

Parallax uses Gemini 3.1 Pro via Vertex AI for two things:
- **Orchestrator** (Phase 1): Decomposes your intent into a step-by-step TaskLedger
- **Watchdog** (Phase 3): Evaluates execution results and decides what to do next

### Step-by-step

1. **Create a GCP project** (or use an existing one):
   ```bash
   gcloud projects create my-parallax-project
   gcloud config set project my-parallax-project
   ```

2. **Enable the Vertex AI API**:
   ```bash
   gcloud services enable aiplatform.googleapis.com
   ```

3. **Authenticate** — pick ONE method:

   **Option A: Application Default Credentials (easiest for local dev)**
   ```bash
   gcloud auth application-default login
   ```
   This opens a browser window. Sign in and grant access. No service account file needed.

   **Option B: Service account key (for headless / CI environments)**
   ```bash
   gcloud iam service-accounts create parallax-sa --display-name="Parallax Agent"
   gcloud projects add-iam-policy-binding my-parallax-project \
       --member="serviceAccount:parallax-sa@my-parallax-project.iam.gserviceaccount.com" \
       --role="roles/aiplatform.user"
   gcloud iam service-accounts keys create key.json \
       --iam-account=parallax-sa@my-parallax-project.iam.gserviceaccount.com
   ```
   Then set the environment variable:
   ```bash
   set GOOGLE_APPLICATION_CREDENTIALS=C:\path\to\key.json
   ```

4. **Set your project ID** — either:
   ```bash
   # Environment variable (recommended)
   set GOOGLE_CLOUD_PROJECT=my-parallax-project

   # Or in config.toml
   [cloud]
   project_id = "my-parallax-project"
   ```

5. **Verify access**:
   ```bash
   python -c "from google import genai; c = genai.Client(vertexai=True, project='my-parallax-project', location='us-central1'); print('OK')"
   ```

### Cost awareness

| Item | Cost |
|---|---|
| Input tokens | $2.00 / 1M tokens |
| Output tokens | $12.00 / 1M tokens |

A typical task (5 bursts, 1 plan + 5 watchdog calls) uses roughly 10K–50K tokens total. Budget ceiling tracking is built into the iteration guards (max 50 bursts per session, max 3 full recalculates).

---

## 4. Local VLM Setup (vLLM + Holo2-4B)

The local VLM handles real-time screen grounding — it looks at a screenshot and returns the (x, y) coordinates of the UI element you want to click. It runs as a separate process on your GPU.

### Install vLLM

On Windows, use the `vllm-windows` fork:

```bash
pip install vllm
```

> If the standard `pip install vllm` fails on Windows, check https://github.com/vllm-project/vllm for the latest Windows installation instructions or Docker-based setup.

### Download the model

The model downloads automatically on first launch. Holo2-4B is ~8 GB in BF16.

Alternatively, pre-download:
```bash
huggingface-cli download Hcompany/Holo2-4B
```

### Start the vLLM server

Open a **separate terminal** and run:

```powershell
cd parallax
.\scripts\start_vllm.ps1
```

This runs:
```
vllm serve Hcompany/Holo2-4B --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.85 --port 8000
```

Wait until you see `Uvicorn running on http://0.0.0.0:8000` — the server is ready.

### Verify the server

```bash
curl http://localhost:8000/v1/models
```

You should see a JSON response listing `Hcompany/Holo2-4B`.

### Alternative: GroundNext-3B (less VRAM)

If you hit OOM errors with Holo2-4B, switch to the smaller model:

```powershell
.\scripts\start_vllm.ps1 -Model "ServiceNow/GroundNext-3B" -MaxModelLen 2048
```

Then update your config or CLI flag:
```bash
parallax --vlm-backend groundnext "your task"
```

### VRAM budget

| Model | BF16 Size | Remaining for KV Cache |
|---|---|---|
| Holo2-4B | ~8 GB | ~4 GB |
| GroundNext-3B | ~6 GB | ~6 GB |

If still tight, reduce `--max-model-len` to 2048 or use `--dtype float16`.

---

## 5. Configuration

### Environment variables

Copy the example and fill in your values:

```bash
cp .env.example .env
```

```env
GOOGLE_CLOUD_PROJECT=my-parallax-project
GOOGLE_APPLICATION_CREDENTIALS=path/to/key.json   # Only if using service account
PARALLAX_VLM_ENDPOINT=http://localhost:8000/v1     # Optional override
PARALLAX_LOG_LEVEL=INFO                            # DEBUG for verbose output
```

### config.toml

The main config file at the project root. Key settings:

```toml
[general]
burst_size = 3              # Steps per burst before cloud checkpoint
max_bursts = 50             # Safety cap on total bursts per session
log_level = "INFO"          # INFO, DEBUG, WARNING, ERROR

[cloud]
project_id = ""             # Set via GOOGLE_CLOUD_PROJECT env var
model_id = "gemini-3.1-pro-preview"
temperature = 0.2           # Lower = more deterministic plans

[edge]
vlm_backend = "holo2"       # "holo2", "groundnext", or "mock"
vlm_endpoint = "http://localhost:8000/v1"
confidence_threshold = 0.7  # VLM must be this confident to proceed

[safety]
enable_blocklist = true     # Block dangerous actions (Ctrl+Alt+Del, etc.)
enable_confirmation = true  # Prompt before destructive actions
enable_rollback = true      # Snapshot files before modifying them
```

All settings have sensible defaults. You only need to set `GOOGLE_CLOUD_PROJECT` to get started.

---

## 6. Running Parallax

### Quick start (mock VLM, no GPU needed)

Test the full pipeline without a real VLM or Gemini (uses mock components):

```bash
parallax --vlm-backend mock "Open Notepad and type Hello World"
```

> Note: Mock mode still requires Gemini API access for planning. For fully offline testing, use the unit tests instead.

### Full run (live)

Make sure both services are running:
1. vLLM server (Terminal 1): `.\scripts\start_vllm.ps1`
2. Gemini access configured (see Section 3)

Then:

```bash
# Pass intent directly
parallax "Open Notepad and type Hello World"

# Or get prompted interactively
parallax
# → [INPUT] What would you like me to do?

# Use a custom config
parallax --config path/to/custom.toml "your task"

# Override VLM backend from CLI
parallax --vlm-backend groundnext "your task"
```

### What happens when you run it

```
[INIT] Display: 2560x1440 @ 1.25x DPI, 1 monitor(s)
[INTENT] Open Notepad and type Hello World

[PLAN] Generated 4 steps for: Open Notepad and type Hello World
  1. [click] Windows search bar or Start menu
  2. [type] Search input field
  3. [click] Notepad application in search results
  4. [type] Text editing area in Notepad

[BURST 1] Executing 3 step(s)...
  [WATCHDOG] CONTINUE: Steps 1-3 completed successfully...

[BURST 2] Executing 1 step(s)...
  [WATCHDOG] TERMINATE: Task completed successfully

[DONE] Task completed: Open Notepad and type Hello World
```

### CLI flags

| Flag | Description |
|---|---|
| `intent` | The task to perform (positional, optional — prompts if omitted) |
| `--config PATH` | Path to an alternative `config.toml` |
| `--resume` | Resume from the last saved checkpoint after a crash |
| `--vlm-backend {holo2,groundnext,mock}` | Override the VLM backend |

### Emergency stop

- **Mouse to corner**: PyAutoGUI's failsafe is enabled — move the mouse to any screen corner to trigger an immediate abort.
- **Ctrl+C**: Interrupts the agent. State is checkpointed so you can `--resume` later.

---

## 7. Running Tests

### Unit tests (no GPU, no API keys needed)

```bash
# Run all 73 unit tests
pytest tests/unit/ -v

# Run a specific test file
pytest tests/unit/test_schemas.py -v

# Run a specific test class
pytest tests/unit/test_blocklist.py::TestActionFilter -v
```

### Integration tests (require live services)

```bash
# VLM integration (requires vLLM running on localhost:8000)
pytest tests/integration/test_vlm_client.py -v

# Gemini integration (requires GOOGLE_CLOUD_PROJECT set)
pytest tests/integration/test_gemini_client.py -v

# End-to-end executor test (uses mocks, no live services)
pytest tests/integration/test_executor_e2e.py -v
```

### Linting and type checking

```bash
ruff check src/
mypy src/parallax/
```

### Confidence calibration (requires vLLM + labeled dataset)

```bash
python scripts/calibrate_confidence.py --dataset path/to/labels.json --backend holo2
```

The dataset JSON format:
```json
[
  {
    "screenshot": "path/to/screenshot.png",
    "task": "Click the Save button",
    "ground_truth_x": 450,
    "ground_truth_y": 320,
    "tolerance_px": 30
  }
]
```

---

## 8. Architecture Overview

Parallax uses a three-phase loop:

```
                    +-----------+
                    |   User    |
                    |  Intent   |
                    +-----+-----+
                          |
                          v
               +----------+----------+
               |   Phase 1: PLAN     |  Cloud (Gemini 3.1 Pro)
               |   Intent + T_0     |
               |   → TaskLedger     |
               +----------+----------+
                          |
                          v
               +----------+----------+
           +-->|  Phase 2: EXECUTE   |  Edge (Holo2-4B + PyAutoGUI)
           |   |  Burst of N=3      |
           |   |  steps with VLM    |
           |   |  grounding         |
           |   +----------+----------+
           |              |
           |              v
           |   +----------+----------+
           |   |  Phase 3: EVALUATE  |  Cloud (Gemini 3.1 Pro)
           |   |  Trace + T_N       |
           |   |  → Directive       |
           |   +----------+----------+
           |              |
           |   +----------+----------+
           |   | CONTINUE | WAIT     |
           +---+ PARTIAL  | FULL     |
               | CONFIRM  | TERMINATE|
               | ABORT    |          |
               +---------------------+
```

### Key components

| Component | File | Role |
|---|---|---|
| State Machine | `state_machine.py` | Drives the PLAN → EXECUTE → EVALUATE loop |
| Orchestrator | `cloud/orchestrator.py` | Calls Gemini to decompose intent into steps |
| Watchdog | `cloud/watchdog.py` | Calls Gemini to evaluate progress after each burst |
| Executor | `edge/executor.py` | Runs the 10-step micro-execution cycle per primitive |
| VLM Client | `edge/vlm_client.py` | Sends screenshots to Holo2/GroundNext for grounding |
| Burst Manager | `edge/burst_manager.py` | Manages the ledger queue and trace accumulation |
| Actions | `automation/actions.py` | PyAutoGUI wrapper with safety filter |
| Screen | `automation/screen.py` | Screenshot capture and pixel-delta computation |

---

## 9. Safety Model

Three layers of protection:

### Layer 1: Orchestrator tagging (cloud, at planning time)
Gemini classifies each primitive against a destructive-action taxonomy and sets `requires_confirmation: true` on dangerous steps.

### Layer 2: Watchdog re-evaluation (cloud, at checkpoint time)
The watchdog can issue a `CONFIRM` directive even if the planner missed a risk, and can `ABORT` on safety-critical conditions.

### Layer 3: Local blocklist (edge, before every action)
`ActionFilter` blocks regardless of what the VLM or cloud says:
- Rapid clicks (> 5/second)
- Forbidden hotkeys (`Ctrl+Alt+Del`, etc.)
- Password field interactions (heuristic)

### File rollback
Before any file-system destructive action, files are copied to `%LOCALAPPDATA%\parallax\snapshots\`. On ABORT or user rejection, snapshots are restored automatically.

### Iteration guards
- Max **50 bursts** per session
- Max **3 full recalculates** per session
- Max **2 consecutive partial recalculates** on the same step
- Exceeding any guard triggers an automatic ABORT

---

## 10. Crash Recovery

Parallax checkpoints its state to `%LOCALAPPDATA%\parallax\checkpoint.json` after every state transition. If the process crashes or is killed:

```bash
# Resume from where it left off
parallax --resume
```

The checkpoint contains:
- Current FSM state
- Remaining task primitives
- Full execution trace so far
- Display metadata
- Burst and recalculate counters

If you don't want to resume, just run normally — the old checkpoint is ignored and overwritten.

---

## 11. Troubleshooting

### "GOOGLE_CLOUD_PROJECT not set"
Set the environment variable:
```bash
set GOOGLE_CLOUD_PROJECT=my-project-id
```

### Gemini API returns permission errors
- Verify `gcloud auth application-default login` completed successfully
- Check that Vertex AI API is enabled: `gcloud services list --enabled | grep aiplatform`
- Ensure your account has the `roles/aiplatform.user` role

### vLLM OOM (out of memory)
```
torch.cuda.OutOfMemoryError: CUDA out of memory
```
Options (in order of preference):
1. Reduce `--max-model-len` to 2048: `.\scripts\start_vllm.ps1 -MaxModelLen 2048`
2. Switch to GroundNext-3B: `.\scripts\start_vllm.ps1 -Model "ServiceNow/GroundNext-3B"`
3. Use INT8 quantization: add `--quantization awq` to vLLM args
4. Reduce GPU memory utilization: `-GpuMemUtil 0.75`

### vLLM server not responding
```bash
# Check if it's running
curl http://localhost:8000/v1/models

# Check the port isn't blocked
netstat -an | findstr 8000
```

### Screenshots are wrong resolution
This usually means DPI awareness wasn't set. Verify that `src/parallax/__init__.py` is imported before PyAutoGUI. The `SetProcessDpiAwareness(2)` call must happen first.

### Click targets are offset
- Check `display.dpi_scale` in the logs — if it's wrong, coordinates will be off
- Run `python -c "from parallax.automation.display import get_display_metadata; print(get_display_metadata())"` to verify
- Ensure your Windows display scaling matches what the agent detects

### Low VLM confidence on everything
- The default threshold is 0.7 — try lowering to 0.5 in `config.toml`
- Run the calibration script with labeled screenshots to find the right threshold
- Check that screenshots aren't being over-compressed (`screenshot_max_dimension` in config)

### Agent stuck in a loop
The iteration guards will eventually ABORT, but if you want to stop it:
- **Ctrl+C** — saves checkpoint, can resume later
- **Move mouse to screen corner** — PyAutoGUI failsafe triggers immediate stop

### Tests fail with import errors
Make sure you installed in editable mode:
```bash
pip install -e ".[dev]"
```

---

## Quick Reference

```bash
# Install
pip install -e ".[dev]"

# Start VLM server (Terminal 1)
.\scripts\start_vllm.ps1

# Run agent (Terminal 2)
parallax "Open Calculator and compute 2+2"

# Run with mock VLM (no GPU)
parallax --vlm-backend mock "Open Notepad"

# Resume after crash
parallax --resume

# Run tests
pytest tests/unit/ -v

# Lint
ruff check src/
```
