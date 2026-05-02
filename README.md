# Parallax

**An edge-cloud hierarchical UI agent for autonomous desktop automation on consumer hardware.**

Parallax splits desktop automation across two intelligence tiers: a cloud reasoning model (Gemini 3.1 Pro) that handles strategic planning and verification, and a local vision-language model (Holo2-4B or GroundNext-3B) that performs real-time screen grounding. The result is a self-correcting agent that can interpret natural-language intents (*"Open Notepad and type Hello World"*) and execute them through actual OS-level mouse and keyboard control — running on a single 12 GB consumer GPU.

---

## Why this design

A monolithic cloud agent driving a desktop has two failure modes: latency (every action takes a round-trip) and brittleness (the cloud cannot react to mid-task UI drift fast enough). A purely local agent lacks the reasoning depth to recover from unexpected dialogs, application crashes, or ambiguous UI.

Parallax separates the two concerns:

- **Cloud (slow, smart):** decomposes the user's intent into a plan, then re-evaluates progress at each checkpoint. Sees screenshots and execution traces, decides whether to continue, retry, wait, confirm, or abort.
- **Edge (fast, grounded):** receives a textual primitive (*"click the Save button"*) and a fresh screenshot, returns pixel coordinates plus a confidence score. Executes the action through PyAutoGUI.

Bursts of `N=3` primitives amortize the cloud round-trip cost (Gemini 3.1 Pro has ~52s TTFT) without giving up checkpointing. Three independent safety layers — orchestrator tagging, watchdog re-evaluation, local blocklist — gate every destructive action.

---

## Architecture

```
                    +-----------+
                    |   User    |
                    |  Intent   |
                    +-----+-----+
                          |
                          v
               +----------+----------+
               |   Phase 1: PLAN     |   Cloud: Gemini 3.1 Pro
               |   Intent + T_0      |   -> TaskLedger (primitives)
               +----------+----------+
                          |
                          v
               +----------+----------+
           +-->|  Phase 2: EXECUTE   |   Edge: Holo2-4B + PyAutoGUI
           |   |  Burst of N=3       |   10-step micro-cycle per primitive,
           |   |  primitives with    |   confidence-gated, safety-filtered
           |   |  VLM grounding      |
           |   +----------+----------+
           |              |
           |              v
           |   +----------+----------+
           |   |  Phase 3: EVALUATE  |   Cloud: Gemini 3.1 Pro
           |   |  Trace + T_N        |   -> RoutingDirective
           |   +----------+----------+
           |              |
           |   CONTINUE | WAIT | CONFIRM
           +---+ PARTIAL_RECALCULATE
               | FULL_RECALCULATE
               | TERMINATE | ABORT
               +---------------------+
```

### Component map

| Component          | Module                        | Responsibility                                              |
| ------------------ | ----------------------------- | ----------------------------------------------------------- |
| State Machine      | `parallax/state_machine.py`   | Drives PLAN -> EXECUTE -> EVALUATE; checkpoints every transition |
| Orchestrator       | `parallax/cloud/orchestrator.py` | Decomposes intent into a `TaskLedger` of primitives      |
| Watchdog           | `parallax/cloud/watchdog.py`  | Evaluates progress after each burst, emits routing directive |
| Gemini Client      | `parallax/cloud/gemini_client.py` | `google-genai` Vertex AI wrapper                       |
| Executor           | `parallax/edge/executor.py`   | 10-step micro-execution cycle per primitive                 |
| VLM Client         | `parallax/edge/vlm_client.py` | Holo2 / GroundNext / Mock implementations                   |
| VLM Parsers        | `parallax/edge/vlm_parsers.py` | Tag / JSON / bare-coord output parsing                     |
| Burst Manager      | `parallax/edge/burst_manager.py` | Ledger queue + execution-trace accumulation              |
| Actions            | `parallax/automation/actions.py` | PyAutoGUI wrapper with safety filter                     |
| Screen             | `parallax/automation/screen.py` | Screenshot capture + pixel-delta computation              |
| Display            | `parallax/automation/display.py` | DPI-aware resolution detection (Win32 ctypes)            |
| Wait               | `parallax/automation/wait.py` | UI stability polling                                        |
| Action Filter      | `parallax/safety/blocklist.py` | Local blocklist (rate limits, forbidden hotkeys)           |
| Confirmation       | `parallax/safety/confirmation.py` | CLI approval prompts                                     |
| Rollback           | `parallax/safety/rollback.py` | File snapshot/restore                                       |
| Taxonomy           | `parallax/safety/taxonomy.py` | Destructive-action classification                           |
| Schemas            | `parallax/schemas.py`         | All Pydantic data contracts                                 |
| Config             | `parallax/config.py`          | TOML + env-var configuration loader                         |

---

## Models

### Cloud orchestrator

**Gemini 3.1 Pro** (`gemini-3.1-pro-preview`) via Vertex AI. 1M-token context, multimodal (text + screenshots). Used for both Phase 1 planning and Phase 3 watchdog evaluation. Pricing: $2.00 / 1M input tokens, $12.00 / 1M output tokens.

### Edge VLM (pick one)

| Model            | Params | BF16 size | KV-cache budget on 12 GB | Strength                          |
| ---------------- | ------ | --------- | ------------------------ | --------------------------------- |
| Holo2-4B         | 4B     | ~8 GB     | ~4 GB                    | Built for agent loops (Surfer 2); thinking paradigm |
| GroundNext-3B    | 3B     | ~6 GB     | ~6 GB                    | Best fine-grained grounding per parameter; smaller fits more KV cache |
| Mock             | —      | 0         | —                        | Returns center-of-screen at 0.95 confidence; used for tests + offline dev |

Both real models are served via vLLM behind an OpenAI-compatible HTTP endpoint, so swapping them is a config change.

---

## Requirements

| Component                  | Requirement                                            |
| -------------------------- | ------------------------------------------------------ |
| GPU                        | NVIDIA GPU with >= 12 GB VRAM (tested on RTX 4070 SUPER) |
| CUDA                       | 12.1+ with cuDNN                                       |
| OS                         | Windows 11 (DPI-aware automation uses Win32 APIs)      |
| Python                     | 3.11+                                                  |
| Google Cloud               | Project with Vertex AI API enabled, billing on        |
| vLLM                       | For local VLM serving                                  |

---

## Quick start

```bash
# 1. Install
git clone https://github.com/SirNosh/Parallax.git parallax
cd parallax
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"

# 2. Configure Google Cloud (one-time)
gcloud auth application-default login
gcloud services enable aiplatform.googleapis.com
set GOOGLE_CLOUD_PROJECT=your-project-id

# 3. Start the local VLM (Terminal 1, keep open)
.\scripts\start_vllm.ps1

# 4. Run the agent (Terminal 2)
parallax "Open Notepad and type Hello World"
```

For mock-mode offline testing (no GPU, no Vertex AI required for the VLM portion):

```bash
parallax --vlm-backend mock "Open Notepad and type Hello World"
```

> Mock mode still calls Gemini for planning. For fully offline runs, exercise the unit-test suite instead.

For the full step-by-step setup — including Google Cloud authentication, vLLM tuning, calibration, and troubleshooting — see [`WALKTHROUGH.md`](WALKTHROUGH.md).

---

## Configuration

Configuration lives in `config.toml` at the project root. All settings have sensible defaults — only `GOOGLE_CLOUD_PROJECT` (env var) is strictly required.

```toml
[general]
burst_size            = 3        # primitives per burst before cloud checkpoint
max_bursts            = 50       # hard cap on bursts per session
max_full_recalculates = 3
max_partial_per_step  = 2
log_level             = "INFO"

[cloud]
project_id        = ""           # via GOOGLE_CLOUD_PROJECT env var
location          = "us-central1"
model_id          = "gemini-3.1-pro-preview"
temperature       = 0.2
max_output_tokens = 8192
timeout_seconds   = 120

[edge]
vlm_backend              = "holo2"   # "holo2" | "groundnext" | "mock"
vlm_endpoint             = "http://localhost:8000/v1"
confidence_threshold     = 0.7
screenshot_max_dimension = 1280

[automation]
wait_ready_interval_ms = 200
wait_ready_timeout_ms  = 10000
post_action_wait_ms    = 300
pixel_delta_threshold  = 0.01

[safety]
enable_blocklist      = true
enable_confirmation   = true
enable_rollback       = true
max_clicks_per_second = 5
forbidden_hotkeys     = [["ctrl","alt","delete"], ["ctrl","alt","del"]]

[watchdog]
wait_poll_interval_s = 5
wait_max_timeout_s   = 120
```

CLI flags override config:

| Flag                                      | Effect                                            |
| ----------------------------------------- | ------------------------------------------------- |
| `intent` (positional)                     | Task to perform; prompts interactively if omitted |
| `--config PATH`                           | Use an alternative TOML file                      |
| `--resume`                                | Resume from last crash checkpoint                 |
| `--vlm-backend {holo2,groundnext,mock}`   | Override the VLM backend at runtime               |

---

## Safety model

Three independent layers gate every destructive action.

1. **Orchestrator tagging (cloud, plan time).** The Gemini orchestrator classifies each primitive against a destructive-action taxonomy and sets `requires_confirmation: true` on dangerous steps before they are ever executed.
2. **Watchdog re-evaluation (cloud, checkpoint time).** Even if the planner missed a risk, the watchdog can issue a `CONFIRM` directive based on the post-burst screenshot, or `ABORT` outright on safety-critical conditions.
3. **Local blocklist (edge, pre-action).** `ActionFilter` enforces hard rules regardless of what cloud or VLM said: rate-limited clicks, forbidden hotkey combos (`Ctrl+Alt+Del`, etc.), heuristic-based password-field detection.

**File rollback.** Before any file-system destructive action, files are snapshotted to `%LOCALAPPDATA%\parallax\snapshots\`. On `ABORT` or user rejection, snapshots are restored automatically.

**Iteration guards.** A session is hard-capped at 50 bursts, 3 full recalculates, and 2 consecutive partial recalculates per step. Any breach triggers `ABORT`.

**Emergency stops.**
- Move the mouse to any screen corner -> PyAutoGUI failsafe triggers immediate halt.
- `Ctrl+C` -> writes a checkpoint and exits cleanly; resume with `parallax --resume`.

---

## Crash recovery

State is checkpointed to `%LOCALAPPDATA%\parallax\checkpoint.json` after every FSM transition. The checkpoint contains the current state, remaining primitives, full execution trace, display metadata, and iteration counters.

```bash
parallax --resume
```

If you don't want to resume, just run normally — the old checkpoint is overwritten. On successful completion the checkpoint is deleted.

---

## Testing

```bash
# 73 unit tests, no GPU or API keys needed
pytest tests/unit/ -v

# Integration tests (some require live vLLM / Vertex AI)
pytest tests/integration/ -v

# Lint + type check
ruff check src/
mypy src/parallax/
```

Tests cover schemas, config loading, blocklist behavior, burst management, VLM output parsing, screen utilities, wait polling, state-machine transitions, and an end-to-end executor flow against a `MockVLMClient`.

### Confidence calibration

`scripts/calibrate_confidence.py` sweeps the VLM confidence threshold against a labeled dataset to find the operating point that maximizes accuracy without producing too many low-confidence escalations.

```bash
python scripts/calibrate_confidence.py --dataset path/to/labels.json --backend holo2
```

Dataset format:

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

## Project layout

```
parallax/
  config.toml                       # default configuration
  pyproject.toml                    # build + deps + tool config
  .env.example                      # env-var template
  scripts/
    start_vllm.ps1                  # vLLM launcher for Holo2 / GroundNext
    calibrate_confidence.py         # VLM threshold sweep
  src/parallax/
    __init__.py                     # DPI-aware initialization (Win32)
    main.py                         # CLI entry point (`parallax` console script)
    schemas.py                      # all Pydantic contracts
    config.py                       # TOML + env-var loader
    state_machine.py                # PLAN -> EXECUTE -> EVALUATE FSM
    automation/   { actions, display, screen, wait }
    cloud/        { gemini_client, orchestrator, prompts, watchdog }
    edge/         { vlm_client, vlm_parsers, burst_manager, executor }
    safety/       { taxonomy, blocklist, confirmation, rollback }
    utils/        { imaging, logging }
  tests/
    unit/         { 9 files, 73 tests }
    integration/  { vlm, gemini, end-to-end executor }
    fixtures/     { sample ledger / trace / watchdog response, screenshots }
  WALKTHROUGH.md                    # full setup + ops guide
  edge-cloud-ui-agent-blueprint.md  # design rationale + benchmark sources
```

---

## Documentation

- [`WALKTHROUGH.md`](WALKTHROUGH.md) — install, GCP setup, vLLM tuning, running, testing, troubleshooting
- [`edge-cloud-ui-agent-blueprint.md`](edge-cloud-ui-agent-blueprint.md) — design rationale, model benchmarks, phase-by-phase architecture

---

## License

TBD.
