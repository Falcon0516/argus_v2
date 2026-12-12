# ARGUS VLM-Routed Agent Orchestrator

ARGUS is an on-demand detection agent orchestrator for real-time video surveillance and live streaming. Instead of running all computer vision models concurrently (which quickly overwhelms GPU memory and compute), ARGUS uses the existing Vision-Language Model (VLM) stream to assess the scene and dynamically activate only the relevant specialized detection models (up to 3 per camera).

> [!NOTE]
> ARGUS is **OFF by default**. When disabled, `live-vlm-webui` operates in its standard VLM streaming mode without any detection agents or pool overhead.

---

## Architecture Overview

ARGUS uses an efficient **dual-loop push architecture**:

```
                       ┌──────────────────────────────────────────────┐
                       │           Live Video Input Track             │
                       │             (WebRTC or RTSP)                 │
                       └──────────────┬────────────────┬──────────────┘
                                      │                │
            Slow Loop (Every N frames)│                │Fast Loop (Every stride frames)
                                      ▼                ▼
                     ┌──────────────────┐    ┌─────────────────────────┐
                     │ VLM Scene Router │    │      Active Agents      │
                     │  (VLMService)    │    │ (Up to 3 spawned agents)│
                     └────────┬─────────┘    └────────────┬────────────┘
                              │                           │
          {"model_name": [...]}                           │ Detections
                              ▼                           ▼
                     ┌──────────────────┐    ┌─────────────────────────┐
                     │    AgentPool     │    │  EventSink / Alerts     │
                     │  (LRU, Max 3)    │    │ (JSONL log + WebSocket) │
                     └──────────────────┘    └────────────┬────────────┘
                                                          │
                                                          ▼
                                             ┌─────────────────────────┐
                                             │      Browser WebUI      │
                                             │ (Overlay + Status Panel)│
                                             └─────────────────────────┘
```

1. **Slow Loop (VLM Router - Push Mode)**:
   - Evaluates the scene every *N* frames (configured via the WebUI's "Frame Interval").
   - When ARGUS is enabled, the session's prompt is automatically locked to the **ARGUS Scene Router prompt** and `max_tokens` is ensured to be >= 512.
   - The VLM output is parsed defensively by `parse_decision(...)` into a structured `RouterDecision`.
   - The decision is pushed directly into the session's `CameraSession` in the orchestrator.
   - Hysteresis logic prevents flickering (a model must be omitted twice consecutively before eviction).

2. **Fast Loop (On-Demand Detection Agents)**:
   - Taps raw frames directly from `VideoProcessorTrack.recv()` at a configurable stride (`--argus-stride`, default: 2 frames).
   - Only processes when active models are assigned to the camera session.
   - Employs a non-blocking `drop-if-busy` pattern using worker threads (`loop.run_in_executor`) to prevent frame drops or WebRTC stutter.
   - Detections and thresholded events are emitted to the browser via WebSockets (`argus_report` and `argus_event`).

---

## Enabling ARGUS

### Command-Line Arguments

Start the server with the `--argus` flag:

```bash
python -m live_vlm_webui.server \
  --model meta/llama-3.2-11b-vision-instruct \
  --api-base http://localhost:8000/v1 \
  --argus
```

### Environment Variables

Alternatively, enable ARGUS using environment variables:

```bash
export LIVE_VLM_ARGUS=1
export LIVE_VLM_ARGUS_MOCK_AGENTS=1  # for local testing without downloading model weights
python -m live_vlm_webui.server --model meta/llama-3.2-11b-vision-instruct
```

### All ARGUS Options

| CLI Argument | Environment Variable | Default | Description |
|---|---|---|---|
| `--argus` | `LIVE_VLM_ARGUS` | `false` | Enable ARGUS orchestrator backend |
| `--argus-mock-agents` | `LIVE_VLM_ARGUS_MOCK_AGENTS` | `false` | Force all agents to run mock synthetic detections (great for testing) |
| `--argus-models-root` | `LIVE_VLM_ARGUS_MODELS_ROOT` | `~/.config/live-vlm-webui/models` | Directory where downloaded weights live |
| `--argus-pool-size` | `LIVE_VLM_ARGUS_POOL_SIZE` | `3` | Maximum models kept loaded concurrently in GPU/CPU memory |
| `--argus-stride` | `LIVE_VLM_ARGUS_STRIDE` | `2` | Agent execution cadence (runs every *stride* raw frames) |

---

## WebUI Controls & Indicators

When ARGUS is enabled on the server:

1. **ARGUS Toggle**:
   - Located in the **ARGUS Orchestrator** panel on the right sidebar.
   - Toggling the switch enables ARGUS for your session.
   - When enabled, the **Prompt Editor** is locked with an informative notice indicating that ARGUS is controlling the prompt.
   - Toggling off restores your previous prompt and releases any spawned agents.

2. **Scene Router Status**:
   - Displays the latest description of the scene from the VLM.
   - Displays routed models in priority order as badge chips.

3. **Pool Status**:
   - Shows currently active and loaded models in the `AgentPool`.
   - Displays memory utilization count (e.g. `1/3 models loaded`).

4. **Detection Overlay**:
   - Live bounding boxes, model names, confidence scores, and detection labels are rendered directly on the video canvas overlay.

5. **Alert Feed**:
   - Events matching confidence thresholds and alert labels are logged to the recent events feed in real-time.
   - All events are persisted to `~/.config/live-vlm-webui/logs/events.jsonl`.

---

## Configuration Files

On first run with `--argus`, ARGUS creates configuration templates in `~/.config/live-vlm-webui/`:

- `models.yaml`: Registry defining all 18 surveillance models, router hints, confidence thresholds, and kinds.
- `settings.yaml`: Global orchestrator settings (pool limits, timeouts, hysteresis, and log paths).
- `logs/events.jsonl`: Audit log of all triggered detection alerts.

---

## Installing Optional Dependencies

To run YOLO-based agents (`ultralytics` kind), install the optional `argus` package extra:

```bash
pip install -e ".[argus]"
# or
pip install ultralytics>=8.3
```

For more details on connecting real weights and writing custom adapters, see [Wiring Models](wiring-models.md).
