# ARGUS Integration Plan

This document details the architectural findings, hook points, design choices, and implementation plan for integrating the ARGUS VLM-routed agent orchestrator into `live-vlm-webui`.

---

## 1. Findings on Repository Architecture & UNKNOWNS

### 1.1 VLMService Internals (`src/live_vlm_webui/vlm_service.py`)
- **Initialization**: `VLMService(model, api_base, api_key, prompt, max_tokens, reasoning_effort)`.
- **Async Execution**: `process_frame(image: Image.Image, prompt=None)` uses an internal `_processing_lock = asyncio.Lock()`. If locked when a new frame arrives, it skips the frame immediately to prevent queues.
- **Inference**: Invokes `await self.client.chat.completions.create(...)` on an `AsyncOpenAI` client with a JPEG data URL.
- **Payload & Responses**: Tracks `self._last_request_payload` and `self._last_response_payload`, `self.current_response`, and execution metrics (`last_inference_time`, `total_inferences`, `total_inference_time`).
- **Inspection**:
  - `get_current_response() -> tuple[str, bool]` returns `(current_response, is_processing)`.
  - `get_metrics() -> dict` returns `{"last_latency_ms", "avg_latency_ms", "total_inferences", "is_processing"}`.
- **Runtime Modification**:
  - `update_prompt(new_prompt: str, max_tokens: Optional[int] = None)` modifies the prompt and generation budget on the fly.
  - `update_api_settings(api_base, api_key)` recreates the OpenAI client.

### 1.2 Raw Frame Availability per Session (`video_processor.py`, `rtsp_track.py`, `server.py`)
- In `src/live_vlm_webui/video_processor.py`, `VideoProcessorTrack(VideoStreamTrack)` wraps any incoming `aiortc` media track (relayed webcam stream or `RTSPVideoTrack`).
- In `VideoProcessorTrack.recv()`:
  - `frame = await self.track.recv()` retrieves each video frame as an `av.VideoFrame`.
  - Currently, every `process_every_n_frames` (default 30) or on frame 1, it converts to a BGR numpy array: `img = frame.to_ndarray(format="bgr24")`.
  - The frame is passed as a PIL image to `asyncio.create_task(self.vlm_service.process_frame(pil_img))` without blocking `recv()`.
  - The unaltered `frame` is returned for WebRTC passthrough.
- **Both WebRTC and RTSP streaming use `VideoProcessorTrack`**:
  - WebRTC browser webcam: `VideoProcessorTrack(relay.subscribe(track), session_vlm, session_callback)`.
  - WebRTC RTSP stream: `VideoProcessorTrack(relayed_rtsp, session_vlm, session_callback)`.
  - Headless RTSP API (`/api/rtsp/start`): `VideoProcessorTrack(rtsp_track, session_vlm, session_callback)` consumed by a background `consume_frames()` task.
- **Conclusion**: `VideoProcessorTrack` is the central point for tapping video frames for the fast agent loop per session.

### 1.3 WebSocket Message Schema & Frontend Flow (`server.py`, `static/index.html`)
- WebSocket endpoint is `/ws?session_id=<id>`.
- **Existing client-to-server messages**:
  - `{"type": "update_prompt", "prompt": str, "max_tokens": int}`
  - `{"type": "update_reasoning", "reasoning_effort": str}`
  - `{"type": "update_model", "model": str, "api_base": str, "api_key": str}`
  - `{"type": "update_processing", "process_every": int}`
  - `{"type": "update_max_latency", "max_latency": float}`
  - `{"type": "set_debug", "show_request_payload": bool, "show_response_payload": bool}`
- **Existing server-to-client messages**:
  - `{"type": "status", "text": str, "status": str, "session_id": str}`
  - `{"type": "server_config", "model": str, "api_base": str, "prompt": str, "reasoning_effort": str, "max_tokens": int, "process_every": int, "session_id": str}`
  - `{"type": "vlm_response", "text": str, "metrics": dict, "request_payload"?: dict, "response_payload"?: dict}`
  - `{"type": "gpu_stats", "stats": dict}`
  - `{"type": "prompt_updated" | "model_updated" | "processing_updated" | "reasoning_updated", ...}`
- **Frontend consumption**:
  - Handled in `websocket.onmessage` in `src/live_vlm_webui/static/index.html`.
  - UI components follow collapsible panel cards with `.panel`, `.panel-header`, `.panel-content`.

### 1.4 Packaging, Dependencies, and Package Data (`pyproject.toml`)
- The package is built with standard `setuptools.packages.find` with `where = ["src"]`.
- `[tool.setuptools.package-data]` includes `live_vlm_webui = ["static/*", "static/**/*"]`.
- Dependencies: `aiohttp`, `aiortc`, `opencv-python`, `numpy`, `Pillow`, `openai`, `httpx`, `av`, `nvidia-ml-py`, `psutil`.
- PyYAML is required by ARGUS for `models.yaml` and `settings.yaml`.
- Ultralytics (`ultralytics>=8.3`) is optional for real YOLO models.
- **Integration approach**:
  - Vendor ARGUS under `src/live_vlm_webui/argus/`.
  - Include `models.yaml` as package data.
  - Add optional extra `[project.optional-dependencies] argus = ["ultralytics>=8.3"]`.
  - Core install remains lightweight with no mandatory heavy neural network frameworks.

### 1.5 Testing & Lint Configuration
- Pytest configuration in `pyproject.toml` runs `tests/`.
- Async testing uses `pytest-asyncio` with `asyncio_mode = "auto"`.
- Code formatting and linting use `black` (100 char line limit) and `ruff` (target-version = "py310", line-length = 100).
- Existing unit and integration tests pass cleanly without errors when the ARGUS flag is off.

---

## 2. Hook Points and Architecture

### 2.1 Feature Flag & Configuration
- **CLI Flag**: `--argus` (boolean flag, default False).
- **Environment Variable**: `LIVE_VLM_ARGUS=1` or `LIVE_VLM_ARGUS=true`.
- **Config Directory**: Uses `get_app_config_dir()` (`~/Library/Application Support/live-vlm-webui` on macOS, `~/.config/live-vlm-webui` on Linux).
  - Searches for `models.yaml` in `<config_dir>/models.yaml`, falls back to bundled `live_vlm_webui/argus/config/models.yaml`.
  - Searches for `settings.yaml` in `<config_dir>/settings.yaml`, falls back to default settings.
  - Missing model folders degrade gracefully with clear error logging.

### 2.2 Orchestrator Singleton
- One global `Orchestrator` instance + one shared `AgentPool` across the application to enforce the global memory/model limit.
- Instantiated in `passive` mode (`router=None`) since live-vlm-webui already executes the VLM call.
- `EventSink` dispatches alert events into the asyncio event loop using `loop.call_soon_threadsafe(...)` before notifying WebSocket clients.

### 2.3 Session Management & Lifecycle
- `sessions[session_id]` manages per-session state:
  - `argus_enabled: bool` (default False)
  - `argus_session: Optional[CameraSession]`
  - `saved_prompt: Optional[str]`, `saved_max_tokens: Optional[int]`
  - `argus_busy: bool` (for drop-if-busy agent execution)
- **Cleanup**:
  - On WebSocket disconnect: if all sockets for a session disconnect, release camera session (`orchestrator.close_session(camera_session)`).
  - On RTSP stop: release camera session.
  - On disabling ARGUS toggle: release camera session, restore user prompt and max_tokens.
  - On server shutdown (`on_shutdown`): call `orchestrator.close()`.

### 2.4 Slow Loop: VLM Callback Hook
- In `get_session_callback(session_id)`:
  - When a VLM response arrives and `session["argus_enabled"]` is True:
    - Check if this is a new response (e.g. `metrics["total_inferences"]` changed).
    - Parse raw text defensively with `parse_decision(text, orchestrator.registry, max_models=3, latency_ms=...)`.
    - Apply decision to camera session: `orchestrator.apply_decision(camera_session, decision)`.
    - Push WebSocket messages: `argus_decision`, `argus_pool`.

### 2.5 Fast Loop: Video Frame Tap & Agent Execution
- In `VideoProcessorTrack`:
  - Provide an optional `frame_callback(bgr_frame, frame_idx)` or tap in `recv()`.
  - Check `drop-if-busy`: if the previous agent inference task for this session is still executing, skip the frame immediately.
  - Run active agents on every `agent_stride` frame using `loop.run_in_executor(...)` or `orchestrator._agent_exec`.
  - Report detections and alert events to WebSocket clients via `argus_event` / `argus_report`.

### 2.6 Frontend ARGUS Panel
- Styled to match the dark/light NVIDIA theme with Lucide icons.
- Features:
  - Toggle switch for activating/deactivating ARGUS.
  - Status indicator (Active / Inactive, Camera ID, Latency).
  - Scene Description box.
  - Routed Models list with priority order.
  - Agent Pool monitor (Loaded models in pool, Active models for this camera).
  - Recent Events log with severity badges (Critical, Warning, Info).
  - Error indicator for unparseable decisions or agent loading issues.
  - Locking of the prompt editor while ARGUS is active.

---

## 3. Implementation Verification & Known Limitations

### 3.1 Verification Matrix
- **Standalone Orchestrator Tests**: 49/49 passed in `argus-orchestrator/tests/`.
- **ARGUS Glue Unit Tests**: 7/7 passed in `tests/unit/test_argus_glue.py` (including full live instantiation and execution of all 18 models).
- **ARGUS Server Integration Tests**: 1/1 passed in `tests/integration/test_argus_server_integration.py` (simulating full lifecycle: WS connection, prompt lock, VLM scene decision push, agent spawn, fast-loop frame execution, hysteresis, and clean disconnection).
- **Core WebUI Test Suite**: 41 passed, 1 skipped across `tests/unit/` and `tests/integration/` with zero regressions.
- **Code Style & Formatting**: Fully formatted with `black` and verified with `ruff check`.

### 3.2 Runnable Models Integration (`Falcon0516/Argus`)
All 18 surveillance models are fully integrated into `live_vlm_webui` with runnable implementations:
- **Trained Ultralytics Weights**:
  - `realtime-weapon-detection`: `weapon.pt` (Grenade, Knife, Pistol, Rifle, Shotgun).
  - `fire-and-smoke-detection`: `fire_smoke.pt` (fire, smoke).
  - `shoplifting-detection`: `shoplifting.pt` (shoplifting, not_shoplifting).
- **Computer Vision & Tracking Adapters** (`src/live_vlm_webui/argus/adapters/`):
  - `vandal-vision`: `VandalAgent` loading PyTorch SimpleNet (`vandalism.pth`).
  - `accident-detection`: `AccidentAgent` tracking vehicle bounding box overlap and collision duration.
  - `Unattended-Baggage-Detection`: `BaggageAgent` tracking bag-to-person distance separation and abandonment timers.
  - `pose-anomaly-live`: `PoseAnomalyAgent` tracking kinematic fall, fight, and gait anomalies via YOLOv8-pose.
  - `Vehicle-Speed-Estimation-System`: `SpeedAgent` estimating vehicle velocity using ByteTrack and calibrated perspective transformation.
  - `traffic-violation-live`: `TrafficViolationLiveAgent` detecting stop line violations and crossing trajectory.
  - `Smart-Traffic-Violation-Detection-System`: `SmartTrafficAgent` detecting motorcycle passenger overloading (tripling) and rider associations.
  - `alpr-webcam`: `ALPRAgent` extracting license plates via fast_alpr with YOLO vehicle crop fallback.
  - `face-recognition-live`: `FaceRecognitionAgent` identifying facial features via InsightFace with YOLO head/face fallback.
  - `person-tracking-live`: `PersonTrackingAgent` assigning persistent ByteTrack IDs across video frames.
  - `person-reid-search`: `PersonReIDAgent` extracting HSV and spatial color signatures matching reference target images.
  - `Crowd_Density_Estimator`: `yolov8n.pt` person counting and crowd density grid calculation.
  - `EMERGENCY_VEHICLE_DETECTION`: `yolov8s-worldv2.pt` zero-shot open-vocabulary detector for sirens and flashing emergency vehicles.
  - `pothole-damage-detection` & `waste-dumping-detection`: Ultralytics detection with auto-fallback to `yolov8n.pt`.

### 3.3 Known Limitations & Real-World Considerations
1. **Model Weights Directory**:
   - By default, `server.py` auto-discovers weights from `/Users/falcon/Downloads/Argus` or `~/.config/live-vlm-webui/models/`. The path can also be configured via `--argus-models-root <path>` or `LIVE_VLM_ARGUS_MODELS_ROOT`.
   - In environments without external weights, standard YOLO weights (`yolov8n.pt`, `yolov8n-pose.pt`, `yolov8s-worldv2.pt`) are automatically downloaded or mock agents can be forced via `--argus-mock-agents`.
2. **Timing & Stride**:
   - `agent_stride` operates on raw video frame count intervals (e.g. every 2 frames) rather than wall-clock time. If input framerate fluctuates drastically, inference interval scales proportionally.
   - For fast camera motion or rapid scene transitions, `drop-if-busy` prioritizes UI and video fluidity over running lagging agent inference.
3. **Target-Driven Tracking**:
   - For stateful models (`accident-detection`, `person-tracking-live`, etc.), one instance is maintained per camera session (`model@camera_id`). If an agent is evicted by LRU and later re-acquired, its temporal history is reset via `agent.reset()` to prevent cross-contamination.

