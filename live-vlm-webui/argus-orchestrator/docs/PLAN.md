# Strategy: why a plain orchestrator, and where it goes next

## Decision
Drop OpenCLAW for the detection path. What ARGUS needs here is a *dispatcher*, not a reasoning agent:
the VLM already does the reasoning (what is in the scene), the orchestrator only has to turn that into
"load these models, run them, report". That is ~800 lines of Python, easy to debug and to run on a laptop.

## Design rules
1. **The registry is the contract.** `models.yaml` generates the VLM prompt, validates VLM output and builds
   agents. Adding model #19 = one YAML entry.
2. **The VLM is untrusted.** Its text is parsed defensively and filtered through the registry.
3. **Slow brain, fast hands.** The VLM (seconds) never blocks the detectors (milliseconds).
4. **Bounded resources.** Hard cap on loaded models; eviction never touches a pinned agent; a full pool
   degrades (skips a model, logs it) instead of crashing.
5. **Isolation by default for awkward models.** Anything with conflicting dependencies runs as
   `kind: external` (own process) rather than polluting one Python environment.
6. **Failures are data.** Every failure (VLM down, bad JSON, missing weights, agent timeout) becomes a log
   line / result error; the stream keeps running.

## Roadmap
| Phase | Goal | Exit criterion |
|---|---|---|
| 0 (done) | Router + pool + loop + events, mock-testable | 47 tests green, offline demo works |
| 1 | Real weights for the 7 YOLO-based models; measure VLM latency, model load time, VRAM on target hardware | Real image -> correct decision -> real detections; tune `max_loaded_models`, intervals |
| 2 | Adapters for stateful models in this order: accident, pose-anomaly, unattended baggage, traffic violation | Each emits correct events on a recorded clip; per-camera calibration (stop line, speed ROI) in settings |
| 3 | Integration into main ARGUS: `EventSink` callbacks -> NATS / Telegram, evidence clip + SHA-256 on critical events, worker heartbeats | Event on one node reaches the officer chat end-to-end |
| 4 | Target-driven models (face, person-reid, person-tracking, ALPR watchlist) as **jobs** with a query input | Officer message -> job -> sightings timeline |

## Known risks / open questions
* **Routing blind spot.** If the VLM does not see a weapon, the weapon model is never loaded, so nothing is
  detected. Mitigation to build in phase 1-2: a tiny always-on "guard" rotation (e.g. weapon + fire loaded
  round-robin on a slow cadence) independent of the router.
* **VLM latency** sets how quickly a new scene type is covered. Measure it first; tune `router_interval_s`.
* **Model load time** on eviction/respawn can be seconds. Keep `max_loaded_models` as high as VRAM allows;
  hysteresis already reduces churn.
* **Target-driven models don't fit per-frame routing.** `person-reid-search` and `face-recognition-live`
  need a query photo/embedding; the VLM can say "faces visible" but not who to look for. Handle as jobs (phase 4).
* **Stateful models and `agent_stride`.** Striding changes the time base of tracker/pose buffers; set
  stride to 1 (or feed fps into the adapter) for models that rely on frame-to-frame timing.
* **Frame stalls.** Frames are processed in the stream thread; if inference is slower than the source fps
  frames queue in OpenCV's buffer for files, and for live RTSP you should add a latest-frame-only reader.
