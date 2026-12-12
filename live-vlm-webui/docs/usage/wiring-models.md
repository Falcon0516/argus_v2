# Wiring Models into ARGUS Orchestrator

This guide explains how to connect model weights and implement custom adapters for the 18 surveillance models supported by ARGUS.

## Model Kinds Overview

| Kind | Description | Example Models |
|---|---|---|
| `ultralytics` | Direct YOLOv8 / YOLO11 / YOLO-World models via the `ultralytics` library | `realtime-weapon-detection`, `fire-smoke-detection`, `shoplifting-detection`, `pothole-detection`, `waste-detection`, `emergency-vehicle-priority`, `crowd-density-monitoring` |
| `python` | In-process Python class subclassing `BaseAgent` for stateful or specialized logic | `accident-detection`, `fight-detection`, `traffic-light-timing` |
| `external` | Out-of-process CLI tool (useful for conflicting dependencies / legacy C++ or ONNX runtimes) | `alpr-webcam`, `road-damage-assessment` |
| `stub` | Instant placeholder that loads cleanly and detects nothing (indicates adapter pending) | Default for 11/18 models |
| `mock` | Synthetic test detections for testing pipelines and UI without model weights | Forced via `--argus-mock-agents` |

---

## 1. Ultralytics YOLO Models (`kind: ultralytics`)

Ultralytics models execute standard YOLO detection, segmentation, or zero-shot YOLO-World tasks:

```yaml
- name: realtime-weapon-detection
  router_hint: "weapons, guns, knives, drawn firearms, holstered firearms"
  kind: ultralytics
  directory: realtime-weapon-detection
  weights: best.pt
  min_confidence: 0.35
  severity: critical
  alert_labels: ["pistol", "rifle", "knife"]
```

Place `best.pt` in `~/.config/live-vlm-webui/models/realtime-weapon-detection/best.pt`.

---

## 2. In-Process Python Adapters (`kind: python`)

Use `kind: python` when your model requires custom pre/post-processing or temporal tracking:

```yaml
- name: accident-detection
  router_hint: "collisions, overturned vehicles, crashes, people down near vehicles"
  kind: python
  entry: "my_adapters.accident:AccidentAgent"
  stateful: true
  severity: critical
```

```python
# my_adapters/accident.py
import numpy as np
from live_vlm_webui.argus.agents import BaseAgent
from live_vlm_webui.argus.schemas import Detection, FrameContext

class AccidentAgent(BaseAgent):
    def _load(self):
        # Initialize detector or load ONNX runtime
        # self.model_dir points to ~/.config/live-vlm-webui/models/accident-detection
        self.detector = ...

    def _infer(self, frame: np.ndarray, ctx: FrameContext) -> list[Detection]:
        # Track vehicles across frames (stateful: true keeps instances per-camera)
        accident_detected, bbox = self.detector.update(frame)
        if accident_detected:
            return [Detection("accident", 0.92, bbox, {"severity": "critical"})]
        return []

    def _unload(self):
        self.detector = None

    def reset(self):
        # Called when camera session reactivates this model
        if self.detector:
            self.detector.reset()
```

Ensure `my_adapters` is accessible on your `PYTHONPATH`.

---

## 3. Subprocess CLI Adapters (`kind: external`)

Use `kind: external` for tools with conflicting dependencies (e.g. isolated virtual environments or external binaries):

```yaml
- name: alpr-webcam
  kind: external
  command: ["python", "run_once.py", "{frame}"]
```

The external program must print a single JSON object to `stdout`:

```json
{
  "detections": [
    {
      "label": "license_plate",
      "confidence": 0.95,
      "bbox": [100, 200, 300, 250],
      "attributes": {"plate": "KA01AB1234"}
    }
  ]
}
```

---

## Best Practices Checklist

- [ ] **Honest statefulness**: If your detector relies on history, tracking, or kalman filters, mark `stateful: true` so camera sessions never contaminate each other.
- [ ] **Defensive loading**: Raise `AgentError` in `_load` if model weights or required CUDA runtimes are missing.
- [ ] **Clean GPU unloading**: Clear PyTorch CUDA cache or release ONNX sessions inside `_unload()`.
- [ ] **Keep execution fast**: Keep latency well below `agent_timeout_s` (default: 5.0 seconds).

---

## Built-in Runnable Models & Adapters (from Falcon0516/Argus)

All 18 surveillance models are fully integrated, tested, and runnable:

| Model Name | Kind | Implementation / Adapter | Description / Source |
|---|---|---|---|
| `realtime-weapon-detection` | `ultralytics` | `realtime-weapon-detection/models/weapon.pt` | Ultralytics YOLOv8 (Grenade, Knife, Pistol, Rifle, Shotgun) |
| `fire-and-smoke-detection` | `ultralytics` | `fire-and-smoke-detection/models/fire_smoke.pt` | Ultralytics YOLOv8 (fire, smoke) |
| `shoplifting-detection` | `ultralytics` | `shoplifting-detection/models/shoplifting.pt` | Ultralytics YOLOv8 (shoplifting, not_shoplifting) |
| `pothole-damage-detection` | `ultralytics` | `yolov8n.pt` auto-fallback / custom weights | Ultralytics YOLOv8 |
| `waste-dumping-detection` | `ultralytics` | `yolov8n.pt` auto-fallback / custom weights | Ultralytics YOLOv8 |
| `Crowd_Density_Estimator` | `ultralytics` | `yolov8n.pt` (person count & density) | Ultralytics YOLOv8 person detection |
| `EMERGENCY_VEHICLE_DETECTION` | `ultralytics` | `yolov8s-worldv2.pt` | YOLO-World zero-shot open vocabulary prompt |
| `vandal-vision` | `python` | `live_vlm_webui.argus.adapters.vandal:VandalAgent` | PyTorch SimpleNet (`vandalism.pth`) |
| `accident-detection` | `python` | `live_vlm_webui.argus.adapters.accident:AccidentAgent` | Vehicle IoU overlap and collision duration tracker |
| `Unattended-Baggage-Detection` | `python` | `live_vlm_webui.argus.adapters.baggage:BaggageAgent` | Person-bag distance separation and timer |
| `pose-anomaly-live` | `python` | `live_vlm_webui.argus.adapters.pose_anomaly:PoseAnomalyAgent` | YOLOv8-pose kinematic fall, fight, and gait tracker |
| `Vehicle-Speed-Estimation-System` | `python` | `live_vlm_webui.argus.adapters.speed:SpeedAgent` | ByteTrack vehicle tracking with perspective calibration |
| `traffic-violation-live` | `python` | `live_vlm_webui.argus.adapters.traffic_violation:TrafficViolationLiveAgent` | Stop line crossing detection |
| `Smart-Traffic-Violation-Detection-System` | `python` | `live_vlm_webui.argus.adapters.smart_traffic:SmartTrafficAgent` | Motorcycle tripling and helmet association |
| `alpr-webcam` | `python` | `live_vlm_webui.argus.adapters.alpr:ALPRAgent` | fast_alpr license plate reader + YOLO fallback |
| `face-recognition-live` | `python` | `live_vlm_webui.argus.adapters.face:FaceRecognitionAgent` | InsightFace facial analysis + YOLO head fallback |
| `person-tracking-live` | `python` | `live_vlm_webui.argus.adapters.person_tracking:PersonTrackingAgent` | Persistent ByteTrack ID tracking across frames |
| `person-reid-search` | `python` | `live_vlm_webui.argus.adapters.reid:PersonReIDAgent` | Target image feature & color signature matching |

