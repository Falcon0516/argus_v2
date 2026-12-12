# Wiring a real model into the orchestrator

Pick the lightest option that works.

## 1. Plain YOLO whose raw boxes are the event -> `kind: ultralytics`
Weapon, fire/smoke, shoplifting, waste, pothole, emergency vehicle (YOLO-World prompts), crowd (grid post-process).
Set `weights`, `min_confidence`, and `alert_labels` (use it to ignore classes such as shoplifting's "Normal").

## 2. Custom logic in your existing project -> `kind: python`
```yaml
- name: accident-detection
  kind: python
  entry: "adapters.accident:AccidentAgent"
  stateful: true
```
```python
# adapters/accident.py
from argus.agents import BaseAgent
from argus.schemas import Detection

class AccidentAgent(BaseAgent):
    def _load(self):
        # import and construct the detector from your accident-detection/ project
        self.det = ...            # self.model_dir -> <models_root>/accident-detection
    def _infer(self, frame, ctx):
        crashed = self.det.update(frame)          # keep tracker state on self (stateful: true)
        return [Detection("accident", 0.9, bbox)] if crashed else []
    def _unload(self):
        self.det = None
    def reset(self):                              # called when the camera re-activates this model
        self.det.reset()
```
Put `adapters/` on `PYTHONPATH`. Per-camera calibration (stop lines, speed ROI) should come from
`spec.options` or a per-camera config, not hard-coded.

## 3. Conflicting dependencies -> `kind: external`
```yaml
- name: alpr-webcam
  kind: external
  command: ["python", "run_once.py", "{frame}"]   # runs inside models/alpr-webcam/
```
It must print `{"detections": [{"label": "plate", "confidence": 0.9, "bbox": [x1,y1,x2,y2], "attributes": {"text": "KA01AB1234"}}]}`.
Stateless per call and pays process start-up each frame, so use it for slow-cadence models; use `python` for stateful ones.

## Checklist for every new adapter
- `_load` raises `AgentError` with a clear message on missing weights/deps (the pool backs off and logs it).
- `_unload` frees GPU memory.
- Never block longer than `agent_timeout_s`.
- Decide `stateful` honestly: if it keeps any history, it must be `true`.
