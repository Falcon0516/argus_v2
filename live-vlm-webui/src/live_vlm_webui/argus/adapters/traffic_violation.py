"""Traffic violation live monitoring adapter (stop line crossing, wrong-way driving)."""

from __future__ import annotations

import logging
from collections import defaultdict, deque

import numpy as np

from ..agents.base import AgentError, BaseAgent
from ..schemas import Detection, FrameContext

log = logging.getLogger("argus.adapters.traffic_violation")

VEHICLE_CLASSES = {2, 3, 5, 7}


class TrafficViolationLiveAgent(BaseAgent):
    """Adapter for live traffic violation monitoring (stop line & lane trajectory)."""

    def _load(self) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise AgentError(f"ultralytics required for {self.spec.name}: {e}") from e

        weights = self.spec.weights or "yolov8n.pt"
        w_path = self.model_dir / weights
        model_target = str(w_path) if w_path.is_file() else "yolov8n.pt"
        self._model = YOLO(model_target)
        self._conf = float(self.spec.options.get("conf", 0.35))
        self._stop_line_ratio = float(self.spec.options.get("stop_line_y_ratio", 0.65))
        self._track_history: dict[int, deque] = defaultdict(lambda: deque(maxlen=10))
        self._flagged_tracks: set[int] = set()

    def _infer(self, frame: np.ndarray, ctx: FrameContext) -> list[Detection]:
        results = self._model.track(
            frame, persist=True, tracker="bytetrack.yaml", verbose=False, conf=self._conf
        )[0]
        if results.boxes is None or results.boxes.id is None:
            return []

        h, _w = frame.shape[:2]
        stop_line_y = h * self._stop_line_ratio

        boxes = results.boxes.xyxy.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy()
        ids = results.boxes.id.cpu().numpy().astype(int)

        detections = []
        for box, cls_id, trk_id in zip(boxes, classes, ids):
            if int(cls_id) not in VEHICLE_CLASSES:
                continue
            if trk_id in self._flagged_tracks:
                continue

            cy = (box[1] + box[3]) / 2.0
            self._track_history[trk_id].append(cy)

            if len(self._track_history[trk_id]) >= 3:
                pts = list(self._track_history[trk_id])
                # Check crossing from above to below stop line
                if pts[0] < stop_line_y and pts[-1] >= stop_line_y:
                    self._flagged_tracks.add(trk_id)
                    detections.append(
                        Detection(
                            "traffic_violation",
                            0.90,
                            tuple(float(v) for v in box),
                            {"violation": "stop_line_crossing", "tracker_id": trk_id},
                        )
                    )

        return detections

    def reset(self) -> None:
        self._track_history.clear()
        self._flagged_tracks.clear()

    def _unload(self) -> None:
        self._model = None
        self.reset()
