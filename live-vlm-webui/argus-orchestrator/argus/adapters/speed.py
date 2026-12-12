"""Vehicle speed estimation adapter."""
from __future__ import annotations

import logging
from collections import defaultdict, deque
import cv2
import numpy as np

from ..agents.base import AgentError, BaseAgent
from ..schemas import Detection, FrameContext

log = logging.getLogger("argus.adapters.speed")

VEHICLE_CLASSES = {2, 3, 5, 7}  # car, motorcycle, bus, truck


class SpeedAgent(BaseAgent):
    """Adapter for vehicle tracking and speed estimation."""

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
        self._speed_limit = float(self.spec.options.get("speed_limit_kmh", 60.0))
        self._fps = float(self.spec.options.get("fps", 30.0))
        self._px_to_m = float(self.spec.options.get("pixels_per_meter", 15.0))
        self._track_history: dict[int, deque] = defaultdict(lambda: deque(maxlen=15))

    def _infer(self, frame: np.ndarray, ctx: FrameContext) -> list[Detection]:
        # Track vehicles across frames
        results = self._model.track(
            frame, persist=True, tracker="bytetrack.yaml", verbose=False, conf=self._conf
        )[0]
        if results.boxes is None or results.boxes.id is None:
            return []

        boxes = results.boxes.xyxy.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy()
        ids = results.boxes.id.cpu().numpy().astype(int)

        detections = []
        for box, cls_id, trk_id in zip(boxes, classes, ids):
            if int(cls_id) not in VEHICLE_CLASSES:
                continue

            cx = (box[0] + box[2]) / 2.0
            cy = box[3]  # bottom center
            self._track_history[trk_id].append((cx, cy))

            if len(self._track_history[trk_id]) >= 5:
                pts = list(self._track_history[trk_id])
                p_start = pts[0]
                p_end = pts[-1]
                frames_diff = len(pts) - 1

                # Distance in meters
                px_dist = ((p_end[0] - p_start[0]) ** 2 + (p_end[1] - p_start[1]) ** 2) ** 0.5
                meters = px_dist / self._px_to_m
                time_s = frames_diff / self._fps
                speed_kmh = (meters / time_s) * 3.6 if time_s > 0 else 0.0

                if speed_kmh > self._speed_limit:
                    detections.append(
                        Detection(
                            f"speeding:{speed_kmh:.0f}kmh",
                            0.90,
                            tuple(float(v) for v in box),
                            {"speed_kmh": round(speed_kmh, 1), "tracker_id": trk_id},
                        )
                    )

        return detections

    def reset(self) -> None:
        self._track_history.clear()

    def _unload(self) -> None:
        self._model = None
        self.reset()
