"""Traffic accident detection adapter."""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from ..agents.base import AgentError, BaseAgent
from ..schemas import Detection, FrameContext

log = logging.getLogger("argus.adapters.accident")

VEHICLE_CLASSES = {2, 3, 5, 7}  # car, motorcycle, bus, truck in COCO


def _calculate_iou(box1, box2):
    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])

    inter_area = max(0, x2_inter - x1_inter) * max(0, y2_inter - y1_inter)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


class AccidentAgent(BaseAgent):
    """Adapter for real-time traffic accident and collision detection."""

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
        self._prolonged_frames = int(self.spec.options.get("prolonged_frames", 3))
        self._min_dist = float(self.spec.options.get("min_distance", 80.0))
        self._collision_count = 0
        self._last_boxes = []

    def _infer(self, frame: np.ndarray, ctx: FrameContext) -> list[Detection]:
        results = self._model(frame, verbose=False, conf=self._conf)
        if not results or results[0].boxes is None:
            self._collision_count = max(0, self._collision_count - 1)
            return []

        boxes = results[0].boxes.xyxy.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()

        valid_boxes = [box for i, box in enumerate(boxes) if int(classes[i]) in VEHICLE_CLASSES]

        collision_detected = False
        collision_box = None
        for i in range(len(valid_boxes)):
            for j in range(i + 1, len(valid_boxes)):
                box1 = valid_boxes[i]
                box2 = valid_boxes[j]
                iou = _calculate_iou(box1, box2)
                dist = ((box1[0] - box2[0]) ** 2 + (box1[1] - box2[1]) ** 2) ** 0.5
                if iou > 0.05 or dist < self._min_dist:
                    collision_detected = True
                    collision_box = (
                        min(box1[0], box2[0]),
                        min(box1[1], box2[1]),
                        max(box1[2], box2[2]),
                        max(box1[3], box2[3]),
                    )
                    break
            if collision_detected:
                break

        if collision_detected:
            self._collision_count += 1
        else:
            self._collision_count = max(0, self._collision_count - 1)

        if self._collision_count >= self._prolonged_frames and collision_box is not None:
            return [
                Detection(
                    "accident",
                    0.95,
                    tuple(float(v) for v in collision_box),
                    {"type": "traffic_accident"},
                )
            ]
        return []

    def reset(self) -> None:
        self._collision_count = 0
        self._last_boxes = []

    def _unload(self) -> None:
        self._model = None
        self.reset()
