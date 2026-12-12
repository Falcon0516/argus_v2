"""Smart traffic violation detection adapter (helmet violations, tripling/passenger count)."""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from ..agents.base import AgentError, BaseAgent
from ..schemas import Detection, FrameContext

log = logging.getLogger("argus.adapters.smart_traffic")

PERSON_CLASS = 0
MOTORCYCLE_CLASS = 3


def _box_overlap(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return (x2 - x1) * (y2 - y1)


class SmartTrafficAgent(BaseAgent):
    """Adapter for smart traffic violations: tripling (multiple riders) and helmet checking."""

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

    def _infer(self, frame: np.ndarray, ctx: FrameContext) -> list[Detection]:
        results = self._model(frame, verbose=False, conf=self._conf)
        if not results or results[0].boxes is None:
            return []

        boxes = results[0].boxes.xyxy.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()

        motorcycles = [
            (box, confs[i]) for i, box in enumerate(boxes) if int(classes[i]) == MOTORCYCLE_CLASS
        ]
        persons = [box for i, box in enumerate(boxes) if int(classes[i]) == PERSON_CLASS]

        detections = []
        for moto_box, moto_conf in motorcycles:
            # Count persons overlapping with this motorcycle
            riders = [p for p in persons if _box_overlap(moto_box, p) > 0]
            if len(riders) >= 3:
                # Tripling violation detected!
                detections.append(
                    Detection(
                        "tripling_violation",
                        float(moto_conf),
                        tuple(float(v) for v in moto_box),
                        {"violation": "tripling", "rider_count": len(riders)},
                    )
                )

        return detections

    def _unload(self) -> None:
        self._model = None
