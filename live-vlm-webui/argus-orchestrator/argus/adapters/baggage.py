"""Unattended baggage detection adapter."""
from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np

from ..agents.base import AgentError, BaseAgent
from ..schemas import Detection, FrameContext

log = logging.getLogger("argus.adapters.baggage")

PERSON_CLASS = 0
BAG_CLASSES = {24: "backpack", 26: "handbag", 28: "suitcase"}


def _centre(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _distance(box1, box2):
    c1 = _centre(box1)
    c2 = _centre(box2)
    return math.sqrt((c2[0] - c1[0]) ** 2 + (c2[1] - c1[1]) ** 2)


class BaggageAgent(BaseAgent):
    """Adapter for unattended baggage, backpack, and luggage detection."""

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
        self._dist_threshold = float(self.spec.options.get("distance_threshold", 150.0))
        self._unattended_count = {}

    def _infer(self, frame: np.ndarray, ctx: FrameContext) -> list[Detection]:
        results = self._model(frame, verbose=False, conf=self._conf)
        if not results or results[0].boxes is None:
            return []

        boxes = results[0].boxes.xyxy.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()

        persons = [box for i, box in enumerate(boxes) if int(classes[i]) == PERSON_CLASS]
        bags = [
            (box, confs[i], BAG_CLASSES[int(classes[i])])
            for i, box in enumerate(boxes)
            if int(classes[i]) in BAG_CLASSES
        ]

        detections = []
        for bag_box, conf, bag_name in bags:
            # Check distance to closest person
            closest_dist = min((_distance(bag_box, p) for p in persons), default=9999.0)
            if closest_dist > self._dist_threshold:
                detections.append(
                    Detection(
                        "unattended_baggage",
                        float(conf),
                        tuple(float(v) for v in bag_box),
                        {"bag_type": bag_name, "distance_to_owner": closest_dist},
                    )
                )

        return detections

    def reset(self) -> None:
        self._unattended_count.clear()

    def _unload(self) -> None:
        self._model = None
        self.reset()
