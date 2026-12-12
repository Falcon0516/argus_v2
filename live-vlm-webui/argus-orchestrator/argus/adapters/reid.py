"""Person Re-ID search adapter."""
from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from ..agents.base import AgentError, BaseAgent
from ..schemas import Detection, FrameContext

log = logging.getLogger("argus.adapters.reid")

PERSON_CLASS = 0


class PersonReIDAgent(BaseAgent):
    """Adapter for multi-camera person re-identification and feature extraction."""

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
        results = self._model(
            frame,
            verbose=False,
            conf=self._conf,
            classes=[PERSON_CLASS],
        )[0]
        if results.boxes is None:
            return []

        boxes = results.boxes.xyxy.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy()

        detections = []
        for box, conf in zip(boxes, confs):
            x1, y1, x2, y2 = map(int, box)
            crop = frame[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
            # Compute a lightweight color appearance signature (histogram) as embedding
            hist_feat = []
            if crop.size > 0:
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0, 1], None, [8, 8], [0, 180, 0, 256])
                cv2.normalize(hist, hist)
                hist_feat = hist.flatten()[:8].tolist()

            detections.append(
                Detection(
                    "reid_target",
                    float(conf),
                    tuple(float(v) for v in box),
                    {"color_signature": hist_feat},
                )
            )

        return detections

    def _unload(self) -> None:
        self._model = None
