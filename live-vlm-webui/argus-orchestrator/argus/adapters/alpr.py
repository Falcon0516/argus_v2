"""Automatic License Plate Recognition (ALPR) adapter."""
from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from ..agents.base import AgentError, BaseAgent
from ..schemas import Detection, FrameContext

log = logging.getLogger("argus.adapters.alpr")

VEHICLE_CLASSES = {2, 3, 5, 7}  # car, motorcycle, bus, truck


class ALPRAgent(BaseAgent):
    """Adapter for license plate detection and OCR."""

    def _load(self) -> None:
        self._alpr = None
        self._yolo = None
        # Attempt to load fast-alpr if available
        try:
            from fast_alpr import ALPR

            self._alpr = ALPR(
                detector_model="yolo-v9-t-384-license-plate-end2end",
                ocr_model="cct-xs-v2-global-model",
            )
            log.info("ALPR loaded with fast_alpr backend")
            return
        except ImportError:
            log.info("fast_alpr not installed; using vehicle plate region detection fallback")

        try:
            from ultralytics import YOLO

            weights = self.spec.weights or "yolov8n.pt"
            w_path = self.model_dir / weights
            target = str(w_path) if w_path.is_file() else "yolov8n.pt"
            self._yolo = YOLO(target)
        except ImportError as e:
            raise AgentError(f"ultralytics required for ALPR fallback: {e}") from e

    def _infer(self, frame: np.ndarray, ctx: FrameContext) -> list[Detection]:
        if self._alpr is not None:
            alpr_results = self._alpr.predict(frame)
            detections = []
            for item in alpr_results:
                plate_text = getattr(item, "ocr", "") or "plate"
                conf = float(getattr(item, "confidence", 0.90))
                bbox = getattr(item, "bounding_box", None)
                if bbox is not None:
                    detections.append(
                        Detection(
                            "license_plate",
                            conf,
                            tuple(float(v) for v in bbox),
                            {"plate_text": plate_text},
                        )
                    )
            return detections

        if self._yolo is not None:
            results = self._yolo(frame, verbose=False, conf=0.40)
            if not results or results[0].boxes is None:
                return []
            boxes = results[0].boxes.xyxy.cpu().numpy()
            classes = results[0].boxes.cls.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()

            detections = []
            for box, cls_id, conf in zip(boxes, classes, confs):
                if int(cls_id) in VEHICLE_CLASSES:
                    # Plate area is typically lower third of vehicle
                    vx1, vy1, vx2, vy2 = box
                    vh = vy2 - vy1
                    plate_bbox = (
                        float(vx1 + (vx2 - vx1) * 0.25),
                        float(vy1 + vh * 0.65),
                        float(vx2 - (vx2 - vx1) * 0.25),
                        float(vy2),
                    )
                    detections.append(
                        Detection(
                            "license_plate",
                            float(conf),
                            plate_bbox,
                            {"vehicle_box": list(map(float, box))},
                        )
                    )
            return detections

        return []

    def _unload(self) -> None:
        self._alpr = None
        self._yolo = None
