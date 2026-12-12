"""Automatic License Plate Recognition (ALPR) adapter."""

from __future__ import annotations

import logging

import numpy as np

from ..agents.base import AgentError, BaseAgent
from ..schemas import Detection, FrameContext

log = logging.getLogger("argus.adapters.alpr")

VEHICLE_CLASSES = {2, 3, 5, 7}  # car, motorcycle, bus, truck


class ALPRAgent(BaseAgent):
    """Adapter for license plate detection and OCR."""

    def _load(self) -> None:
        from ..edge_yolo import SharedModelHub

        self._use_alpr = SharedModelHub.get_alpr() is not None
        if self._use_alpr:
            log.info("ALPRAgent attached to shared Fast-ALPR backend")
            return
        log.info("fast_alpr unavailable; using shared YOLOv8n vehicle plate region fallback")
        SharedModelHub.get_yolo_n()

    def _infer(self, frame: np.ndarray, ctx: FrameContext) -> list[Detection]:
        from ..edge_yolo import SharedModelHub

        if self._use_alpr:
            plates = SharedModelHub.run_alpr(frame)
            detections: list[Detection] = []
            for item in plates:
                if item["bbox"] is not None:
                    detections.append(
                        Detection(
                            f"plate:{item['plate']}",
                            float(item["confidence"]),
                            item["bbox"],
                            {"plate_text": item["plate"], "raw_text": item["raw_text"]},
                        )
                    )
            return detections

        results = SharedModelHub.predict_yolo_n(frame, conf=0.40)
        if not results or results.boxes is None:
            return []
        boxes = results.boxes.xyxy.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy()

        detections = []
        for box, cls_id, conf in zip(boxes, classes, confs):
            if int(cls_id) in VEHICLE_CLASSES:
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

    def _unload(self) -> None:
        self._use_alpr = False
