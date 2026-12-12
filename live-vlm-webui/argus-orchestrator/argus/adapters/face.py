"""Face recognition and verification adapter."""
from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from ..agents.base import AgentError, BaseAgent
from ..schemas import Detection, FrameContext

log = logging.getLogger("argus.adapters.face")


class FaceRecognitionAgent(BaseAgent):
    """Adapter for face detection and matching."""

    def _load(self) -> None:
        self._insightface = None
        self._cascade = None

        # Attempt to load InsightFace
        try:
            from insightface.app import FaceAnalysis

            app = FaceAnalysis(name="buffalo_s", providers=["CPUExecutionProvider"])
            app.prepare(ctx_id=0, det_size=(320, 320))
            self._insightface = app
            log.info("FaceRecognitionAgent loaded using InsightFace")
            return
        except (ImportError, Exception) as e:
            log.info(f"InsightFace not available ({e}); using YOLO face/head detection fallback")

        try:
            from ultralytics import YOLO

            weights = self.spec.weights or "yolov8n.pt"
            w_path = self.model_dir / weights
            target = str(w_path) if w_path.is_file() else "yolov8n.pt"
            self._yolo = YOLO(target)
        except ImportError as e:
            raise AgentError(f"ultralytics required for face fallback: {e}") from e

    def _infer(self, frame: np.ndarray, ctx: FrameContext) -> list[Detection]:
        if self._insightface is not None:
            faces = self._insightface.get(frame)
            detections = []
            for face in faces:
                bbox = tuple(float(v) for v in face.bbox)
                conf = float(face.det_score)
                detections.append(Detection("face", conf, bbox, {"age": getattr(face, "age", None)}))
            return detections

        if self._yolo is not None:
            results = self._yolo(frame, verbose=False, conf=0.35, classes=[0])[0]
            if not results or results.boxes is None:
                return []
            boxes = results.boxes.xyxy.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()
            detections = []
            for box, conf in zip(boxes, confs):
                # Head/face region is the top 25% of the person box
                x1, y1, x2, y2 = box
                h = y2 - y1
                face_box = (float(x1), float(y1), float(x2), float(y1 + h * 0.25))
                detections.append(Detection("face", float(conf), face_box, {"type": "person_face"}))
            return detections

        return []

    def _unload(self) -> None:
        self._insightface = None
        self._yolo = None
