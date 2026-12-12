"""Face recognition and verification adapter."""

from __future__ import annotations

import logging

import numpy as np

from ..agents.base import AgentError, BaseAgent
from ..schemas import Detection, FrameContext

log = logging.getLogger("argus.adapters.face")


class FaceRecognitionAgent(BaseAgent):
    """Adapter for face detection and matching."""

    def _load(self) -> None:
        from ..edge_yolo import SharedModelHub

        self._use_insightface = SharedModelHub.get_face_app() is not None
        if self._use_insightface:
            log.info("FaceRecognitionAgent attached to shared InsightFace instance")
            return
        log.info("InsightFace not available; using shared YOLOv8n head detection fallback")
        SharedModelHub.get_yolo_n()

    def _infer(self, frame: np.ndarray, ctx: FrameContext) -> list[Detection]:
        from ..edge_yolo import SharedModelHub

        if self._use_insightface:
            faces = SharedModelHub.run_face_analysis(frame)
            detections = []
            for face in faces:
                bbox = tuple(float(v) for v in face.bbox)
                conf = float(face.det_score)
                emb = getattr(face, "normed_embedding", None)
                attrs = {"age": getattr(face, "age", None)}
                if emb is not None:
                    attrs["embedding"] = [round(float(x), 5) for x in emb.tolist()]
                detections.append(Detection("face", conf, bbox, attrs))
            return detections

        results = SharedModelHub.predict_yolo_n(frame, conf=0.35, classes=[0])
        if not results or results.boxes is None:
            return []
        boxes = results.boxes.xyxy.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy()
        detections = []
        for box, conf in zip(boxes, confs):
            x1, y1, x2, y2 = box
            h = y2 - y1
            face_box = (float(x1), float(y1), float(x2), float(y1 + h * 0.25))
            detections.append(Detection("face", float(conf), face_box, {"type": "person_face"}))
        return detections

    def _unload(self) -> None:
        self._use_insightface = False
