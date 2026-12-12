"""Person tracking live adapter."""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from ..agents.base import AgentError, BaseAgent
from ..schemas import Detection, FrameContext

log = logging.getLogger("argus.adapters.person_tracking")

PERSON_CLASS = 0


class PersonTrackingAgent(BaseAgent):
    """Adapter for multi-person tracking with persistent IDs."""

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
        self._active_tracks: set[int] = set()

    def _infer(self, frame: np.ndarray, ctx: FrameContext) -> list[Detection]:
        results = self._model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
            conf=self._conf,
            classes=[PERSON_CLASS],
        )[0]
        if results.boxes is None:
            return []

        boxes = results.boxes.xyxy.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy()
        ids = (
            results.boxes.id.cpu().numpy().astype(int)
            if results.boxes.id is not None
            else [i for i in range(len(boxes))]
        )

        detections = []
        for box, conf, trk_id in zip(boxes, confs, ids):
            self._active_tracks.add(int(trk_id))
            detections.append(
                Detection(
                    "person",
                    float(conf),
                    tuple(float(v) for v in box),
                    {"track_id": int(trk_id)},
                )
            )

        return detections

    def reset(self) -> None:
        self._active_tracks.clear()

    def _unload(self) -> None:
        self._model = None
        self.reset()
