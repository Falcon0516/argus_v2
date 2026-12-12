"""Pose anomaly detection adapter (falls, fighting, suspicious gait)."""
from __future__ import annotations

import logging
from collections import deque
import time
from typing import Optional

import numpy as np

from ..agents.base import AgentError, BaseAgent
from ..schemas import Detection, FrameContext

log = logging.getLogger("argus.adapters.pose_anomaly")


class PoseAnomalyAgent(BaseAgent):
    """Adapter for kinematic pose anomaly analysis (falling, fighting, collapsing)."""

    def _load(self) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise AgentError(f"ultralytics required for {self.spec.name}: {e}") from e

        weights = self.spec.weights or "yolov8n-pose.pt"
        w_path = self.model_dir / weights
        model_target = str(w_path) if w_path.is_file() else "yolov8n-pose.pt"
        self._model = YOLO(model_target)
        self._conf = float(self.spec.options.get("conf", 0.35))
        self._seq_len = int(self.spec.options.get("sequence_length", 30))

        self._kpt_buffers: dict[int, deque] = {}
        self._ratio_buffers: dict[int, deque] = {}
        self._torso_y_buffers: dict[int, deque] = {}

    def _infer(self, frame: np.ndarray, ctx: FrameContext) -> list[Detection]:
        results = self._model(frame, verbose=False, conf=self._conf)
        if not results or results[0].keypoints is None or results[0].boxes is None:
            return []

        boxes = results[0].boxes.xyxy.cpu().numpy()
        kpts_data = results[0].keypoints.data.cpu().numpy()  # (N, 17, 3)

        detections = []
        for track_id, (box, kpts) in enumerate(zip(boxes, kpts_data)):
            if track_id not in self._kpt_buffers:
                self._kpt_buffers[track_id] = deque(maxlen=self._seq_len)
                self._ratio_buffers[track_id] = deque(maxlen=self._seq_len)
                self._torso_y_buffers[track_id] = deque(maxlen=self._seq_len)

            x1, y1, x2, y2 = box
            w = max(x2 - x1, 1.0)
            h = max(y2 - y1, 1.0)
            aspect_ratio = w / h
            # Mid-torso y-level (shoulders and hips midpoint: 5, 6, 11, 12)
            torso_y = float(np.mean([kpts[5, 1], kpts[6, 1], kpts[11, 1], kpts[12, 1]]))

            self._ratio_buffers[track_id].append(aspect_ratio)
            self._torso_y_buffers[track_id].append(torso_y)
            self._kpt_buffers[track_id].append(kpts[:, :2])

            if len(self._ratio_buffers[track_id]) >= 5:
                torso_delta = (
                    self._torso_y_buffers[track_id][-1] - self._torso_y_buffers[track_id][0]
                )
                curr_ratio = self._ratio_buffers[track_id][-1]

                status = None
                conf = 0.0

                # 1. Fall detection: aspect ratio width > height and rapid torso drop
                if curr_ratio > 1.05 and torso_delta > 30:
                    status = "FALL_DETECTED"
                    conf = min(0.96, (curr_ratio * 0.4) + (torso_delta / 80.0) * 0.5)

                # 2. Aggressive/Fight stance: wrists raised above shoulders (wrists: 9, 10; shoulders: 5, 6)
                elif kpts[9, 1] < kpts[5, 1] and kpts[10, 1] < kpts[6, 1]:
                    wrist_dist = np.linalg.norm(kpts[9, :2] - kpts[10, :2])
                    if wrist_dist < w * 0.6:
                        status = "FIGHT_STANCE"
                        conf = 0.85

                if status:
                    detections.append(
                        Detection(
                            status,
                            float(conf),
                            (float(x1), float(y1), float(x2), float(y2)),
                            {"anomaly_type": status},
                        )
                    )

        return detections

    def reset(self) -> None:
        self._kpt_buffers.clear()
        self._ratio_buffers.clear()
        self._torso_y_buffers.clear()

    def _unload(self) -> None:
        self._model = None
        self.reset()
