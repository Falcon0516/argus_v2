"""Generic Ultralytics YOLO adapter (detect / segment). Used when raw detections ARE the event."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np

from .. import postprocess
from ..schemas import Detection, FrameContext
from .base import AgentError, BaseAgent


class UltralyticsAgent(BaseAgent):
    def _load(self) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise AgentError("ultralytics is not installed: pip install ultralytics") from e

        from ..edge_yolo import SharedModelHub, resolve_weight_path

        self._shared_yolo_n = False
        weights = self.model_dir / self.spec.weights
        if weights.is_file():
            target = str(weights)
        else:
            resolved = resolve_weight_path(self.spec.weights, self.model_dir)
            if Path(resolved).is_file() or self.spec.weights.startswith(("yolo", "yolov")):
                target = resolved
            else:
                raise AgentError(f"{self.spec.name}: weights not found at {weights}")

        # 8GB-RAM optimization: reuse the single shared YOLOv8n backbone instead of duplicating weights
        if Path(target).name == "yolov8n.pt":
            self._model = SharedModelHub.get_yolo_n()
            self._shared_yolo_n = True
        else:
            self._model = YOLO(target)

        # YOLO-World: `classes` are zero-shot text prompts instead of a post-hoc filter.
        self._world = "world" in target.lower()
        if self._world and self.spec.classes:
            self._model.set_classes(list(self.spec.classes))
        self._post = postprocess.get(self.spec.postprocess)
        self._class_filter = (
            None if self._world or not self.spec.classes else {c.lower() for c in self.spec.classes}
        )
        self._conf = float(
            self.spec.options.get("infer_conf", 0.25)
        )  # permissive; alerting uses min_confidence

    def _infer(self, frame: np.ndarray, ctx: FrameContext) -> list[Detection]:
        if getattr(self, "_shared_yolo_n", False):
            from ..edge_yolo import SharedModelHub

            res = SharedModelHub.predict_yolo_n(frame, conf=self._conf, imgsz=480)
        else:
            import os

            device = os.environ.get("ARGUS_DEVICE", "cpu")
            res = self._model.predict(
                frame, conf=self._conf, imgsz=480, device=device, verbose=False
            )[0]
        names = res.names
        dets: list[Detection] = []
        if res.boxes is not None:
            for i, b in enumerate(res.boxes):
                label = str(names[int(b.cls)])
                if self._class_filter and label.lower() not in self._class_filter:
                    continue
                attrs = {}
                if self.spec.task == "segment" and getattr(res, "masks", None) is not None:
                    attrs["mask_area_px"] = float(
                        res.masks.data[i].sum()
                    )  # pixel area; convert to m^2 with calibration
                dets.append(
                    Detection(
                        label, float(b.conf), tuple(float(v) for v in b.xyxy[0].tolist()), attrs
                    )
                )
        return self._post(dets, frame, self.spec)

    def _unload(self) -> None:
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
