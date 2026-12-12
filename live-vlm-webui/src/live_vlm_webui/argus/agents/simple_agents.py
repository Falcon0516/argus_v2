"""Stub + mock agents: let the whole pipeline run before every model adapter exists."""

from __future__ import annotations

import logging
import time

import numpy as np

from ..schemas import Detection, FrameContext
from .base import BaseAgent

log = logging.getLogger("argus.agents")


class StubAgent(BaseAgent):
    """Placeholder: loads instantly, detects nothing. Marks that the adapter is not wired yet."""

    def _load(self) -> None:
        log.warning(
            "%s is a STUB agent (no adapter wired) - it will never detect anything", self.spec.name
        )

    def _infer(self, frame: np.ndarray, ctx: FrameContext) -> list[Detection]:
        return []


class MockAgent(BaseAgent):
    """Synthetic detections for demos/tests. options: load_delay_s, every_n, label, confidence."""

    def _load(self) -> None:
        time.sleep(float(self.spec.options.get("load_delay_s", 0.0)))
        self._n = 0

    def _infer(self, frame: np.ndarray, ctx: FrameContext) -> list[Detection]:
        self._n += 1
        if self._n % int(self.spec.options.get("every_n", 1)) != 0:
            return []
        h, w = frame.shape[:2]
        label = str(
            self.spec.options.get("label")
            or (
                sorted(self.spec.alert_labels)[0]
                if self.spec.alert_labels
                else f"{self.spec.name}:hit"
            )
        )
        return [
            Detection(
                label,
                float(self.spec.options.get("confidence", 0.9)),
                (w * 0.25, h * 0.25, w * 0.6, h * 0.7),
                {"mock": True},
            )
        ]
