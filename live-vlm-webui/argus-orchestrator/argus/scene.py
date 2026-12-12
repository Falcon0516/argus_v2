"""Cheap scene-change detector so the (slow, costly) VLM is only called when needed."""

from __future__ import annotations

from typing import Optional

import numpy as np


def _thumb(frame: np.ndarray, size: int = 32) -> np.ndarray:
    gray = frame.mean(axis=2) if frame.ndim == 3 else frame
    h, w = gray.shape[:2]
    ys = np.linspace(0, h - 1, size).astype(int)
    xs = np.linspace(0, w - 1, size).astype(int)
    return gray[np.ix_(ys, xs)].astype(np.float32) / 255.0


class SceneChangeDetector:
    """Mean absolute difference between thumbnails of the current and the last *routed* frame."""

    def __init__(self, threshold: float = 0.18):
        self.threshold = threshold
        self._ref: Optional[np.ndarray] = None

    def score(self, frame: np.ndarray) -> float:
        if self._ref is None:
            return 1.0
        return float(np.abs(_thumb(frame) - self._ref).mean())

    def changed(self, frame: np.ndarray) -> bool:
        return self.score(frame) >= self.threshold

    def mark_routed(self, frame: np.ndarray) -> None:
        self._ref = _thumb(frame)
