"""Agent contract. An *agent* = one loaded detection model plus its (optional) temporal state.

Lifecycle:  spawn (load) -> infer() per frame -> unload() when the pool evicts it.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from ..registry import ModelSpec
from ..schemas import Detection, FrameContext


class AgentError(RuntimeError):
    pass


class BaseAgent(ABC):
    def __init__(self, spec: ModelSpec, models_root: Path):
        self.spec = spec
        self.models_root = Path(models_root)
        self.loaded = False
        self.lock = threading.Lock()  # serialises infer(): most inference libs are not thread-safe

    @property
    def model_dir(self) -> Path:
        return self.models_root / self.spec.directory if self.spec.directory else self.models_root

    # -- lifecycle -------------------------------------------------------------------------
    def load(self) -> None:
        """Load weights / allocate state. Called once by the pool, before the first infer()."""
        self._load()
        self.loaded = True

    def unload(self) -> None:
        """Free memory. Must be safe to call twice."""
        try:
            self._unload()
        finally:
            self.loaded = False

    def infer(self, frame: np.ndarray, ctx: FrameContext) -> list[Detection]:
        if not self.loaded:
            raise AgentError(f"{self.spec.name}: infer() before load()")
        with self.lock:
            return self._infer(frame, ctx)

    def reset(self) -> None:
        """Drop temporal state (e.g. when a camera's scene changed completely). Default: nothing."""

    # -- to implement ----------------------------------------------------------------------
    @abstractmethod
    def _load(self) -> None: ...

    @abstractmethod
    def _infer(self, frame: np.ndarray, ctx: FrameContext) -> list[Detection]: ...

    def _unload(self) -> None:
        pass
