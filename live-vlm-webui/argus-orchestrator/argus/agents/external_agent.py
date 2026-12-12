"""Run a model in its own process (own venv / own deps) and read JSON detections from stdout.

Command contract (models.yaml -> command: [...]):
  * the literal token {frame} is replaced by a path to a temporary JPEG of the frame
  * the process prints ONE JSON document to stdout:  {"detections": [{"label": "...", "confidence": 0.9,
    "bbox": [x1,y1,x2,y2], "attributes": {...}}]}
This is the escape hatch for models with conflicting dependencies (CoreML, torchreid, boxmot, ...).
Note: stateless per call. Stateful models should use kind: python instead.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile

import numpy as np

from ..schemas import Detection, FrameContext
from .base import AgentError, BaseAgent


class ExternalAgent(BaseAgent):
    def _load(self) -> None:
        if not self.spec.command:
            raise AgentError(f"{self.spec.name}: kind=external needs a 'command'")
        self._timeout = float(self.spec.options.get("timeout_s", 10))
        self._cwd = str(self.model_dir) if self.model_dir.is_dir() else None

    def _infer(self, frame: np.ndarray, ctx: FrameContext) -> list[Detection]:
        import cv2

        fd, path = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        try:
            cv2.imwrite(path, frame)
            argv = [a.replace("{frame}", path) for a in self.spec.command]
            proc = subprocess.run(
                argv, capture_output=True, text=True, timeout=self._timeout, cwd=self._cwd
            )
        except subprocess.TimeoutExpired as e:
            raise AgentError(f"{self.spec.name}: external command timed out") from e
        finally:
            try:
                os.remove(path)
            except OSError:
                pass
        if proc.returncode != 0:
            raise AgentError(
                f"{self.spec.name}: exit {proc.returncode}: {proc.stderr.strip()[:300]}"
            )
        try:
            items = json.loads(proc.stdout)["detections"]
            return [
                Detection(
                    str(d["label"]),
                    float(d["confidence"]),
                    tuple(d["bbox"]) if d.get("bbox") else None,
                    d.get("attributes", {}),
                )
                for d in items
            ]
        except (ValueError, KeyError, TypeError) as e:
            raise AgentError(f"{self.spec.name}: bad JSON from command: {e}") from e
