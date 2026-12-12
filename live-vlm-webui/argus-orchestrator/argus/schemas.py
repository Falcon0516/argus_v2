"""Plain data containers shared across the orchestrator."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class RouterDecision:
    """Validated output of the VLM scene router."""

    description: str
    models: tuple[str, ...]  # canonical registry names, priority order, len <= max
    raw: str = ""  # raw VLM text (for audit / debugging)
    invalid: tuple[str, ...] = ()  # names the VLM produced that are not in the registry
    latency_ms: float = 0.0
    error: Optional[str] = None  # set when the call or the parse failed

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def is_none(self) -> bool:
        """VLM looked at the frame and explicitly decided nothing is relevant."""
        return self.ok and not self.models


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: Optional[tuple[float, float, float, float]] = None  # x1, y1, x2, y2 in pixels
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "bbox": [round(float(v), 1) for v in self.bbox] if self.bbox else None,
            "attributes": self.attributes,
        }


@dataclass
class FrameContext:
    camera_id: str
    frame_index: int
    timestamp: float = field(default_factory=time.time)
    scene_description: str = ""


@dataclass
class AgentResult:
    model: str
    camera_id: str
    frame_index: int
    detections: list[Detection]
    latency_ms: float
    error: Optional[str] = None


@dataclass
class Event:
    """An alert-worthy detection, ready to be logged / pushed to NATS / Telegram later."""

    timestamp: float
    camera_id: str
    frame_index: int
    model: str
    severity: str  # info | warning | critical
    label: str
    confidence: float
    bbox: Optional[tuple[float, float, float, float]]
    scene_description: str
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": round(self.timestamp, 3),
            "camera_id": self.camera_id,
            "frame_index": self.frame_index,
            "model": self.model,
            "severity": self.severity,
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "bbox": [round(float(v), 1) for v in self.bbox] if self.bbox else None,
            "scene_description": self.scene_description,
            "attributes": self.attributes,
        }


@dataclass
class FrameReport:
    """What one orchestrator step produced (useful for tests, CLI and later the dashboard)."""

    camera_id: str
    frame_index: int
    active_models: list[str]
    results: list[AgentResult] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    decision: Optional[RouterDecision] = None  # only set on steps where a routing decision landed
