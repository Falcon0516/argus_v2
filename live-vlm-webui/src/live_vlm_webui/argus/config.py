"""Typed settings loaded from config/settings.yaml (every key has a safe default)."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class VLMSettings:
    base_url: str = "http://localhost:8000/v1"
    model: str = "your-vlm-model-name"
    api_key_env: str = "VLM_API_KEY"
    timeout_s: float = 20.0
    max_tokens: int = 512
    temperature: float = 0.0
    image_max_side: int = 768
    jpeg_quality: int = 80
    retries: int = 1
    extra_body: dict[str, Any] = field(
        default_factory=dict
    )  # merged into the request (e.g. backend-specific knobs)


@dataclass
class OrchestratorSettings:
    max_loaded_models: int = 3
    max_models_per_frame: int = 3
    router_interval_s: float = 5.0
    min_route_gap_s: float = 1.5
    scene_change_threshold: float = 0.18
    drop_after_misses: int = 2
    agent_stride: int = 2
    agent_timeout_s: float = 5.0
    idle_ttl_s: float = 90.0
    event_cooldown_s: float = 10.0


@dataclass
class PathSettings:
    models_root: str = "./models"
    registry: str = "./config/models.yaml"
    events_log: str = "./logs/events.jsonl"


@dataclass
class CameraSettings:
    id: str
    source: Any = 0
    fallback_models: list[str] = field(default_factory=list)


@dataclass
class Settings:
    paths: PathSettings = field(default_factory=PathSettings)
    vlm: VLMSettings = field(default_factory=VLMSettings)
    orchestrator: OrchestratorSettings = field(default_factory=OrchestratorSettings)
    cameras: list[CameraSettings] = field(default_factory=list)
    base_dir: Path = field(default_factory=Path.cwd)  # config-relative paths resolve against this

    def resolve(self, p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else (self.base_dir / path).resolve()


def _fill(cls, data: dict[str, Any], section: str):
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"settings: unknown key(s) in '{section}': {sorted(unknown)}")
    return cls(**data)


def load_settings(path: str | Path | None = None) -> Settings:
    if path is None or not Path(path).exists():
        bundled = Path(__file__).parent / "config" / "settings.yaml"
        if bundled.exists() and (path is None or not Path(path).exists()):
            path = bundled
        elif path is None:
            return Settings()
    path = Path(path).resolve()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    s = Settings(
        paths=_fill(PathSettings, data.get("paths", {}), "paths"),
        vlm=_fill(VLMSettings, data.get("vlm", {}), "vlm"),
        orchestrator=_fill(OrchestratorSettings, data.get("orchestrator", {}), "orchestrator"),
        cameras=[_fill(CameraSettings, c, "cameras") for c in data.get("cameras", [])],
        base_dir=path.parent.parent if path.parent.name == "config" else path.parent,
    )
    o = s.orchestrator
    if o.max_loaded_models < 1 or o.max_models_per_frame < 1 or o.agent_stride < 1:
        raise ValueError(
            "settings: max_loaded_models, max_models_per_frame, agent_stride must be >= 1"
        )
    return s
