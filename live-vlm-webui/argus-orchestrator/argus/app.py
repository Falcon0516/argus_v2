"""Wiring: settings + registry + router + pool + sink -> Orchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .config import Settings, load_settings
from .events import EventSink
from .orchestrator import Orchestrator
from .pool import AgentPool
from .registry import ModelRegistry
from .router import OpenAICompatVLM, SceneRouter, VLMClient
from .vlm_probe import resolve_vlm_settings


def build_orchestrator(
    settings: Settings,
    vlm: Optional[VLMClient] = None,
    mock_agents: bool = False,
    echo_events: bool = True,
    passive: bool = False,
) -> Orchestrator:
    registry = ModelRegistry.from_yaml(settings.resolve(settings.paths.registry))
    o = settings.orchestrator
    router = (
        None
        if passive
        else SceneRouter(
            vlm or OpenAICompatVLM(resolve_vlm_settings(settings.vlm)),
            registry,
            o.max_models_per_frame,
        )
    )
    pool = AgentPool(
        registry,
        settings.resolve(settings.paths.models_root),
        o.max_loaded_models,
        o.idle_ttl_s,
        force_kind="mock" if mock_agents else None,
    )
    sink = EventSink(
        settings.resolve(settings.paths.events_log), o.event_cooldown_s, echo=echo_events
    )
    return Orchestrator(registry, router, pool, sink, o)


def load(
    settings_path: str | Path | None = "config/settings.yaml", **kw
) -> tuple[Settings, Orchestrator]:
    settings = load_settings(settings_path)
    return settings, build_orchestrator(settings, **kw)
