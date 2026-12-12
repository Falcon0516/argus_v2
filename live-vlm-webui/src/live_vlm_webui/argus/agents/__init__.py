"""Agent factory: ModelSpec.kind -> concrete agent class."""

from __future__ import annotations

import importlib
from dataclasses import replace
from pathlib import Path

from ..registry import ModelSpec
from .base import AgentError, BaseAgent
from .external_agent import ExternalAgent
from .simple_agents import MockAgent, StubAgent
from .ultralytics_agent import UltralyticsAgent

__all__ = ["AgentError", "BaseAgent", "create_agent"]


def _import_entry(entry: str):
    if ":" not in entry:
        raise AgentError(
            f"python agent entry must look like 'package.module:ClassName', got '{entry}'"
        )
    mod, cls = entry.split(":", 1)
    return getattr(importlib.import_module(mod), cls)


def create_agent(spec: ModelSpec, models_root: Path, force_kind: str | None = None) -> BaseAgent:
    """Build (but do not load) the agent for a spec. `force_kind='mock'` swaps every agent for a mock."""
    if force_kind:
        spec = replace(spec, kind=force_kind)
    if spec.kind == "ultralytics":
        return UltralyticsAgent(spec, models_root)
    if spec.kind == "external":
        return ExternalAgent(spec, models_root)
    if spec.kind == "python":
        cls = _import_entry(spec.entry)
        if not (isinstance(cls, type) and issubclass(cls, BaseAgent)):
            raise AgentError(f"{spec.entry} must be a subclass of argus.agents.BaseAgent")
        return cls(spec, models_root)
    if spec.kind == "mock":
        return MockAgent(spec, models_root)
    if spec.kind == "stub":
        return StubAgent(spec, models_root)
    raise AgentError(f"unsupported kind '{spec.kind}' for {spec.name}")
