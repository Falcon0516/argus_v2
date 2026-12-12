"""Model registry: single source of truth for the 18 ARGUS detection models.

The router prompt, the validation of VLM output and the agent factory are all driven from
config/models.yaml, so they can never drift apart.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

SEVERITIES = ("info", "warning", "critical")
KINDS = ("ultralytics", "python", "external", "mock", "stub")


class RegistryError(ValueError):
    pass


@dataclass(frozen=True)
class ModelSpec:
    name: str  # exact name the VLM must output
    router_hint: str  # one-line description shown to the VLM
    kind: str = "stub"  # how the agent is built (see argus/agents)
    directory: str = ""  # model project folder under models_root
    weights: str = ""  # path relative to `directory`
    task: str = "detect"  # detect | segment | pose
    stateful: bool = False  # keeps temporal state -> one instance per camera
    severity: str = "warning"
    alert_labels: Optional[frozenset[str]] = (
        None  # None -> every detection above min_confidence alerts
    )
    min_confidence: float = 0.4
    classes: tuple[str, ...] = ()  # optional class-name filter / YOLO-World prompts
    postprocess: str = ""  # name of a function in argus.postprocess
    entry: str = ""  # kind=python -> "package.module:ClassName"
    command: tuple[str, ...] = ()  # kind=external -> argv template, {frame} placeholder
    options: dict[str, Any] = field(default_factory=dict)


def _canon(name: str) -> str:
    """Loose key used to forgive trivial VLM slips (case, '_' vs '-', spaces)."""
    return re.sub(r"[\s_\-]+", "", name).lower()


class ModelRegistry:
    def __init__(self, specs: list[ModelSpec]):
        self._specs: dict[str, ModelSpec] = {}
        self._canon: dict[str, str] = {}
        for s in specs:
            if s.name in self._specs:
                raise RegistryError(f"duplicate model name: {s.name}")
            if s.kind not in KINDS:
                raise RegistryError(f"{s.name}: unknown kind '{s.kind}' (allowed: {KINDS})")
            if s.severity not in SEVERITIES:
                raise RegistryError(f"{s.name}: unknown severity '{s.severity}'")
            if s.name.lower() == "none":
                raise RegistryError("'none' is reserved for the router")
            key = _canon(s.name)
            if key in self._canon:
                raise RegistryError(
                    f"{s.name} collides with {self._canon[key]} after normalisation"
                )
            self._specs[s.name] = s
            self._canon[key] = s.name

    # -- lookups ---------------------------------------------------------------------------
    def names(self) -> list[str]:
        return list(self._specs)

    def specs(self) -> list[ModelSpec]:
        return list(self._specs.values())

    def get(self, name: str) -> ModelSpec:
        try:
            return self._specs[name]
        except KeyError:
            raise RegistryError(f"unknown model: {name}") from None

    def __contains__(self, name: str) -> bool:
        return name in self._specs

    def canonicalize(self, name: str) -> Optional[str]:
        """Return the exact registry name for a VLM-produced name, or None if it is not a model."""
        if name in self._specs:
            return name
        return self._canon.get(_canon(name))

    # -- loading ---------------------------------------------------------------------------
    @classmethod
    def from_yaml(cls, path: str | Path) -> "ModelRegistry":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        items = data.get("models")
        if not isinstance(items, list) or not items:
            raise RegistryError(f"{path}: expected a non-empty 'models:' list")
        specs = []
        for raw in items:
            raw = dict(raw)
            if "name" not in raw or "router_hint" not in raw:
                raise RegistryError(f"{path}: every model needs 'name' and 'router_hint': {raw}")
            if raw.get("alert_labels") is not None:
                raw["alert_labels"] = frozenset(raw["alert_labels"])
            raw["classes"] = tuple(raw.get("classes", ()))
            raw["command"] = tuple(raw.get("command", ()))
            raw["options"] = dict(raw.get("options", {}))
            try:
                specs.append(ModelSpec(**raw))
            except TypeError as e:
                raise RegistryError(f"{raw.get('name')}: {e}") from None
        return cls(specs)
