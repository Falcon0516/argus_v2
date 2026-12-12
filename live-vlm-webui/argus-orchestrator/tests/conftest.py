import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from argus.config import OrchestratorSettings  # noqa: E402
from argus.events import EventSink  # noqa: E402
from argus.orchestrator import Orchestrator  # noqa: E402
from argus.pool import AgentPool  # noqa: E402
from argus.registry import ModelRegistry  # noqa: E402
from argus.router import SceneRouter, ScriptedVLM  # noqa: E402


@pytest.fixture(scope="session")
def registry():
    return ModelRegistry.from_yaml(ROOT / "config" / "models.yaml")


@pytest.fixture
def frame():
    return np.full((120, 160, 3), 100, dtype=np.uint8)


def make_orch(registry, script, tmp_path, **over):
    cfg = OrchestratorSettings(
        router_interval_s=0.0, min_route_gap_s=0.0, agent_stride=1, event_cooldown_s=0.0, **over
    )
    router = SceneRouter(ScriptedVLM(script), registry, cfg.max_models_per_frame)
    pool = AgentPool(registry, tmp_path, cfg.max_loaded_models, cfg.idle_ttl_s, force_kind="mock")
    sink = EventSink(tmp_path / "events.jsonl", cfg.event_cooldown_s, echo=False)
    return Orchestrator(registry, router, pool, sink, cfg)


def settle(orch, session, frame, idx):
    """Deterministic: applies exactly ONE router decision per call (and returns that step's report)."""
    if session.route_future is None:
        orch.step(session, frame, idx)  # first call: kick off a route
    session.route_future.result(timeout=5)  # wait for the in-flight route
    return orch.step(session, frame, idx + 1)  # applies it (and starts the next one)
