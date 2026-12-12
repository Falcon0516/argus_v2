"""Offline demo: synthetic video + scripted VLM + mock agents. Shows spawn / linger / evict / alerts.

python examples/demo_offline.py
"""

import logging
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from argus.config import OrchestratorSettings  # noqa: E402
from argus.events import EventSink  # noqa: E402
from argus.orchestrator import Orchestrator  # noqa: E402
from argus.pool import AgentPool  # noqa: E402
from argus.registry import ModelRegistry  # noqa: E402
from argus.router import SceneRouter, ScriptedVLM  # noqa: E402

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S"
)

ROOT = Path(__file__).resolve().parents[1]
registry = ModelRegistry.from_yaml(ROOT / "config" / "models.yaml")
cfg = OrchestratorSettings(
    router_interval_s=0.0,
    min_route_gap_s=0.0,
    agent_stride=1,
    drop_after_misses=2,
    max_loaded_models=3,
    event_cooldown_s=0.5,
)
script = [
    {
        "description": "Junction, cars at a red light, a motorcycle crosses the stop line.",
        "model_name": ["Smart-Traffic-Violation-Detection", "alpr-webcam"],
    },
    {
        "description": "Same junction; two vehicles collide.",
        "model_name": ["accident-detection", "alpr-webcam"],
    },
    {
        "description": "Same junction; wreck on the road.",
        "model_name": ["accident-detection", "alpr-webcam"],
    },
    {
        "description": "Store interior, person concealing an item.",
        "model_name": ["shoplifting-detection", "pose-anomaly-live"],
    },
    {
        "description": "Store interior, person concealing an item.",
        "model_name": ["shoplifting-detection", "pose-anomaly-live"],
    },
    {"description": "Store interior.", "model_name": ["shoplifting-detection"]},
    {"description": "Dark, blurry frame.", "model_name": ["none"]},
    {"description": "Dark, blurry frame.", "model_name": ["none"]},
]
tmp = Path(tempfile.mkdtemp())
orch = Orchestrator(
    registry,
    SceneRouter(ScriptedVLM(script, loop=False), registry, 3),
    AgentPool(registry, tmp, cfg.max_loaded_models, force_kind="mock"),
    EventSink(tmp / "events.jsonl", cfg.event_cooldown_s),
    cfg,
)
s = orch.new_session("demo-cam")
frame = np.full((240, 320, 3), 90, np.uint8)
for i in range(len(script) + 1):
    if s.route_future is None:
        orch.step(s, frame, 2 * i)
    s.route_future.result()  # demo only: wait so output is deterministic
    rep = orch.step(s, frame, 2 * i + 1)
    print(f"  step {i}: active={rep.active_models}  pool={sorted(orch.pool.loaded())}")
print("\npool status:", orch.pool.status())
print("events log :", tmp / "events.jsonl")
orch.close()
