import json

from conftest import make_orch, settle
from argus.scene import SceneChangeDetector
import numpy as np


def test_spawns_only_what_router_asks_for(registry, tmp_path, frame):
    orch = make_orch(
        registry,
        [{"description": "Junction", "model_name": ["accident-detection", "alpr-webcam"]}],
        tmp_path,
    )
    s = orch.new_session("c1")
    assert orch.pool.loaded() == []  # nothing loaded before the first route
    rep = settle(orch, s, frame, 0)
    assert rep.active_models == ["accident-detection", "alpr-webcam"]
    assert set(orch.pool.loaded()) == {"accident-detection@c1", "alpr-webcam"}
    orch.close()


def test_detections_become_events_with_severity(registry, tmp_path, frame):
    orch = make_orch(
        registry,
        [{"description": "Man with a gun", "model_name": ["realtime-weapon-detection"]}],
        tmp_path,
    )
    s = orch.new_session("c1")
    rep = settle(orch, s, frame, 0)
    assert len(rep.events) == 1
    e = rep.events[0]
    assert (
        e.severity == "critical"
        and e.model == "realtime-weapon-detection"
        and e.scene_description == "Man with a gun"
    )
    line = json.loads((tmp_path / "events.jsonl").read_text().splitlines()[0])
    assert line["camera_id"] == "c1"
    orch.close()


def test_none_decision_runs_nothing(registry, tmp_path, frame):
    orch = make_orch(registry, [{"description": "dark", "model_name": ["none"]}], tmp_path)
    s = orch.new_session("c1")
    rep = settle(orch, s, frame, 0)
    assert rep.active_models == [] and rep.results == [] and orch.pool.loaded() == []
    orch.close()


def test_scene_switch_swaps_models_with_hysteresis_and_eviction(registry, tmp_path, frame):
    script = [
        {"description": "road", "model_name": ["accident-detection", "alpr-webcam"]},
        {"description": "store", "model_name": ["shoplifting-detection"]},
        {"description": "store", "model_name": ["shoplifting-detection"]},
    ]
    orch = make_orch(registry, script, tmp_path, max_loaded_models=3, drop_after_misses=2)
    s = orch.new_session("c1")
    settle(orch, s, frame, 0)
    assert s.active == ["accident-detection", "alpr-webcam"]
    settle(orch, s, frame, 2)  # 2nd decision: old models linger one round
    assert s.active == ["shoplifting-detection", "accident-detection", "alpr-webcam"]
    settle(orch, s, frame, 4)  # 3rd decision: old models dropped
    assert s.active == ["shoplifting-detection"]
    orch.close()


def test_pool_cap_is_respected_across_cameras(registry, tmp_path, frame):
    script = [
        {"description": "x", "model_name": ["accident-detection", "alpr-webcam", "vandal-vision"]}
    ]
    orch = make_orch(registry, script, tmp_path, max_loaded_models=3)
    a, b = orch.new_session("A"), orch.new_session("B")
    settle(orch, a, frame, 0)
    rep = settle(orch, b, frame, 0)
    assert len(orch.pool.loaded()) <= 3
    assert "alpr-webcam" in rep.active_models  # shared stateless model is reused, not duplicated
    orch.close()


def test_vlm_failure_keeps_current_models_and_falls_back(registry, tmp_path, frame):
    orch = make_orch(registry, ["total garbage"], tmp_path)
    s = orch.new_session("c1", fallback_models=["Crowd_Density_Estimator", "not-a-model"])
    rep = settle(orch, s, frame, 0)
    assert s.active == ["Crowd_Density_Estimator"] and not s.had_good_decision
    orch.close()


def test_event_cooldown_dedupes(registry, tmp_path, frame):
    orch = make_orch(
        registry, [{"description": "x", "model_name": ["fire-and-smoke-detection"]}], tmp_path
    )
    orch.sink.cooldown_s = 60
    s = orch.new_session("c1")
    settle(orch, s, frame, 0)
    rep = orch.step(s, frame, 5)
    assert rep.results and rep.events == []
    orch.close()


def test_scene_change_detector(frame):
    d = SceneChangeDetector(0.1)
    assert d.changed(frame)  # nothing routed yet
    d.mark_routed(frame)
    assert not d.changed(frame)
    assert d.changed(np.full_like(frame, 250))


def test_image_mode_end_to_end(registry, tmp_path, frame):
    orch = make_orch(
        registry,
        [{"description": "store", "model_name": ["shoplifting-detection", "pose-anomaly-live"]}],
        tmp_path,
    )
    rep = orch.process_image("img", frame)
    assert [r.model for r in rep.results] == ["shoplifting-detection", "pose-anomaly-live"]
    assert rep.events[0].label == "SHOPLIFTING"
    assert rep.events[1].label in ("pose-anomaly-live:hit", "FALL_DETECTED")
    orch.close()


def test_passive_mode_orchestrator(registry, tmp_path, frame):
    from argus.config import OrchestratorSettings
    from argus.events import EventSink
    from argus.orchestrator import Orchestrator
    from argus.pool import AgentPool
    from argus.schemas import RouterDecision

    pool = AgentPool(registry, tmp_path, max_loaded=3, force_kind="mock")
    sink = EventSink(tmp_path / "events.jsonl", cooldown_s=10.0, echo=False)
    orch = Orchestrator(
        registry, router=None, pool=pool, sink=sink, settings=OrchestratorSettings()
    )

    s = orch.new_session("cam_passive")
    assert s.active == []

    d1 = RouterDecision(
        description="Junction",
        models=("accident-detection", "alpr-webcam"),
        raw='{"description": "Junction", "model_name": ["accident-detection", "alpr-webcam"]}',
    )
    orch.apply_decision(s, d1)
    assert s.active == ["accident-detection", "alpr-webcam"]
    assert set(orch.pool.loaded()) == {"accident-detection@cam_passive", "alpr-webcam"}

    # run_agents runs active agents without calling any router
    rep = orch.run_agents(s, frame, idx=0)
    assert rep.camera_id == "cam_passive"
    assert rep.active_models == ["accident-detection", "alpr-webcam"]
    assert len(rep.results) == 2
    assert rep.decision == d1

    # status snapshot
    st = orch.status()
    assert "pool" in st and "cameras" in st and "recent_events" in st
    assert "cam_passive" in st["cameras"]
    assert st["cameras"]["cam_passive"]["active_models"] == ["accident-detection", "alpr-webcam"]

    orch.close_session(s)
    assert s.active == []
    orch.close()


def test_decision_arrives_while_agents_are_running(registry, tmp_path, frame):
    import threading
    import time
    from argus.config import OrchestratorSettings
    from argus.events import EventSink
    from argus.orchestrator import Orchestrator
    from argus.pool import AgentPool
    from argus.schemas import RouterDecision

    pool = AgentPool(registry, tmp_path, max_loaded=3, force_kind="mock")
    sink = EventSink(tmp_path / "events.jsonl", cooldown_s=10.0, echo=False)
    orch = Orchestrator(
        registry, router=None, pool=pool, sink=sink, settings=OrchestratorSettings()
    )

    s = orch.new_session("cam_concurrent")
    d1 = RouterDecision("road", ("accident-detection", "alpr-webcam"))
    orch.apply_decision(s, d1)

    errors = []
    reports = []

    def run_agent_loop():
        try:
            for i in range(10):
                rep = orch.run_agents(s, frame, idx=i)
                reports.append(rep)
                time.sleep(0.005)
        except Exception as e:
            errors.append(e)

    def push_decisions():
        try:
            d2 = RouterDecision("store", ("shoplifting-detection",))
            orch.apply_decision(s, d2)
            time.sleep(0.01)
            d3 = RouterDecision("fire", ("fire-and-smoke-detection",))
            orch.apply_decision(s, d3)
        except Exception as e:
            errors.append(e)

    t1 = threading.Thread(target=run_agent_loop)
    t2 = threading.Thread(target=push_decisions)

    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert not errors, f"Concurrent execution caused errors: {errors}"
    assert len(reports) == 10
    orch.close_session(s)
    orch.close()
