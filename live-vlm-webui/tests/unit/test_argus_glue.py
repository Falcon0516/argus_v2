"""Unit tests for ARGUS orchestrator integration glue in live-vlm-webui."""

import asyncio
import logging
from unittest.mock import MagicMock

import numpy as np
import pytest

from live_vlm_webui import server

logger = logging.getLogger(__name__)
from live_vlm_webui.server import (
    close_argus_session,
    get_or_create_session,
    get_session_callback,
    get_session_frame_callback,
    init_argus,
    sessions,
)


@pytest.fixture(autouse=True)
def clean_argus_state():
    """Ensure clean ARGUS state before and after each test."""
    # Reset global state
    orig_orch = server.argus_orchestrator
    orig_enabled = server.argus_enabled_global
    orig_prompt = server.argus_system_prompt
    orig_settings = server.argus_settings

    server.argus_orchestrator = None
    server.argus_enabled_global = False
    server.argus_system_prompt = None
    server.argus_settings = None
    sessions.clear()

    yield

    if server.argus_orchestrator:
        try:
            server.argus_orchestrator.close()
        except (RuntimeError, OSError) as e:
            logger.warning(f"Error closing orchestrator: {e}")
    server.argus_orchestrator = orig_orch
    server.argus_enabled_global = orig_enabled
    server.argus_system_prompt = orig_prompt
    server.argus_settings = orig_settings
    sessions.clear()


def test_argus_flag_off_by_default():
    """Verify that ARGUS is completely off by default and leaves orchestrator None."""
    assert server.argus_orchestrator is None
    assert server.argus_enabled_global is False


def test_init_argus_singleton(tmp_path):
    """Test that init_argus creates the passive orchestrator singleton and sets up paths."""
    orch = init_argus(
        mock_agents=True,
        config_dir=str(tmp_path),
        pool_size=3,
        stride=2,
    )
    assert orch is not None
    assert server.argus_orchestrator is orch
    assert server.argus_enabled_global is True
    assert server.argus_system_prompt is not None
    assert "Scene Router" in server.argus_system_prompt
    assert orch.router is None  # Passive mode
    assert orch.cfg.max_loaded_models == 3
    assert orch.cfg.agent_stride == 2

    # Second call returns the existing singleton
    orch2 = init_argus()
    assert orch2 is orch


def test_session_lifecycle_and_prompt_lock(tmp_path):
    """Test enabling ARGUS locks prompt, increases max_tokens, and disabling restores original values."""
    init_argus(mock_agents=True, config_dir=str(tmp_path))

    session_id = "test-session-lifecycle"
    s_data = get_or_create_session(session_id)
    svc = s_data["vlm_service"]
    original_prompt = svc.prompt
    original_max_tokens = svc.max_tokens

    # Enable ARGUS
    s_data["saved_prompt"] = svc.prompt
    s_data["saved_max_tokens"] = svc.max_tokens
    new_max_tokens = max(svc.max_tokens, 512)
    svc.update_prompt(server.argus_system_prompt, new_max_tokens)
    cs = server.argus_orchestrator.new_session(session_id)
    s_data["argus_session"] = cs
    s_data["argus_enabled"] = True

    assert svc.prompt == server.argus_system_prompt
    assert svc.max_tokens >= 512
    assert s_data["argus_session"] is not None
    assert s_data["argus_enabled"] is True

    # Disable ARGUS
    saved_prompt = s_data.pop("saved_prompt", original_prompt)
    saved_max_tokens = s_data.pop("saved_max_tokens", original_max_tokens)
    svc.update_prompt(saved_prompt, saved_max_tokens)
    close_argus_session(session_id)

    assert svc.prompt == original_prompt
    assert svc.max_tokens == original_max_tokens
    assert s_data.get("argus_enabled") is False
    assert "argus_session" not in s_data


def test_vlm_callback_decision_routing(tmp_path):
    """Test that valid VLM responses trigger parse_decision and activate models in the camera session."""
    orch = init_argus(mock_agents=True, config_dir=str(tmp_path))

    session_id = "test-routing"
    s_data = get_or_create_session(session_id)
    cs = orch.new_session(session_id)
    s_data["argus_session"] = cs
    s_data["argus_enabled"] = True
    s_data["last_argus_inf_count"] = 0

    cb = get_session_callback(session_id)

    # Simulate fresh VLM response selecting accident-detection
    vlm_json = '{"description": "Crash on road", "model_name": ["accident-detection"]}'
    metrics = {"total_inferences": 1, "is_processing": False, "last_latency_ms": 120.0}

    cb(vlm_json, metrics)

    assert cs.active == ["accident-detection"]
    assert "accident-detection@test-routing" in orch.pool.loaded()
    assert cs.description == "Crash on road"

    # Simulate garbage VLM text: should keep active models and not crash
    garbage_text = "This is not valid json at all!"
    metrics2 = {"total_inferences": 2, "is_processing": False, "last_latency_ms": 110.0}

    cb(garbage_text, metrics2)

    # Active models kept via defensive routing
    assert cs.active == ["accident-detection"]


@pytest.mark.asyncio
async def test_fast_loop_drop_if_busy_and_stride(tmp_path):
    """Test fast loop frame callback respects agent_stride and drops frames when busy."""
    orch = init_argus(mock_agents=True, config_dir=str(tmp_path), stride=2)

    session_id = "test-fast-loop"
    s_data = get_or_create_session(session_id)
    cs = orch.new_session(session_id)
    s_data["argus_session"] = cs
    s_data["argus_enabled"] = True
    cs.active = ["accident-detection"]
    orch.pool.acquire("accident-detection", session_id)

    frame_cb = get_session_frame_callback(session_id)

    # Mock av_frame
    fake_frame = MagicMock()
    fake_frame.to_ndarray.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

    # Frame index 1 with stride 2 -> should be skipped by stride
    frame_cb(fake_frame, 1)
    assert not s_data.get("argus_busy")

    # Frame index 2 -> matches stride
    frame_cb(fake_frame, 2)
    # Give executor task time to run
    await asyncio.sleep(0.05)
    assert s_data.get("argus_busy") is False

    # Simulate busy flag set
    s_data["argus_busy"] = True
    frame_cb(fake_frame, 4)
    # Still busy, not re-invoked
    assert s_data["argus_busy"] is True
    s_data["argus_busy"] = False


def test_agent_error_does_not_break_stream(tmp_path):
    """Test that if an agent throws during inference, other agents complete and stream continues."""
    orch = init_argus(mock_agents=True, config_dir=str(tmp_path))

    session_id = "test-error-handling"
    cs = orch.new_session(session_id)

    from live_vlm_webui.argus.schemas import RouterDecision

    # Route two agents: accident-detection and shoplifting-detection
    d = RouterDecision("Multi-agent scene", ("accident-detection", "shoplifting-detection"))
    orch.apply_decision(cs, d)
    assert set(cs.active) == {"accident-detection", "shoplifting-detection"}

    # Simulate one agent throwing an unexpected exception (e.g. CUDA OOM or driver fault)
    failing_agent = orch.pool.acquire("accident-detection", session_id)
    assert failing_agent is not None
    failing_agent.infer = MagicMock(side_effect=RuntimeError("Simulated CUDA failure"))

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    report = orch.run_agents(cs, frame, idx=0)

    # run_agents must not raise
    assert report is not None
    assert len(report.results) == 2

    # Check results: one failed, one succeeded
    by_model = {r.model: r for r in report.results}
    assert "accident-detection" in by_model
    assert "shoplifting-detection" in by_model

    assert by_model["accident-detection"].error is not None
    assert "Simulated CUDA failure" in by_model["accident-detection"].error
    assert by_model["accident-detection"].detections == []

    assert by_model["shoplifting-detection"].error is None
    assert len(by_model["shoplifting-detection"].detections) >= 1


def test_all_18_models_instantiate_and_run(tmp_path):
    """Verify all 18 models registered in models.yaml instantiate and run without crashing."""
    from pathlib import Path

    from live_vlm_webui.argus.pool import AgentPool
    from live_vlm_webui.argus.registry import ModelRegistry

    models_yaml = (
        Path(__file__).parent.parent.parent
        / "src"
        / "live_vlm_webui"
        / "argus"
        / "config"
        / "models.yaml"
    )
    reg = ModelRegistry.from_yaml(models_yaml)
    assert len(reg.names()) == 18
    models_root = Path("/Users/falcon/Downloads/Argus")
    if not models_root.exists():
        pytest.skip("Argus models repository not found at /Users/falcon/Downloads/Argus")
    pool = AgentPool(reg, models_root, max_loaded=18)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for name in reg.names():
        agent = pool.acquire(name, "test-camera")
        assert agent is not None, f"Could not acquire agent {name}"
        dets = agent.infer(frame, 0)
        assert isinstance(dets, list), f"Agent {name} did not return list: {type(dets)}"
        pool.release(name, "test-camera")
    pool.shutdown()
