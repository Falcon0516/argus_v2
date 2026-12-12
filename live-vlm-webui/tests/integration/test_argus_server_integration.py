"""Integration tests for ARGUS VLM-routed agent orchestrator in live-vlm-webui."""

import asyncio
import json
import logging
from unittest.mock import MagicMock

import numpy as np
from aiohttp.test_utils import AioHTTPTestCase

from live_vlm_webui import server

logger = logging.getLogger(__name__)
from live_vlm_webui.server import (
    create_app,
    get_session_callback,
    get_session_frame_callback,
    sessions,
)


class TestArgusServerIntegration(AioHTTPTestCase):
    """End-to-end integration test exercising ARGUS through WebSocket and HTTP endpoints."""

    async def get_application(self):
        """Create test application with ARGUS enabled and mock agents."""
        # Reset server globals
        server.argus_orchestrator = None
        server.argus_enabled_global = False
        server.argus_system_prompt = None
        server.argus_settings = None
        sessions.clear()

        app = await create_app(
            test_mode=True,
            enable_argus=True,
            argus_mock_agents=True,
            argus_pool_size=3,
            argus_stride=2,
        )
        return app

    async def asyncTearDown(self):
        if server.argus_orchestrator:
            try:
                server.argus_orchestrator.close()
            except (RuntimeError, OSError) as e:
                logger.warning(f"Error closing orchestrator in teardown: {e}")
        server.argus_orchestrator = None
        server.argus_enabled_global = False
        sessions.clear()
        await super().asyncTearDown()

    async def test_argus_end_to_end_flow(self):
        """Test full pipeline: WS connect -> enable ARGUS -> VLM decision -> spawn agent -> event -> disconnect."""
        session_id = "test-e2e-session"

        # 1. Check HTTP status endpoint before session connects
        status_resp = await self.client.get("/api/argus/status")
        assert status_resp.status == 200
        status_data = await status_resp.json()
        assert status_data["available"] is True
        assert status_data["enabled"] is True
        assert "pool" in status_data

        # 2. Connect WebSocket for session
        ws = await self.client.ws_connect(f"/ws?session_id={session_id}")

        # Receive initial status & server_config
        msg1 = await ws.receive_json()
        assert msg1["type"] == "status"

        msg2 = await ws.receive_json()
        assert msg2["type"] == "server_config"
        assert msg2.get("argus_available") is True
        assert msg2.get("argus_enabled") is False

        # Receive initial argus_status (available, but not enabled for this session yet)
        msg3 = await ws.receive_json()
        assert msg3["type"] == "argus_status"
        assert msg3["available"] is True
        assert msg3["enabled"] is False

        # 3. Enable ARGUS for this session over WebSocket
        await ws.send_json({"type": "set_argus", "enabled": True})

        status_msg = await ws.receive_json()
        assert status_msg["type"] == "argus_status"
        assert status_msg["enabled"] is True
        assert status_msg["locked"] is True
        assert "Scene Router" in status_msg["prompt"]

        prompt_msg = await ws.receive_json()
        assert prompt_msg["type"] == "prompt_updated"
        assert prompt_msg["locked"] is True

        # Verify session state
        s_data = sessions.get(session_id)
        assert s_data is not None
        assert s_data.get("argus_enabled") is True
        cs = s_data.get("argus_session")
        assert cs is not None
        assert cs.active == []

        # 4. Simulate VLM result callback: scene router selects accident-detection
        vlm_callback = get_session_callback(session_id)
        decision_json = json.dumps(
            {
                "description": "Multi-car collision on highway",
                "model_name": ["accident-detection"],
            }
        )
        vlm_callback(
            decision_json,
            {"total_inferences": 1, "is_processing": False, "last_latency_ms": 85.0},
        )

        # WebSocket should receive argus_decision, argus_pool, and vlm_response
        received_types = []
        for _ in range(3):
            msg = await ws.receive_json()
            received_types.append(msg.get("type"))
            if msg.get("type") == "argus_decision":
                assert msg["description"] == "Multi-car collision on highway"
                assert msg["models"] == ["accident-detection"]
            elif msg.get("type") == "argus_pool":
                assert msg["active"] == ["accident-detection"]
                assert "accident-detection@test-e2e-session" in msg["loaded"]

        assert "argus_decision" in received_types
        assert "argus_pool" in received_types
        assert "vlm_response" in received_types

        # Active models in CameraSession must now be accident-detection
        assert cs.active == ["accident-detection"]

        # 5. Fast loop: simulate raw frame arriving and running active agents
        frame_cb = get_session_frame_callback(session_id)
        assert frame_cb is not None

        fake_frame = MagicMock()
        fake_frame.to_ndarray.return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        # Trigger frame with index matching stride (e.g. 2)
        frame_cb(fake_frame, 2)

        # Should receive argus_event and argus_report
        event_or_report_msgs = []
        for _ in range(2):
            msg = await asyncio.wait_for(ws.receive_json(), timeout=2.0)
            event_or_report_msgs.append(msg.get("type"))

        assert "argus_report" in event_or_report_msgs or "argus_event" in event_or_report_msgs

        # 6. Test scene switch & hysteresis: router picks shoplifting-detection
        decision_switch = json.dumps(
            {
                "description": "Retail clothing store aisle",
                "model_name": ["shoplifting-detection"],
            }
        )
        vlm_callback(
            decision_switch,
            {"total_inferences": 2, "is_processing": False, "last_latency_ms": 90.0},
        )

        # Discard incoming messages
        for _ in range(3):
            await ws.receive_json()

        # Hysteresis: accident-detection lingers on 1st miss
        assert "shoplifting-detection" in cs.active
        assert "accident-detection" in cs.active

        # Second decision with only shoplifting: accident-detection drops
        decision_switch2 = json.dumps(
            {
                "description": "Retail clothing store aisle",
                "model_name": ["shoplifting-detection"],
            }
        )
        vlm_callback(
            decision_switch2,
            {"total_inferences": 3, "is_processing": False, "last_latency_ms": 92.0},
        )
        for _ in range(3):
            await ws.receive_json()

        # Old model dropped
        assert cs.active == ["shoplifting-detection"]

        # 7. Disconnect WebSocket and verify agents are cleanly released
        await ws.close()
        # Allow cleanup in finally block
        await asyncio.sleep(0.05)

        assert s_data.get("argus_enabled") is False
        assert "argus_session" not in s_data
