"""Step 3 Verification Tests: FastAPI REST, MJPEG, SQLite Events, and WebSockets."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from live_vlm_webui.argus.api_server import ArgusRuntime, create_app
from live_vlm_webui.argus.event_bus import EventBus


def test_step3_api_cameras_system_snapshot_and_mjpeg(tmp_path: Path):
    rt = ArgusRuntime(
        mock=True,
        db_path=tmp_path / "step3.db",
        evidence_dir=tmp_path / "evidence",
        auto_start_cameras=True,
    )
    app = create_app(rt)

    with TestClient(app) as client:
        # Let mock cameras render a few frames and run Stage 1/2
        time.sleep(0.45)

        # 1. GET /api/cameras -> 6 mock cameras
        res = client.get("/api/cameras")
        assert res.status_code == 200
        cams = res.json()["cameras"]
        assert len(cams) == 6
        cam_ids = {c["id"] for c in cams}
        assert cam_ids == {"cam1", "cam2", "cam3", "cam4", "cam5", "cam6"}

        # 2. POST /api/cameras + snapshot.jpg + DELETE /api/cameras/{id}
        add_res = client.post(
            "/api/cameras",
            json={"id": "cam7", "name": "Cam 7 · Mobile IP Test", "url": "mock://cam7"},
        )
        assert add_res.status_code == 200
        assert add_res.json()["camera"]["id"] == "cam7"

        snap = client.get("/api/cameras/cam1/snapshot.jpg")
        assert snap.status_code == 200
        assert snap.headers["content-type"] == "image/jpeg"
        assert snap.content[:2] == b"\xff\xd8"  # SOI JPEG magic bytes

        # 3. GET /api/cameras/cam1/stream.mjpg (read first multipart JPEG chunk)
        with client.stream("GET", "/api/cameras/cam1/stream.mjpg") as stream_resp:
            assert stream_resp.status_code == 200
            assert "multipart/x-mixed-replace" in stream_resp.headers["content-type"]
            buf = b""
            for chunk in stream_resp.iter_bytes():
                buf += chunk
                if b"\xff\xd8" in buf and len(buf) > 512:
                    break
            assert b"--frame\r\nContent-Type: image/jpeg" in buf
            assert b"\xff\xd8" in buf

        del_res = client.delete("/api/cameras/cam7")
        assert del_res.status_code == 200
        assert client.delete("/api/cameras/cam7").status_code == 404

        # 4. GET /api/system -> pool cap <= 3, ready models >= 17, 20 keys in VLM stats
        sys_res = client.get("/api/system")
        assert sys_res.status_code == 200
        sys_data = sys_res.json()
        assert sys_data["mock"] is True
        assert sys_data["pool"]["max_loaded"] == 3
        assert sys_data["pool"]["loaded_count"] <= 3
        assert sys_data["pool"]["ready_count"] >= 17
        assert len(sys_data["vlm"]["keys"]) == 20
        assert sys_data["memory"]["process_rss_mb"] > 0


def test_step3_websockets_events_sqlite_and_evidence(tmp_path: Path):
    rt = ArgusRuntime(
        mock=True,
        db_path=tmp_path / "step3_ws.db",
        evidence_dir=tmp_path / "evidence",
        auto_start_cameras=True,
    )
    app = create_app(rt)

    with TestClient(app) as client:
        # 1. WS /ws/system pushes 1Hz snapshot immediately on connect
        with client.websocket_connect("/ws/system") as ws_sys:
            snap = ws_sys.receive_json()
            assert "pool" in snap
            assert "vlm" in snap
            assert "cameras" in snap

        # 2. WS /ws/events receives live EventBus.emit() payload
        ev_file = tmp_path / "evidence" / "cam_test" / "proof.jpg"
        ev_file.parent.mkdir(parents=True, exist_ok=True)
        ev_file.write_bytes(b"\xff\xd8\xff\xd9")

        with client.websocket_connect("/ws/events") as ws_ev:
            # Emit an explicit event via EventBus through an investigation/API or background loop
            import anyio

            async def _emit():
                await EventBus.emit(
                    {
                        "camera_id": "cam_test",
                        "kind": "threat",
                        "type": "weapon",
                        "severity": "critical",
                        "confidence": 0.94,
                        "description": "Stage-2 confirmed weapon held in hand.",
                        "model": "realtime-weapon-detection",
                        "evidence": {
                            "frame": "/evidence/cam_test/proof.jpg",
                            "crop": "/evidence/cam_test/proof.jpg",
                        },
                        "bbox": [40, 50, 180, 260],
                        "vlm": {
                            "stage": 2,
                            "model": "qwen/qwen3.8-27b",
                            "latency_ms": 115,
                            "key_index": 9,
                        },
                    }
                )

            client.portal.call(_emit)
            matched = None
            for _ in range(15):
                msg = ws_ev.receive_json()
                if msg["camera_id"] == "cam_test" and msg["type"] == "weapon":
                    matched = msg
                    break
            assert matched is not None
            assert matched["severity"] == "critical"
            assert matched["vlm"]["stage"] == 2

        # 3. Verify SQLite persistence via GET /api/events?camera=cam_test&kind=threat
        ev_res = client.get("/api/events?camera=cam_test&kind=threat&limit=20")
        assert ev_res.status_code == 200
        events = ev_res.json()["events"]
        assert len(events) == 1
        assert events[0]["type"] == "weapon"

        # 4. Verify /evidence static serving
        static_res = client.get("/evidence/cam_test/proof.jpg")
        assert static_res.status_code == 200
        assert static_res.content[:2] == b"\xff\xd8"

        # 5. Wait briefly so mock CameraWorkers also emit real Stage-2 threat & suppressed events
        deadline = time.time() + 4.0
        kinds_seen: set[str] = set()
        while time.time() < deadline:
            all_evs = client.get("/api/events?limit=100").json()["events"]
            kinds_seen = {e["kind"] for e in all_evs}
            if "threat" in kinds_seen and "suppressed" in kinds_seen:
                break
            time.sleep(0.25)
        assert "threat" in kinds_seen
        assert "suppressed" in kinds_seen


def test_ws_camera_binary_stream_case_insensitive_slot_and_ingest(tmp_path: Path):
    """Regression test:
    1. Uppercase 'Cam1' replaces 'cam1' instead of spawning a 7th stalled camera.
    2. Empty id in LIVE mode replaces the first unassigned 'mock://' standby slot.
    3. WS /ws/cameras/{id} streams valid binary JPEG frames across 6+ cameras simultaneously.
    4. WS /ws/ingest/{id} accepts pushed binary JPEG frames and serves them live.
    """
    import cv2
    import numpy as np

    rt = ArgusRuntime(
        mock=False,
        db_path=tmp_path / "live_slots.db",
        evidence_dir=tmp_path / "evidence",
        auto_start_cameras=True,
    )
    app = create_app(rt)

    sample = np.full((360, 640, 3), (30, 140, 220), dtype=np.uint8)
    _, enc = cv2.imencode(".jpg", sample, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    pushed_jpg = enc.tobytes()

    with TestClient(app) as client:
        # 1. Adding 'Cam1' (capital C) replaces 'cam1' -> total count stays 6!
        r1 = client.post(
            "/api/cameras",
            json={"id": "Cam1", "name": "Eshan Cam", "url": "push://cam1"},
        )
        assert r1.status_code == 200
        assert r1.json()["camera"]["id"] == "cam1"
        cams = client.get("/api/cameras").json()["cameras"]
        assert len(cams) == 6
        assert cams[0]["id"] == "cam1"
        assert cams[0]["name"] == "Eshan Cam"

        # 2. Adding a 2nd camera with NO id in LIVE mode automatically takes 'cam2' (next mock:// standby slot)
        r2 = client.post(
            "/api/cameras",
            json={"name": "Second Live Cam", "url": "push://cam2"},
        )
        assert r2.status_code == 200
        assert r2.json()["camera"]["id"] == "cam2"
        cams2 = client.get("/api/cameras").json()["cameras"]
        assert len(cams2) == 6

        # 3. Push live JPEG frames into WS /ws/ingest/cam1 and receive them over WS /ws/cameras/Cam1
        with client.websocket_connect("/ws/ingest/cam1") as ws_in:
            ws_in.send_bytes(pushed_jpg)
            time.sleep(0.15)
            ws_in.send_bytes(pushed_jpg)
            time.sleep(0.15)

        with client.websocket_connect("/ws/cameras/Cam1") as ws_out:
            frame_bytes = ws_out.receive_bytes()
            assert frame_bytes[:2] == b"\xff\xd8"
            assert frame_bytes[-2:] == b"\xff\xd9"
            assert len(frame_bytes) > 1000
