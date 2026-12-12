"""Step 2 & EventBus verification tests: HTTP IP camera MJPEG ingestion, Edge YOLOv8n, 6-camera pool sharing, Stage-2 verify, and 8GB RAM check."""

from __future__ import annotations

import asyncio
import http.server
import socketserver
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import pytest

from live_vlm_webui.argus.camera_worker import CameraWorker, LatestFrameGrabber
from live_vlm_webui.argus.edge_yolo import EdgeLayer
from live_vlm_webui.argus.event_bus import EventBus
from live_vlm_webui.argus.pool import AgentPool
from live_vlm_webui.argus.registry import ModelRegistry
from live_vlm_webui.argus.vlm.key_router import GroqVLMService

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
MODELS_YAML = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "live_vlm_webui"
    / "argus"
    / "config"
    / "models.yaml"
)


def test_http_ip_camera_mjpeg_stream_ingestion():
    """Verify HTTP IP Webcam multipart MJPEG stream + root HTML /video auto-discovery."""
    sample = np.full((480, 640, 3), (40, 90, 180), dtype=np.uint8)
    _, jpg = cv2.imencode(".jpg", sample, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    jpg_bytes = jpg.tobytes()

    class IPWebcamHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(b"<html><body>Android IP Webcam UI</body></html>")
                return
            if self.path == "/video":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    for _ in range(15):
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")
                        self.wfile.write(jpg_bytes)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                        time.sleep(0.03)
                except BrokenPipeError:
                    pass

    class ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True

    with ThreadedTCPServer(("127.0.0.1", 0), IPWebcamHandler) as srv:
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        # Pass bare root URL (without /video) to test automatic /video discovery + MJPEG decoding!
        grabber = LatestFrameGrabber("ipcam_test", "Phone IP Cam", f"http://127.0.0.1:{port}")
        grabber.start()
        try:
            deadline = time.time() + 3.0
            while time.time() < deadline:
                seq, _, frame = grabber.latest()
                if seq >= 3 and frame is not None:
                    break
                time.sleep(0.05)
            seq, _, frame = grabber.latest()
            assert seq >= 3
            assert frame is not None
            assert frame.shape[1] <= 640
            assert grabber.connected is True
        finally:
            grabber.stop()
            srv.shutdown()


@pytest.mark.asyncio
async def test_real_edge_yolo_and_pool_8gb_ram_safety():
    """Verify real YOLOv8n edge inference + real weapon.pt / fire_smoke.pt / traffic adapters stay <= 3 loaded & low RAM."""
    registry = ModelRegistry.from_yaml(MODELS_YAML)
    models_root = WORKSPACE_ROOT / "Argus"
    pool = AgentPool(registry=registry, models_root=models_root, max_loaded=3)
    edge = EdgeLayer(mock=False)

    target_img_path = models_root / "person-reid-search" / "target_person.jpg"
    img = cv2.imread(str(target_img_path))
    assert img is not None

    try:
        snap = await edge.analyze("cam1", img, 1)
        assert snap.person_count >= 1

        # Cycle through 5 real models across 6 cameras -> pool must never exceed 3 loaded!
        to_cycle = [
            ("realtime-weapon-detection", "cam6"),
            ("fire-and-smoke-detection", "cam5"),
            ("Smart-Traffic-Violation-Detection", "cam4"),
            ("Vehicle-Speed-Estimation-System", "cam2"),
            ("Crowd_Density_Estimator", "cam3"),
        ]
        for model_name, cam_id in to_cycle:
            ag = pool.acquire(model_name, cam_id)
            assert ag is not None, f"Failed loading {model_name}"
            pool.release(model_name, cam_id)
            assert len(pool.loaded()) <= 3

        rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        # Ensure total Python RSS stays safely below 1.2 GB on 8GB Mac
        assert rss_mb < 1200, f"RSS too high for 8GB Mac: {rss_mb:.0f} MB"
    finally:
        pool.shutdown()
        edge.shutdown()


@pytest.mark.asyncio
async def test_6_camera_workers_stage1_stage2_and_dedup(tmp_path: Path):
    """Run all 6 CameraWorkers concurrently in MOCK=1 mode, verifying FPS, pool<=3, Stage-2 verify, evidence, and 10s dedup."""
    registry = ModelRegistry.from_yaml(MODELS_YAML)
    pool = AgentPool(
        registry=registry,
        models_root=WORKSPACE_ROOT / "Argus",
        max_loaded=3,
        force_kind="mock",
    )
    vlm = GroqVLMService(mock=True)
    edge = EdgeLayer(mock=True)
    bus = EventBus(
        db_path=tmp_path / "events.db",
        evidence_dir=tmp_path / "evidence",
        dedup_window_s=10.0,
    )

    workers = [
        CameraWorker(
            camera_id=f"cam{i}",
            name=f"Zone {i}",
            source=f"mock://cam{i}",
            registry=registry,
            pool=pool,
            vlm=vlm,
            edge_layer=edge,
            event_bus=bus,
            mock=True,
        )
        for i in range(1, 7)
    ]
    # Trigger immediate mock threat on cam5 and cam6 for fast test
    workers[4]._mock_threat_next_ts = time.monotonic() + 0.3
    workers[5]._mock_threat_next_ts = time.monotonic() + 0.3

    for w in workers:
        w.start()

    try:
        await asyncio.sleep(1.8)
        for w in workers:
            st = w.status_dict()
            assert st["connected"] is True
            assert st["fps"] > 5.0
            assert w.latest_jpeg() is not None

        assert len(pool.loaded()) <= 3
        events = bus.store.query_events(limit=20)
        assert len(events) >= 1
        ev0 = events[0]
        assert ev0["kind"] in ("threat", "suppressed")
        assert ev0["evidence"]["frame"].startswith("/evidence/")
        assert (tmp_path / ev0["evidence"]["frame"].lstrip("/")).is_file()

        # Verify 10s deduplication merges identical (camera_id, kind, type)
        first = await bus.publish(
            {
                "camera_id": "cam_dedup_test",
                "kind": "threat",
                "type": "weapon",
                "severity": "critical",
                "confidence": 0.91,
                "description": "Handgun detected",
                "model": "realtime-weapon-detection",
            }
        )
        dup = await bus.publish(
            {
                "camera_id": "cam_dedup_test",
                "kind": "threat",
                "type": "weapon",
                "severity": "critical",
                "confidence": 0.93,
                "description": "Handgun detected again",
                "model": "realtime-weapon-detection",
            }
        )
        assert first is not None
        assert dup is None
        merged = bus.store.query_events(camera_id="cam_dedup_test")
        assert len(merged) == 1
        assert merged[0]["count"] == 2
    finally:
        for w in workers:
            await w.stop()
        pool.shutdown()
        edge.shutdown()
        await vlm.close()


def test_websocket_phone_camera_and_html_ws_autodiscovery():
    """Verify phone HTML page containing new WebSocket(...) auto-discovers WS endpoint & streams frames."""
    from websockets.sync.server import serve as ws_serve

    sample = np.full((360, 640, 3), (80, 180, 40), dtype=np.uint8)
    _, jpg = cv2.imencode(".jpg", sample, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    jpg_bytes = jpg.tobytes()

    def ws_handler(conn):
        try:
            for _ in range(12):
                conn.send(jpg_bytes)
                time.sleep(0.025)
        except Exception:
            pass

    ws_server = ws_serve(ws_handler, "127.0.0.1", 0)
    ws_port = ws_server.socket.getsockname()[1]
    ws_thread = threading.Thread(target=ws_server.serve_forever, daemon=True)
    ws_thread.start()

    class HTMLWithWSHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path == "/":
                html = (
                    f"<html><body><script>"
                    f"const s = new WebSocket('ws://127.0.0.1:{ws_port}/ws');"
                    f"</script></body></html>"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(html)
                return
            self.send_response(404)
            self.end_headers()

    class ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True

    with ThreadedTCPServer(("127.0.0.1", 0), HTMLWithWSHandler) as http_srv:
        http_port = http_srv.server_address[1]
        http_thread = threading.Thread(target=http_srv.serve_forever, daemon=True)
        http_thread.start()

        grabber = LatestFrameGrabber("ws_phone", "WS Phone Cam", f"http://127.0.0.1:{http_port}")
        grabber.start()
        try:
            deadline = time.time() + 4.0
            while time.time() < deadline:
                seq, _, frame = grabber.latest()
                if seq >= 3 and frame is not None:
                    break
                time.sleep(0.05)
            seq, _, frame = grabber.latest()
            assert seq >= 3
            assert frame is not None
            assert grabber._resolved_url == f"ws://127.0.0.1:{ws_port}/ws"
        finally:
            grabber.stop()
            http_srv.shutdown()
            ws_server.shutdown()
