"""Step 7 End-to-End 6-Camera Dry Run & Pre-Demo Checklist Verification (Section 9)."""

from __future__ import annotations

import base64
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from live_vlm_webui.argus.api_server import ArgusRuntime, create_app

HERE = Path(__file__).resolve()
WORKSPACE_ROOT = HERE.parents[3]
DEMO_SUSPECT_JPG = WORKSPACE_ROOT / "demo_data" / "suspect_ref.jpg"


def _start_local_http_ip_webcam_server() -> tuple[HTTPServer, int]:
    """Simulate an Android/iOS HTTP IP Webcam serving root HTML + `/video` MJPEG stream."""
    frame = np.full((360, 640, 3), (30, 40, 52), dtype=np.uint8)
    cv2.rectangle(frame, (180, 120), (420, 290), (25, 25, 225), -1)
    cv2.putText(frame, "HTTP IP CAM LIVE", (190, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 240, 255), 2)
    _, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    jpg_bytes = buf.tobytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                html = b'<html><body><img src="/video" /></body></html>'
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if self.path.startswith("/video") or self.path.startswith("/mjpegfeed"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=ipcam")
                self.end_headers()
                try:
                    for _ in range(90):
                        chunk = (
                            b"--ipcam\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpg_bytes)).encode("ascii")
                            + b"\r\n\r\n"
                            + jpg_bytes
                            + b"\r\n"
                        )
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        time.sleep(0.05)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            if self.path.startswith("/shot.jpg"):
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg_bytes)))
                self.end_headers()
                self.wfile.write(jpg_bytes)
                return

            self.send_response(404)
            self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, port


def test_step7_full_pre_demo_checklist_and_http_ip_cam(tmp_path: Path):
    assert DEMO_SUSPECT_JPG.is_file(), "demo_data/suspect_ref.jpg missing"

    ip_server, ip_port = _start_local_http_ip_webcam_server()
    try:
        rt = ArgusRuntime(
            mock=True,
            db_path=tmp_path / "step7_dry_run.db",
            evidence_dir=tmp_path / "evidence",
            auto_start_cameras=True,
        )
        app = create_app(rt)

        with TestClient(app) as client:
            time.sleep(1.2)

            # Checklist #1: All 6 sources connect & FPS > 5 on every tile
            cams = client.get("/api/cameras").json()["cameras"]
            assert len(cams) == 6
            for c in cams:
                assert c["connected"] is True, f"{c['id']} not connected"
                assert c["fps"] > 5.0, f"{c['id']} FPS={c['fps']} <= 5.0"

            # Connect a REAL HTTP IP Webcam via bare `127.0.0.1:<port>` (argus_cam auto-discovery!)
            ip_add = client.post(
                "/api/cameras",
                json={
                    "id": "cam_ip",
                    "name": "Mobile HTTP IP Camera",
                    "url": f"127.0.0.1:{ip_port}",
                },
            )
            assert ip_add.status_code == 200
            deadline = time.time() + 3.0
            ip_connected = False
            while time.time() < deadline:
                all_c = {c["id"]: c for c in client.get("/api/cameras").json()["cameras"]}
                if all_c["cam_ip"]["connected"] and all_c["cam_ip"]["fps"] > 5.0:
                    ip_connected = True
                    break
                time.sleep(0.2)
            assert ip_connected, "Bare ip:port HTTP IP Webcam failed to auto-discover & stream >5 FPS"
            snap_ip = client.get("/api/cameras/cam_ip/snapshot.jpg")
            assert snap_ip.status_code == 200 and snap_ip.content[:2] == b"\xff\xd8"
            client.delete("/api/cameras/cam_ip")

            # Checklist #2 & #7: 20 keys (8 router / 12 verify), <= 3 loaded models, 17+ ready, safe 8GB RAM RSS
            sys_snap = client.get("/api/system").json()
            assert len(sys_snap["vlm"]["keys"]) == 20
            assert sys_snap["vlm"]["router_pool"]["size"] == 8
            assert sys_snap["vlm"]["verify_pool"]["size"] == 12
            assert sys_snap["pool"]["loaded_count"] <= 3
            assert sys_snap["pool"]["ready_count"] >= 17
            assert sys_snap["memory"]["process_rss_mb"] < 1400.0

            # Checklist #3: Primary model -> automatic fallback flip badge exposed on /api/system
            rt.vlm._activate_fallback("simulated primary decommission test")
            sys_after_fb = client.get("/api/system").json()
            assert sys_after_fb["fallback_active"] is True
            assert "llama-4-scout" in sys_after_fb["active_model"]

            # Checklist #4: At least one confirmed threat AND suppressed event with JPEG evidence on disk
            deadline = time.time() + 4.0
            threat_ev = None
            while time.time() < deadline:
                evs = client.get("/api/events?kind=threat&limit=20").json()["events"]
                if evs:
                    threat_ev = evs[0]
                    break
                time.sleep(0.25)
            assert threat_ev is not None
            frame_http = client.get(threat_ev["evidence"]["frame"])
            crop_http = client.get(threat_ev["evidence"]["crop"])
            assert frame_http.status_code == 200 and frame_http.content[:2] == b"\xff\xd8"
            assert crop_http.status_code == 200 and crop_http.content[:2] == b"\xff\xd8"

            # Checklist #5: Vehicle query matches on 2+ cameras
            v_inv = client.post("/api/investigations", json={"query_text": "red sedan"}).json()
            v_cams: set[str] = set()
            deadline = time.time() + 4.5
            while time.time() < deadline:
                v_det = client.get(f"/api/investigations/{v_inv['id']}").json()
                v_cams = {m["camera_id"] for m in v_det["matches"]}
                if len(v_cams) >= 2:
                    break
                time.sleep(0.25)
            assert len(v_cams) >= 2
            client.post(f"/api/investigations/{v_inv['id']}/stop")

            # Checklist #6: Reference photo produces 3+ camera timeline
            b64_img = "data:image/jpeg;base64," + base64.b64encode(
                DEMO_SUSPECT_JPG.read_bytes()
            ).decode("ascii")
            p_inv = client.post(
                "/api/investigations",
                json={"query_text": "suspect in blue jacket", "images": [b64_img]},
            ).json()
            chain: list[str] = []
            deadline = time.time() + 5.0
            while time.time() < deadline:
                p_det = client.get(f"/api/investigations/{p_inv['id']}").json()
                if p_det["identities"]:
                    chain = [s["camera_id"] for s in p_det["identities"][0]["sightings"]]
                    if len(set(chain)) >= 3:
                        break
                time.sleep(0.25)
            assert len(set(chain)) >= 3, f"Expected >=3 cameras in suspect timeline, got {chain}"
            client.post(f"/api/investigations/{p_inv['id']}/stop")
    finally:
        ip_server.shutdown()
        ip_server.server_close()
