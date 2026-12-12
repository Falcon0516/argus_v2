"""Per-Camera Async Surveillance Pipeline (Section 2).

Supports 6+ simultaneous cameras on an 8GB RAM Mac:
1. Latest-frame threaded ingestion supporting HTTP IP Webcams (`http://.../video`, `/mjpegfeed`,
   `/shot.jpg`, HLS/MP4), RTSP (`rtsp://...` via PyAV/FFMPEG), local webcams (`0`/`1`),
   looped `.mp4` files, and `mock://` synthetic feeds — downscaled on capture to <= 640px width.
2. Always-on shared YOLOv8n edge layer every 2nd-3rd frame -> `person_count`, `vehicle_count`, boxes.
3. Stage-1 VLM gating (count delta | thumbnail scene diff | 20s heartbeat | active search candidate).
4. Stage-1 Router -> validates <= 3 model names against `models.yaml` + dynamic `verify` prompts.
5. `AgentPool` fast-loop execution (`max_loaded=3`, LRU, hysteresis via `merge_active`).
6. Stage-2 VLM verification -> `confirmed=true` emits `threat`, `confirmed=false` emits `suppressed`.
7. Evidence JPEGs (`evidence/{camera}/{ts}_{type}.jpg` & `_crop.jpg`) + `await EventBus.emit(event)`.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .demo_prompts import build_stage1_router_prompt, get_stage2_verify_prompt
from .edge_yolo import EdgeLayer, EdgeSnapshot, render_synthetic_mock_frame
from .event_bus import EventBus, crop_with_padding, save_evidence_jpegs
from .orchestrator import merge_active
from .pool import AgentPool
from .registry import ModelRegistry
from .scene import SceneChangeDetector
from .schemas import Detection, FrameContext
from .vlm.key_router import GroqVLMService

log = logging.getLogger("argus.camera_worker")

# Models dedicated to identity / search enrichment rather than standalone Stage-2 threat alerts
IDENTITY_ONLY_MODELS = frozenset(
    {
        "face-recognition-live",
        "person-reid-search",
        "person-tracking-live",
        "alpr-webcam",
    }
)

SHORT_TYPE_ALIASES: dict[str, str] = {
    "realtime-weapon-detection": "weapon",
    "fire-and-smoke-detection": "fire",
    "accident-detection": "accident",
    "Unattended-Baggage-Detection": "unattended_baggage",
    "shoplifting-detection": "shoplifting",
    "Smart-Traffic-Violation-Detection": "traffic_violation",
    "traffic-violation-live": "traffic_violation",
    "Vehicle-Speed-Estimation-System": "speeding",
    "Crowd_Density_Estimator": "crowd_density",
    "pose-anomaly-live": "pose_anomaly",
    "vandal-vision": "vandalism",
    "waste-dumping-detection": "waste_dumping",
    "pothole-damage-detection": "pothole",
    "EMERGENCY_VEHICLE_DETECTION": "emergency_vehicle",
}


def normalize_source(source: str | int) -> str | int:
    """Normalize webcam indices, bare IP:port strings, and file/stream URLs."""
    if isinstance(source, int):
        return source
    s = str(source).strip()
    if s.isdigit():
        return int(s)
    # Bare IP:port or hostname:port without scheme -> prepend http:// for IP Webcam convenience
    if re.match(r"^\d{1,3}(?:\.\d{1,3}){3}:\d+(?:/.*)?$", s):
        return f"http://{s}"
    return s


def downscale_frame(frame: np.ndarray, max_width: int = 640) -> np.ndarray:
    """Cap frame width at 640px right on capture to cut 1080p memory & CPU by 8x on 8GB Macs."""
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / float(w)
    return cv2.resize(
        frame,
        (max_width, max(1, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


class LatestFrameGrabber:
    """Background daemon thread keeping ONLY the newest frame from HTTP/WS/RTSP/Webcam/MP4/Mock."""

    def __init__(
        self,
        camera_id: str,
        name: str,
        source: str | int,
        max_width: int = 640,
        standby_only: bool = False,
    ):
        self.camera_id = camera_id
        self.name = name
        self.source = normalize_source(source)
        self.max_width = max_width
        self.standby_only = standby_only
        self._resolved_url: str | None = None
        self._resolved_fails: int = 0

        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._seq: int = 0
        self._ts: float = 0.0
        self.connected: bool = False
        self.last_error: str | None = None
        self._stopped = threading.Event()
        self._fps_times: deque[float] = deque(maxlen=40)
        self._thread = threading.Thread(
            target=self._run,
            name=f"grabber-{camera_id}",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stopped.set()
        self._thread.join(timeout=2.0)

    def latest(self) -> tuple[int, float, np.ndarray | None]:
        with self._lock:
            return self._seq, self._ts, self._frame

    @property
    def ingest_fps(self) -> float:
        with self._lock:
            if len(self._fps_times) < 2:
                return 0.0
            span = self._fps_times[-1] - self._fps_times[0]
            return round((len(self._fps_times) - 1) / span, 1) if span > 0 else 0.0

    def push_external_frame(self, frame: np.ndarray) -> None:
        """Accept externally pushed frames (e.g. from WS /ws/ingest/{camera_id})."""
        self._publish(frame)

    def _publish(self, frame: np.ndarray) -> None:
        small = downscale_frame(frame, self.max_width)
        now = time.monotonic()
        with self._lock:
            self._frame = small
            self._seq += 1
            self._ts = now
            self._fps_times.append(now)
            self.connected = True
            self.last_error = None

    def _run(self) -> None:
        src = self.source
        if isinstance(src, str) and src.startswith("mock://"):
            self._loop_mock()
            return
        if isinstance(src, str) and src.startswith("push://"):
            while not self._stopped.is_set():
                self._stopped.wait(0.25)
            return

        backoff = 0.5
        while not self._stopped.is_set():
            active_src = self._resolved_url or src
            try:
                if isinstance(active_src, str) and active_src.startswith(("ws://", "wss://")):
                    self._read_ws_stream(active_src)
                elif isinstance(active_src, str) and active_src.startswith(("http://", "https://")):
                    self._read_http_stream(active_src)
                elif isinstance(active_src, str) and active_src.startswith("rtsp://"):
                    self._read_rtsp_stream(active_src)
                elif isinstance(active_src, int):
                    self._read_opencv_webcam(active_src)
                else:
                    self._read_video_file_or_url(str(active_src))
                backoff = 0.5
                self._resolved_fails = 0
            except Exception as e:
                if self._resolved_url is not None:
                    self._resolved_fails += 1
                    if self._resolved_fails >= 2:
                        self._resolved_url = None
                        self._resolved_fails = 0
                with self._lock:
                    self.connected = False
                    self.last_error = str(e)
                log.warning(
                    "[%s] Stream '%s' disconnected (%s); retrying in %.1fs",
                    self.camera_id,
                    active_src,
                    e,
                    backoff,
                )
                self._stopped.wait(backoff)
                backoff = min(4.0, backoff * 1.7)

    def _loop_mock(self) -> None:
        seq = 0
        # Standby slots in LIVE mode tick at 1 FPS to save Mac CPU; MOCK=1 demo runs at 15 FPS
        interval = 1.0 if self.standby_only else (1.0 / 15.0)
        while not self._stopped.is_set():
            t0 = time.perf_counter()
            seq += 1
            frame = render_synthetic_mock_frame(self.camera_id, self.name, seq)
            self._publish(frame)
            elapsed = time.perf_counter() - t0
            if elapsed < interval:
                self._stopped.wait(interval - elapsed)

    # -- WebSocket Camera Stream (ws:// / wss:// binary JPEG/MJPEG or JSON base64 frames) --
    def _read_ws_stream(self, ws_url: str) -> None:
        from websockets.sync.client import connect as ws_connect

        log.info("[%s] Connecting to WebSocket camera stream: %s", self.camera_id, ws_url)
        with ws_connect(
            ws_url,
            open_timeout=5.0,
            close_timeout=1.0,
            max_size=4 * 1024 * 1024,
        ) as ws:
            while not self._stopped.is_set():
                msg = ws.recv(timeout=8.0)
                if isinstance(msg, (bytes, bytearray)):
                    raw = bytes(msg)
                    eoi = raw.rfind(b"\xff\xd9")
                    soi = raw.rfind(b"\xff\xd8", 0, eoi) if eoi != -1 else -1
                    payload = raw[soi : eoi + 2] if (soi != -1 and eoi != -1) else raw
                    arr = np.frombuffer(payload, dtype=np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if img is not None:
                        self._publish(img)
                elif isinstance(msg, str):
                    b64_str = self._extract_base64_image(msg)
                    if b64_str:
                        raw = base64.b64decode(b64_str)
                        arr = np.frombuffer(raw, dtype=np.uint8)
                        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if img is not None:
                            self._publish(img)

    @staticmethod
    def _extract_base64_image(text: str) -> str | None:
        s = text.strip()
        if s.startswith("{"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    for key in ("image", "frame", "data", "jpeg", "img"):
                        val = obj.get(key)
                        if isinstance(val, str) and len(val) > 64:
                            s = val.strip()
                            break
                    else:
                        return None
            except Exception:
                return None
        if s.startswith("data:image") and "," in s:
            s = s.split(",", 1)[1]
        return s if len(s) > 64 else None

    @staticmethod
    def _discover_candidates_from_html(base_url: str, html_text: str) -> tuple[list[str], list[str]]:
        """Extract HTTP MJPEG/snapshot and WebSocket stream endpoints from an IP camera's HTML page."""
        parsed = urllib.parse.urlparse(base_url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        ws_scheme = "wss" if parsed.scheme == "https" else "ws"
        ws_origin = f"{ws_scheme}://{parsed.netloc}"

        http_cands: list[str] = []
        ws_cands: list[str] = []

        # 1. Explicit ws:// or wss:// URLs in HTML/inline JS
        for m in re.findall(r"""wss?://[^\s"'<>]+""", html_text):
            if m not in ws_cands:
                ws_cands.append(m)

        # 2. new WebSocket("/path") or WebSocket('ws_path') patterns
        for m in re.findall(r"""WebSocket\s*\([^)]*?["']([^"']+)["']""", html_text):
            cand = m.strip()
            if cand.startswith(("ws://", "wss://")):
                ws_url = cand
            elif cand.startswith("/"):
                ws_url = f"{ws_origin}{cand}"
            else:
                ws_url = f"{ws_origin}/{cand.lstrip('./')}"
            if ws_url not in ws_cands:
                ws_cands.append(ws_url)

        # 3. <img>, <video>, <source> stream paths in HTML
        skip_exts = (".png", ".svg", ".ico", ".gif", ".css", ".js", ".woff", ".ttf")
        for m in re.findall(r"""<(?:img|video|source)\b[^>]*?\bsrc=["']([^"']+)["']""", html_text, re.I):
            cand = m.strip()
            if not cand or cand.startswith("data:") or cand.lower().split("?", 1)[0].endswith(skip_exts):
                continue
            full = urllib.parse.urljoin(base_url if base_url.endswith("/") else f"{base_url}/", cand)
            if full != base_url and full not in http_cands:
                http_cands.append(full)

        # 4. Standard iOS / Android IP camera endpoints (IP Camera Lite for iOS, Android IP Webcam, DroidCam)
        for suffix in (
            "/video",
            "/live",
            "/stream",
            "/mjpeg",
            "/videofeed",
            "/mjpegfeed",
            "/cam.mjpg",
            "/shot.jpg",
        ):
            full = f"{origin}{suffix}"
            if full != base_url and full not in http_cands:
                http_cands.append(full)

        if "websocket" in html_text.lower():
            for ws_suffix in ("/ws", "/video", "/stream", "/live", "/"):
                ws_url = f"{ws_origin}{ws_suffix}"
                if ws_url not in ws_cands:
                    ws_cands.append(ws_url)

        return http_cands, ws_cands

    def _probe_http_candidate(self, cand_url: str) -> bool:
        """Quick single-socket check (closed immediately) verifying cand_url serves video/images, not HTML."""
        req = urllib.request.Request(
            cand_url,
            headers={
                "User-Agent": "Mozilla/5.0 ARGUS-CameraWorker/2.0",
                "Accept": "multipart/x-mixed-replace,image/jpeg,*/*",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "text/html" in ctype:
                    return False
                if any(k in ctype for k in ("multipart", "mjpeg", "motion-jpeg", "image/jpeg", "image/jpg", "image/png", "video/")):
                    return True
                head = resp.read(4096)
                return b"\xff\xd8" in head
        except Exception:
            return False

    def _probe_ws_candidate(self, ws_url: str) -> bool:
        from websockets.sync.client import connect as ws_connect

        try:
            with ws_connect(ws_url, open_timeout=2.0, close_timeout=0.5, max_size=4 * 1024 * 1024):
                return True
        except Exception:
            return False

    def _consume_mjpeg_stream(self, resp: Any, initial_bytes: bytes = b"") -> None:
        buf = bytearray(initial_bytes)
        max_buf = 1536 * 1024  # 1.5 MB hard cap for 8GB RAM safety
        while not self._stopped.is_set():
            if initial_bytes:
                initial_bytes = b""
            else:
                chunk = resp.read(24576)
                if not chunk:
                    raise EOFError("HTTP MJPEG stream closed by camera")
                buf.extend(chunk)
                if len(buf) > max_buf:
                    del buf[: len(buf) - max_buf]

            # Find the MOST RECENT complete JPEG (\xff\xd8 ... \xff\xd9) and drop older ones!
            eoi = buf.rfind(b"\xff\xd9")
            if eoi != -1:
                soi = buf.rfind(b"\xff\xd8", 0, eoi)
                if soi != -1:
                    jpg_bytes = bytes(buf[soi : eoi + 2])
                    del buf[: eoi + 2]
                    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if img is not None:
                        self._publish(img)

    # -- HTTP IP Webcam (IP Camera Lite for iOS, Android IP Webcam, DroidCam, MJPEG, /shot.jpg, WS, HLS) --
    def _read_http_stream(self, url: str) -> None:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 ARGUS-CameraWorker/2.0",
                "Accept": "multipart/x-mixed-replace,image/jpeg,*/*",
            },
        )
        html_text: str | None = None

        with urllib.request.urlopen(req, timeout=8.0) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()

            if "text/html" in ctype:
                # Read HTML and CLOSE this socket before opening any stream socket (vital for iOS/Android apps!)
                html_text = resp.read(65536).decode("utf-8", errors="ignore")
            elif "image/jpeg" in ctype or "image/jpg" in ctype or "image/png" in ctype:
                # Case 2: Single JPEG snapshot endpoint (e.g. /shot.jpg) -> poll smoothly at ~12 FPS
                raw = resp.read(2 * 1024 * 1024)
                arr = np.frombuffer(raw, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is not None:
                    self._publish(img)
                while not self._stopped.is_set():
                    t0 = time.perf_counter()
                    with urllib.request.urlopen(req, timeout=4.0) as r2:
                        arr2 = np.frombuffer(r2.read(2 * 1024 * 1024), dtype=np.uint8)
                    img2 = cv2.imdecode(arr2, cv2.IMREAD_COLOR)
                    if img2 is not None:
                        self._publish(img2)
                    dt = time.perf_counter() - t0
                    if dt < 0.085:
                        self._stopped.wait(0.085 - dt)
                return
            elif "multipart" in ctype or "mjpeg" in ctype or "motion-jpeg" in ctype:
                # Case 3: Multipart MJPEG stream -> zero-lag latest-JPEG boundary scanner
                self._consume_mjpeg_stream(resp)
                return
            else:
                # Peek first chunk on the SAME socket in case phone sends raw MJPEG without multipart header
                first_chunk = resp.read(16384)
                if b"\xff\xd8" in first_chunk:
                    self._consume_mjpeg_stream(resp, initial_bytes=first_chunk)
                    return

        # Case 1 (handled after HTML socket is closed): auto-discover HTTP or WebSocket stream from HTML page!
        if html_text is not None:
            http_cands, ws_cands = self._discover_candidates_from_html(url, html_text)
            for cand in http_cands:
                if self._stopped.is_set():
                    return
                log.info("[%s] Auto-probing HTTP IP camera endpoint %s", self.camera_id, cand)
                if self._probe_http_candidate(cand):
                    self._resolved_url = cand
                    log.info("[%s] Discovered live HTTP stream endpoint: %s", self.camera_id, cand)
                    self._read_http_stream(cand)
                    return

            for ws_cand in ws_cands:
                if self._stopped.is_set():
                    return
                log.info("[%s] Auto-probing WebSocket camera endpoint %s", self.camera_id, ws_cand)
                if self._probe_ws_candidate(ws_cand):
                    self._resolved_url = ws_cand
                    log.info("[%s] Discovered live WebSocket stream endpoint: %s", self.camera_id, ws_cand)
                    self._read_ws_stream(ws_cand)
                    return

            raise RuntimeError(
                f"HTTP URL {url} returned HTML and no stream responded on /video, /live, /shot.jpg, or ws://"
            )

        # Case 4: HTTP HLS (.m3u8) / MP4 / H.264 stream -> delegate to PyAV / FFMPEG
        self._read_pyav_stream(url, is_rtsp=False)

    # -- RTSP (MediaMTX, IP CCTV) via PyAV (argus_cam proven path) + OpenCV FFMPEG fallback --
    def _read_rtsp_stream(self, url: str) -> None:
        try:
            self._read_pyav_stream(url, is_rtsp=True)
        except Exception as e:
            log.debug("[%s] PyAV RTSP failed (%s), falling back to OpenCV FFMPEG", self.camera_id, e)
            self._read_video_file_or_url(url, is_live_stream=True)

    def _read_pyav_stream(self, url: str, is_rtsp: bool = True) -> None:
        import av

        av.logging.set_level(av.logging.FATAL)
        opts = (
            {
                "rtsp_transport": "tcp",
                "fflags": "nobuffer",
                "flags": "low_delay",
                "max_delay": "500000",
                "stimeout": "5000000",
            }
            if is_rtsp
            else {}
        )
        container = av.open(url, options=opts, timeout=6.0)
        try:
            if not container.streams.video:
                raise RuntimeError(f"No video stream in {url}")
            vstream = container.streams.video[0]
            vstream.thread_type = "AUTO"
            for packet in container.demux(vstream):
                if self._stopped.is_set():
                    break
                for frame in packet.decode():
                    if self._stopped.is_set():
                        break
                    img = frame.to_ndarray(format="bgr24")
                    self._publish(img)
        finally:
            try:
                container.close()
            except Exception:
                pass

    def _read_opencv_webcam(self, index: int) -> None:
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Cannot open webcam index {index}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        try:
            while not self._stopped.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError(f"Webcam {index} frame read failed")
                self._publish(frame)
        finally:
            cap.release()

    def _read_video_file_or_url(self, src: str, is_live_stream: bool = False) -> None:
        is_file = (not is_live_stream) and Path(src).is_file()
        os.environ.setdefault(
            "OPENCV_FFMPEG_CAPTURE_OPTIONS",
            "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay",
        )
        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG) if is_live_stream else cv2.VideoCapture(src)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Cannot open video source: {src}")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps = cap.get(cv2.CAP_PROP_FPS)
        target_interval = (1.0 / fps) if (is_file and fps and 5.0 <= fps <= 60.0) else (1.0 / 20.0)

        try:
            while not self._stopped.is_set():
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok or frame is None:
                    if is_file:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            break
                    else:
                        raise RuntimeError(f"Stream ended: {src}")
                self._publish(frame)
                if is_file:
                    dt = time.perf_counter() - t0
                    if dt < target_interval:
                        self._stopped.wait(target_interval - dt)
        finally:
            cap.release()


@dataclass
class RecentOverlayBox:
    label: str
    color: tuple[int, int, int]
    bbox: tuple[float, float, float, float]
    expires_at: float


class CameraWorker:
    """Async per-camera orchestrator tying Edge YOLOv8n, Stage-1/2 VLM, AgentPool, and EventBus."""

    _agent_exec = ThreadPoolExecutor(max_workers=3, thread_name_prefix="argus-fast-agents")
    _slot_wait_ts: float = 0.0
    _PIN_LEASE_S: float = 5.0

    def __init__(
        self,
        camera_id: str,
        name: str,
        source: str | int,
        registry: ModelRegistry,
        pool: AgentPool,
        vlm: GroqVLMService,
        edge_layer: EdgeLayer,
        event_bus: EventBus,
        mock: bool | None = None,
        edge_stride: int = 2,
        heartbeat_s: float = 20.0,
        min_route_gap_s: float = 2.5,
        drop_after_misses: int = 2,
        search_hook: Callable[[str, np.ndarray, np.ndarray, EdgeSnapshot], Any] | None = None,
        candidate_check: Callable[[str, EdgeSnapshot], bool] | None = None,
    ):
        self.camera_id = camera_id
        self.name = name
        self.source = normalize_source(source)
        self.registry = registry
        self.pool = pool
        self.vlm = vlm
        self.edge_layer = edge_layer
        self.event_bus = event_bus
        self.mock = (
            mock
            if mock is not None
            else os.environ.get("MOCK", "0").strip().lower() in ("1", "true")
        )

        self.edge_stride = max(1, edge_stride)
        self.heartbeat_s = heartbeat_s
        self.min_route_gap_s = min_route_gap_s
        self.drop_after_misses = drop_after_misses
        self.search_hook = search_hook
        self.candidate_check = candidate_check

        effective_source = (
            f"mock://{camera_id}"
            if (self.mock and str(self.source).startswith("mock"))
            else self.source
        )
        is_standby = (not self.mock) and str(effective_source).startswith("mock://")
        self.grabber = LatestFrameGrabber(
            camera_id,
            name,
            effective_source,
            max_width=640,
            standby_only=is_standby,
        )
        self.scene_detector = SceneChangeDetector(threshold=0.18)
        self.stage1_prompt = build_stage1_router_prompt(registry)

        # Live state exposed to API / Dashboard
        self.person_count: int = 0
        self.vehicle_count: int = 0
        self.scene_description: str = ""
        self.active_models: list[str] = []
        self._misses: dict[str, int] = {}
        self._dynamic_verify: dict[str, str] = {}
        self.last_edge: EdgeSnapshot = EdgeSnapshot()

        self._routed_counts: tuple[int, int] | None = None
        self._last_route_ts: float = 0.0
        self._stage1_task: asyncio.Task[None] | None = None
        self._edge_busy: bool = False
        self._agents_busy: bool = False
        self._verify_inflight: set[str] = set()
        self._verify_cooldown_until: dict[str, float] = {}
        self._pinned_since: dict[str, float] = {}

        # Annotated MJPEG/WS broadcast buffer (~30 KB single bytes buffer for 8GB RAM efficiency)
        self._latest_jpeg: bytes | None = None
        self._jpeg_seq: int = 0
        self._latest_annotated: np.ndarray | None = None
        self._frame_event = asyncio.Event()
        self._overlay_boxes: list[RecentOverlayBox] = []
        self._proc_fps_times: deque[float] = deque(maxlen=40)

        self._task: asyncio.Task[None] | None = None
        self._running: bool = False
        cam_num = sum(ord(ch) for ch in camera_id) % 6
        self._mock_threat_next_ts: float = time.monotonic() + 0.8 + cam_num * 0.45

    def start(self) -> asyncio.Task[None]:
        self._running = True
        self.grabber.start()
        self._task = asyncio.create_task(self._loop(), name=f"worker-{self.camera_id}")
        return self._task

    async def stop(self) -> None:
        self._running = False
        if self._stage1_task and not self._stage1_task.done():
            self._stage1_task.cancel()
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        for m in set(self.active_models) | set(self._pinned_since):
            self.pool.release(m, self.camera_id)
        self._pinned_since.clear()
        self.active_models.clear()
        await asyncio.to_thread(self.grabber.stop)

    @property
    def fps(self) -> float:
        if len(self._proc_fps_times) >= 2:
            span = self._proc_fps_times[-1] - self._proc_fps_times[0]
            if span > 0:
                return round((len(self._proc_fps_times) - 1) / span, 1)
        return self.grabber.ingest_fps

    def latest_jpeg(self) -> bytes | None:
        return self._latest_jpeg

    def latest_jpeg_with_seq(self) -> tuple[int, bytes | None]:
        return self._jpeg_seq, self._latest_jpeg

    async def wait_next_jpeg(self, timeout: float = 1.0) -> bytes | None:
        _, jpg = await self.wait_next_jpeg_seq(self._jpeg_seq, timeout=timeout)
        return jpg

    async def wait_next_jpeg_seq(
        self, last_seq: int, timeout: float = 0.6
    ) -> tuple[int, bytes | None]:
        if self._jpeg_seq != last_seq and self._latest_jpeg is not None:
            return self._jpeg_seq, self._latest_jpeg
        try:
            await asyncio.wait_for(self._frame_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass
        return self._jpeg_seq, self._latest_jpeg

    def status_dict(self) -> dict[str, Any]:
        return {
            "id": self.camera_id,
            "name": self.name,
            "url": str(self.source),
            "connected": self.grabber.connected,
            "error": self.grabber.last_error,
            "fps": self.fps,
            "person_count": self.person_count,
            "vehicle_count": self.vehicle_count,
            "active_models": list(self.active_models),
            "description": self.scene_description,
        }

    # ------------------------------------------------------------------ main loop
    async def _loop(self) -> None:
        last_seq = -1
        step_idx = 0

        while self._running:
            seq, _, raw_frame = self.grabber.latest()
            if raw_frame is None or seq == last_seq:
                await asyncio.sleep(0.012)
                continue

            last_seq = seq
            step_idx += 1
            now = time.monotonic()
            self._proc_fps_times.append(now)

            # 1. Build annotated MJPEG frame IMMEDIATELY using latest cached edge/detector boxes (never blocked!)
            edge = self.last_edge
            annotated = self._draw_overlays(raw_frame, edge, now)
            ok, jpg_buf = await asyncio.to_thread(
                cv2.imencode, ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 72]
            )
            if ok:
                self._latest_annotated = annotated
                self._latest_jpeg = jpg_buf.tobytes()
                self._jpeg_seq += 1
                self._frame_event.set()
                self._frame_event.clear()

            # In LIVE mode (MOCK=0), keep unassigned mock:// slots on zero-cost standby until replaced
            if not self.mock and str(self.source).startswith("mock://"):
                if not self.scene_description:
                    self.scene_description = (
                        "Standby slot — click 'Add / Replace Camera' to connect live IP cam, webcam, or MP4."
                    )
                await asyncio.sleep(0.05)
                continue

            # 2. Dispatch Always-On Edge YOLOv8n + Gating + Search asynchronously (drop-if-busy)
            if not self._edge_busy and (step_idx == 1 or (step_idx % self.edge_stride == 0)):
                self._edge_busy = True
                asyncio.create_task(
                    self._run_edge_and_gating(raw_frame.copy(), annotated.copy(), step_idx)
                )

            # 3. Fast-Loop Specialist Detectors (drop-if-busy)
            if self.active_models and not self._agents_busy and (step_idx % self.edge_stride == 0):
                self._agents_busy = True
                asyncio.create_task(
                    self._run_fast_detectors(raw_frame.copy(), annotated.copy(), step_idx)
                )

            await asyncio.sleep(0.002)

    async def _run_edge_and_gating(
        self, raw_frame: np.ndarray, annotated_frame: np.ndarray, step_idx: int
    ) -> None:
        try:
            edge = await self.edge_layer.analyze(self.camera_id, raw_frame, step_idx)
            self.last_edge = edge
            self.person_count = edge.person_count
            self.vehicle_count = edge.vehicle_count

            if self.search_hook is not None:
                try:
                    self.search_hook(self.camera_id, raw_frame, annotated_frame, edge)
                except Exception as e:
                    log.debug("[%s] Search hook error: %s", self.camera_id, e)

            now = time.monotonic()
            if self._should_trigger_stage1(raw_frame, edge, now):
                self._last_route_ts = now
                self._routed_counts = (edge.person_count, edge.vehicle_count)
                self.scene_detector.mark_routed(raw_frame)
                self._stage1_task = asyncio.create_task(
                    self._run_stage1(raw_frame, edge.person_count, edge.vehicle_count)
                )
        except Exception as e:
            log.debug("[%s] Edge YOLO error: %s", self.camera_id, e)
        finally:
            self._edge_busy = False

    def _should_trigger_stage1(self, frame: np.ndarray, edge: EdgeSnapshot, now: float) -> bool:
        if self._stage1_task is not None and not self._stage1_task.done():
            return False
        if self._last_route_ts > 0 and (now - self._last_route_ts) < self.min_route_gap_s:
            return False

        # Trigger A: first frame or heartbeat expired (default 20s)
        if self._last_route_ts == 0.0 or (now - self._last_route_ts) >= self.heartbeat_s:
            return True
        # Trigger B: person or vehicle count changed
        if self._routed_counts != (edge.person_count, edge.vehicle_count):
            return True
        # Trigger C: thumbnail scene difference exceeded threshold
        if self.scene_detector.changed(frame):
            return True
        # Trigger D: active investigation candidate present on this camera
        if self.candidate_check is not None and self.candidate_check(self.camera_id, edge):
            if (now - self._last_route_ts) >= 6.0:
                return True
        return False

    async def _run_stage1(self, frame: np.ndarray, people: int, vehicles: int) -> None:
        res = await self.vlm.route_scene(
            camera_id=self.camera_id,
            frame_bgr=frame,
            prompt=self.stage1_prompt,
            edge_people=people,
            edge_vehicles=vehicles,
        )
        if not res.ok:
            log.warning("[%s] Stage-1 VLM error: %s", self.camera_id, res.error)
            return

        desc = str(res.data.get("description") or "").strip()
        if desc:
            self.scene_description = desc

        raw_names = res.data.get("model_name", [])
        if isinstance(raw_names, str):
            raw_names = [raw_names]
        if not isinstance(raw_names, list):
            raw_names = []

        valid_picks: list[str] = []
        for n in raw_names:
            if not isinstance(n, str) or n.strip().lower() in ("", "none"):
                continue
            canon = self.registry.canonicalize(n.strip())
            if canon is not None and canon not in valid_picks:
                valid_picks.append(canon)
            else:
                log.debug("[%s] Rejected unknown Stage-1 model '%s'", self.camera_id, n)

        raw_verify = res.data.get("verify")
        if isinstance(raw_verify, dict):
            for k, v in raw_verify.items():
                canon = self.registry.canonicalize(str(k).strip())
                if canon and isinstance(v, str) and v.strip():
                    self._dynamic_verify[canon] = v.strip()

        self.active_models = merge_active(
            self.active_models,
            self._misses,
            valid_picks[:3],
            drop_after=self.drop_after_misses,
            cap=3,
        )
        active_set = set(self.active_models)
        for old_m in list(self._pinned_since):
            if old_m not in active_set:
                self.pool.release(old_m, self.camera_id)
                self._pinned_since.pop(old_m, None)
        log.info(
            "[%s] Stage-1 (%.0fms, key#%d) -> picks=%s active=%s | %s",
            self.camera_id,
            res.latency_ms,
            res.key_index,
            valid_picks[:3],
            self.active_models,
            self.scene_description,
        )

    async def _run_fast_detectors(
        self, raw_frame: np.ndarray, annotated_frame: np.ndarray, frame_idx: int
    ) -> None:
        try:
            models_snapshot = [
                m for m in self.active_models if m not in IDENTITY_ONLY_MODELS
            ]
            if not models_snapshot:
                return

            if self.mock:
                await self._maybe_emit_mock_detection(models_snapshot, raw_frame, annotated_frame)
                return

            loop = asyncio.get_running_loop()
            ctx = FrameContext(
                camera_id=self.camera_id,
                frame_index=frame_idx,
                timestamp=time.time(),
                scene_description=self.scene_description,
            )

            for model_name in models_snapshot:
                spec = self.registry.get(model_name)
                if spec.kind == "stub":
                    continue

                dets = await loop.run_in_executor(
                    self._agent_exec,
                    self._acquire_infer_release,
                    model_name,
                    raw_frame,
                    ctx,
                )
                if not dets:
                    continue

                for det in dets:
                    if det.confidence < spec.min_confidence:
                        continue
                    if spec.alert_labels is not None and det.label not in spec.alert_labels:
                        continue

                    if det.bbox:
                        color = (30, 50, 245) if spec.severity == "critical" else (0, 180, 255)
                        self._overlay_boxes.append(
                            RecentOverlayBox(
                                label=f"{det.label} {det.confidence:.2f}",
                                color=color,
                                bbox=det.bbox,
                                expires_at=time.monotonic() + 2.5,
                            )
                        )

                    await self._schedule_stage2_verify(
                        model_name=model_name,
                        det=det,
                        raw_frame=raw_frame,
                        annotated_frame=annotated_frame,
                    )
        finally:
            self._agents_busy = False

    def _yield_expired_pins_if_needed(self, now: float) -> None:
        """Yield a slot after a 5s lease only when another camera is waiting for one of the 3 LRU slots."""
        if CameraWorker._slot_wait_ts <= 0 or (now - CameraWorker._slot_wait_ts) > 4.0:
            return
        for m, pinned_at in list(self._pinned_since.items()):
            if (now - pinned_at) >= self._PIN_LEASE_S:
                self.pool.release(m, self.camera_id)
                self._pinned_since.pop(m, None)
                CameraWorker._slot_wait_ts = 0.0
                break

    def _acquire_infer_release(
        self, model_name: str, frame: np.ndarray, ctx: FrameContext
    ) -> list[Detection]:
        """Run specialist inference with a 5s slot lease to preserve stateful trackers & avoid RAM thrashing."""
        now = time.monotonic()
        self._yield_expired_pins_if_needed(now)

        st = self.pool.status()
        loaded_map: dict[str, list[str]] = st["loaded"]
        pkey = self.pool.key(model_name, self.camera_id)
        if pkey not in loaded_map and len(loaded_map) >= st["max_loaded"]:
            has_unpinned = any(len(pins) == 0 for pins in loaded_map.values())
            if not has_unpinned:
                CameraWorker._slot_wait_ts = now
                return []

        agent = self.pool.acquire(model_name, self.camera_id)
        if agent is None:
            self._pinned_since.pop(model_name, None)
            return []
        self._pinned_since.setdefault(model_name, now)
        try:
            dets = agent.infer(frame, ctx)
            self.pool.touch(model_name, self.camera_id)
            return dets
        except Exception as e:
            log.warning("[%s] Detector %s error: %s", self.camera_id, model_name, e)
            return []

    async def _maybe_emit_mock_detection(
        self, models_snapshot: list[str], raw_frame: np.ndarray, annotated_frame: np.ndarray
    ) -> None:
        """In MOCK=1 mode, touch the pool slots and periodically trigger Stage-2 verify."""
        now = time.monotonic()
        loop = asyncio.get_running_loop()
        ctx = FrameContext(self.camera_id, 0, time.time(), self.scene_description)
        for m in models_snapshot:
            await loop.run_in_executor(self._agent_exec, self._acquire_infer_release, m, raw_frame, ctx)

        if now < self._mock_threat_next_ts:
            return
        self._mock_threat_next_ts = now + 9.0 + (sum(ord(c) for c in self.camera_id) % 5)

        chosen = models_snapshot[0]
        h, w = raw_frame.shape[:2]
        bbox = (w * 0.25, h * 0.28, w * 0.68, h * 0.84)
        label = SHORT_TYPE_ALIASES.get(chosen, chosen)
        det = Detection(label=label, confidence=0.87, bbox=bbox, attributes={"mock": True})
        self._overlay_boxes.append(
            RecentOverlayBox(f"{label} 0.87", (35, 55, 245), bbox, now + 3.0)
        )
        await self._schedule_stage2_verify(chosen, det, raw_frame, annotated_frame)

    async def _schedule_stage2_verify(
        self,
        model_name: str,
        det: Detection,
        raw_frame: np.ndarray,
        annotated_frame: np.ndarray,
    ) -> None:
        vkey = f"{self.camera_id}:{model_name}"
        now = time.monotonic()
        if vkey in self._verify_inflight or now < self._verify_cooldown_until.get(vkey, 0.0):
            return

        self._verify_inflight.add(vkey)
        self._verify_cooldown_until[vkey] = now + 6.0
        asyncio.create_task(
            self._execute_stage2_verify(vkey, model_name, det, raw_frame, annotated_frame)
        )

    async def _execute_stage2_verify(
        self,
        vkey: str,
        model_name: str,
        det: Detection,
        raw_frame: np.ndarray,
        annotated_frame: np.ndarray,
    ) -> None:
        try:
            spec = self.registry.get(model_name)
            prompt = get_stage2_verify_prompt(
                model_name=model_name,
                dynamic_verify=self._dynamic_verify,
                registry=self.registry,
                detection_label=det.label,
            )
            crop = crop_with_padding(raw_frame, det.bbox, pad_ratio=0.30)
            # If bbox is tiny (<3% of frame area), send full frame so VLM has scene context
            if det.bbox is not None:
                fh, fw = raw_frame.shape[:2]
                bw = max(1.0, det.bbox[2] - det.bbox[0])
                bh = max(1.0, det.bbox[3] - det.bbox[1])
                if (bw * bh) / float(max(1, fw * fh)) < 0.03:
                    crop = raw_frame

            vlm_res = await self.vlm.verify_crop(self.camera_id, crop, prompt)
            if not vlm_res.ok:
                log.warning("[%s] Stage-2 verify error (%s): %s", self.camera_id, model_name, vlm_res.error)
                return

            confirmed = bool(vlm_res.data.get("confirmed", False))
            reason = str(vlm_res.data.get("reason") or self.scene_description or det.label).strip()
            ev_type = SHORT_TYPE_ALIASES.get(model_name, det.label)

            # Draw highlighted detection box onto evidence frame copy
            ev_annotated = annotated_frame.copy()
            if det.bbox:
                x1, y1, x2, y2 = [int(v) for v in det.bbox]
                box_col = (30, 40, 245) if confirmed else (140, 150, 165)
                tag = f"{'CONFIRMED' if confirmed else 'SUPPRESSED'}: {ev_type} ({det.confidence:.2f})"
                cv2.rectangle(ev_annotated, (x1, y1), (x2, y2), box_col, 2)
                cv2.putText(
                    ev_annotated,
                    tag,
                    (max(6, x1), max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    box_col,
                    2,
                    cv2.LINE_AA,
                )

            evidence_paths = await asyncio.to_thread(
                save_evidence_jpegs,
                self.event_bus.evidence_dir,
                self.camera_id,
                ev_type if confirmed else f"suppressed_{ev_type}",
                ev_annotated,
                raw_frame,
                det.bbox,
            )

            event_payload = {
                "camera_id": self.camera_id,
                "kind": "threat" if confirmed else "suppressed",
                "type": ev_type,
                "severity": spec.severity if confirmed else "info",
                "confidence": det.confidence,
                "description": reason,
                "model": model_name,
                "evidence": evidence_paths,
                "bbox": list(det.bbox) if det.bbox else None,
                "investigation_id": None,
                "track_id": str(det.attributes.get("tracker_id")) if det.attributes.get("tracker_id") else None,
                "vlm": {
                    "stage": 2,
                    "model": vlm_res.model,
                    "latency_ms": vlm_res.latency_ms,
                    "key_index": vlm_res.key_index,
                },
            }
            await self.event_bus.publish(event_payload)
        finally:
            self._verify_inflight.discard(vkey)

    def _draw_overlays(self, frame: np.ndarray, edge: EdgeSnapshot, now: float) -> np.ndarray:
        canvas = frame.copy()
        for p in edge.persons:
            x1, y1, x2, y2 = [int(v) for v in p.bbox]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (120, 230, 90), 1)
        for v in edge.vehicles:
            x1, y1, x2, y2 = [int(val) for val in v.bbox]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (240, 190, 50), 1)

        self._overlay_boxes = [b for b in self._overlay_boxes if b.expires_at > now]
        for ob in self._overlay_boxes:
            x1, y1, x2, y2 = [int(val) for val in ob.bbox]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), ob.color, 2)
            cv2.putText(
                canvas,
                ob.label,
                (max(4, x1), max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                ob.color,
                2,
                cv2.LINE_AA,
            )
        return canvas
