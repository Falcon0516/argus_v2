"""FastAPI Backend Server for ARGUS 6-Camera Live Demo (Section 7).

Exposes:
- GET    /api/cameras
- POST   /api/cameras
- DELETE /api/cameras/{camera_id}
- GET    /api/cameras/{camera_id}/snapshot.jpg
- GET    /api/cameras/{camera_id}/stream.mjpg
- GET    /api/events?limit=&camera=&kind=
- POST   /api/investigations
- GET    /api/investigations/{inv_id}
- POST   /api/investigations/{inv_id}/stop
- GET    /api/system
- WS     /ws/events
- WS     /ws/system  (1 Hz push)
- GET    /evidence/...
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .camera_worker import CameraWorker
from .edge_yolo import EdgeLayer
from .event_bus import EventBus, iso_now
from .memory_manager import MemoryManager
from .pool import AgentPool
from .registry import ModelRegistry
from .vlm.key_router import GroqVLMService

load_dotenv()
log = logging.getLogger("argus.api_server")

HERE = Path(__file__).resolve()
LIVE_VLM_ROOT = HERE.parents[3]
WORKSPACE_ROOT = LIVE_VLM_ROOT.parent
MODELS_YAML = HERE.parent / "config" / "models.yaml"

DEFAULT_CAMERA_PRESETS = [
    {"id": "cam1", "name": "Cam 1 · Main Entrance", "url": "mock://cam1"},
    {"id": "cam2", "name": "Cam 2 · East Roadway", "url": "mock://cam2"},
    {"id": "cam3", "name": "Cam 3 · Concourse North", "url": "mock://cam3"},
    {"id": "cam4", "name": "Cam 4 · Avenue Junction", "url": "mock://cam4"},
    {"id": "cam5", "name": "Cam 5 · Loading Bay", "url": "mock://cam5"},
    {"id": "cam6", "name": "Cam 6 · Perimeter Gate", "url": "mock://cam6"},
]


def _make_placeholder_jpeg(label: str = "CONNECTING...") -> bytes:
    img = np.full((360, 640, 3), (18, 20, 26), dtype=np.uint8)
    cv2.putText(
        img,
        label,
        (190, 185),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (140, 155, 175),
        2,
        cv2.LINE_AA,
    )
    _, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    return buf.tobytes()


_PLACEHOLDER_JPEG = _make_placeholder_jpeg()


class CameraCreateRequest(BaseModel):
    id: str | None = None
    name: str = Field(..., min_length=1, max_length=80)
    url: str | int


class InvestigationCreateRequest(BaseModel):
    query_text: str = ""
    images: list[str] = Field(default_factory=list)  # base64 data URLs or file paths


class ArgusRuntime:
    """Holds all singleton services and active CameraWorkers for the FastAPI lifespan."""

    def __init__(
        self,
        mock: bool | None = None,
        db_path: str | Path | None = None,
        evidence_dir: str | Path | None = None,
        auto_start_cameras: bool = True,
    ):
        self.mock = (
            mock
            if mock is not None
            else os.environ.get("MOCK", "0").strip().lower() in ("1", "true")
        )
        self.auto_start_cameras = auto_start_cameras
        self.started_at = time.time()

        self.registry = ModelRegistry.from_yaml(MODELS_YAML)
        self.memory_manager = MemoryManager(
            safety_margin_mb=int(os.environ.get("ARGUS_VRAM_SAFETY_MARGIN_MB", "900"))
        )
        models_root = Path(os.environ.get("ARGUS_MODELS_ROOT", str(WORKSPACE_ROOT / "Argus")))
        max_loaded = int(os.environ.get("ARGUS_MAX_LOADED_MODELS", "3"))

        self.pool = AgentPool(
            registry=self.registry,
            models_root=models_root,
            max_loaded=max_loaded,
            force_kind="mock" if self.mock else None,
            memory_manager=self.memory_manager,
        )
        self.vlm = GroqVLMService(mock=self.mock)
        self.edge_layer = EdgeLayer(mock=self.mock)
        self.event_bus = EventBus(db_path=db_path, evidence_dir=evidence_dir)
        EventBus.set_default(self.event_bus)

        # Optional LiveSearchEngine attached in Step 5
        self.search_engine: Any = None
        try:
            from .live_search import LiveSearchEngine

            self.search_engine = LiveSearchEngine(
                vlm=self.vlm,
                event_bus=self.event_bus,
                mock=self.mock,
            )
        except ImportError:
            self.search_engine = None

        self.cameras: dict[str, CameraWorker] = {}
        self._persist_cameras_path: Path | None = (
            (WORKSPACE_ROOT / "data" / "active_cameras.json")
            if (not self.mock and db_path is None)
            else None
        )
        self._proc = psutil.Process()

    async def start(self) -> None:
        if not self.auto_start_cameras:
            return
        initial = self._load_initial_camera_configs()
        for cfg in initial:
            await self.add_or_replace_camera(
                name=cfg["name"],
                url=cfg["url"],
                camera_id=cfg["id"],
                persist=False,
            )
        await EventBus.emit(
            {
                "camera_id": "system",
                "kind": "system",
                "type": "startup",
                "severity": "info",
                "confidence": 1.0,
                "description": (
                    f"ARGUS online ({'MOCK=1 simulation' if self.mock else 'LIVE mode'}) "
                    f"with {len(self.cameras)} cameras and {len(self.registry.specs())} registered models."
                ),
                "model": "system",
            }
        )

    async def stop(self) -> None:
        for cid in list(self.cameras):
            w = self.cameras.pop(cid, None)
            if w:
                await w.stop()
        if self.search_engine is not None and hasattr(self.search_engine, "close"):
            await self.search_engine.close()
        self.pool.shutdown()
        self.edge_layer.shutdown()
        await self.vlm.close()

    def _save_active_camera_configs(self) -> None:
        if self._persist_cameras_path is None:
            return
        try:
            self._persist_cameras_path.parent.mkdir(parents=True, exist_ok=True)
            payload = [
                {"id": w.camera_id, "name": w.name, "url": w.source}
                for w in self.cameras.values()
            ]
            tmp = self._persist_cameras_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(self._persist_cameras_path)
        except Exception as e:
            log.debug("Could not persist active_cameras.json: %s", e)

    def _load_initial_camera_configs(self) -> list[dict[str, Any]]:
        search_paths: list[Path] = [
            WORKSPACE_ROOT / "demo_data" / "cameras.json",
            WORKSPACE_ROOT / "cameras.json",
        ]
        if self._persist_cameras_path is not None:
            search_paths.insert(0, self._persist_cameras_path)

        for cfg_path in search_paths:
            if cfg_path.is_file():
                try:
                    items = json.loads(cfg_path.read_text(encoding="utf-8"))
                    if isinstance(items, list) and items:
                        return items
                except Exception as e:
                    log.warning("Could not parse %s: %s", cfg_path, e)

        configs: list[dict[str, Any]] = []
        for idx, preset in enumerate(DEFAULT_CAMERA_PRESETS, start=1):
            env_url = os.environ.get(f"CAM{idx}_URL", "").strip()
            env_name = os.environ.get(f"CAM{idx}_NAME", "").strip()
            url = preset["url"] if (self.mock and not env_url) else (env_url or preset["url"])
            configs.append(
                {
                    "id": preset["id"],
                    "name": env_name or preset["name"],
                    "url": url,
                }
            )
        return configs

    def get_camera(self, camera_id: str) -> CameraWorker | None:
        return self.cameras.get(camera_id) or self.cameras.get(camera_id.strip().lower())

    async def add_or_replace_camera(
        self,
        name: str,
        url: str | int,
        camera_id: str | None = None,
        persist: bool = True,
    ) -> CameraWorker:
        raw_id = (camera_id or "").strip()
        if not raw_id:
            chosen_id: str | None = None
            # In LIVE mode, automatically assign the first available mock:// standby slot (cam1..cam6)
            if not self.mock and not str(url).startswith("mock://"):
                for cid, existing in self.cameras.items():
                    if str(existing.source).startswith("mock://"):
                        chosen_id = cid
                        break
            if chosen_id is None:
                n = 1
                while f"cam{n}" in self.cameras:
                    n += 1
                chosen_id = f"cam{n}"
            camera_id = chosen_id
        else:
            # Normalize case-insensitively ("Cam1" / "CAM 1" -> "cam1") so slots replace cleanly
            cleaned = re.sub(r"[^a-zA-Z0-9_\-]", "", raw_id).lower()
            camera_id = cleaned or f"cam{len(self.cameras) + 1}"

        old = self.cameras.get(camera_id)
        if old is not None:
            await old.stop()

        search_hook = self.search_engine.on_camera_frame if self.search_engine else None
        cand_check = self.search_engine.has_candidate if self.search_engine else None

        worker = CameraWorker(
            camera_id=camera_id,
            name=name,
            source=url,
            registry=self.registry,
            pool=self.pool,
            vlm=self.vlm,
            edge_layer=self.edge_layer,
            event_bus=self.event_bus,
            mock=self.mock,
            search_hook=search_hook,
            candidate_check=cand_check,
        )
        self.cameras[camera_id] = worker
        worker.start()
        if persist:
            self._save_active_camera_configs()
        return worker

    async def remove_camera(self, camera_id: str) -> bool:
        key = camera_id if camera_id in self.cameras else camera_id.strip().lower()
        worker = self.cameras.pop(key, None)
        if worker is None:
            return False
        await worker.stop()
        self._save_active_camera_configs()
        return True

    def system_snapshot(self) -> dict[str, Any]:
        pool_st = self.pool.status()
        loaded_map: dict[str, list[str]] = pool_st["loaded"]
        loaded_base_names = {k.split("@", 1)[0] for k in loaded_map}

        all_specs = self.registry.specs()
        models_list = [
            {
                "name": s.name,
                "kind": s.kind,
                "severity": s.severity,
                "stateful": s.stateful,
                "loaded": s.name in loaded_base_names,
                "status": "loaded" if s.name in loaded_base_names else "ready",
            }
            for s in all_specs
        ]

        mem_info = self.memory_manager.get_memory_info()
        rss_mb = round(self._proc.memory_info().rss / (1024 * 1024), 1)
        vlm_st = self.vlm.stats()

        active_inv = None
        if self.search_engine is not None:
            active_inv = self.search_engine.active_summary()

        return {
            "ts": iso_now(),
            "uptime_s": round(time.time() - self.started_at, 1),
            "mock": self.mock,
            "fallback_active": vlm_st["fallback_active"],
            "fallback_reason": vlm_st["fallback_reason"],
            "active_model": vlm_st["active_model"],
            "cameras": [w.status_dict() for w in self.cameras.values()],
            "pool": {
                "max_loaded": pool_st["max_loaded"],
                "loaded_count": len(loaded_map),
                "loaded_keys": list(loaded_map.keys()),
                "loaded": loaded_map,
                "ready_count": len(all_specs),
                "spawned_total": pool_st["spawned_total"],
                "evicted_total": pool_st["evicted_total"],
                "models": models_list,
            },
            "memory": {
                "process_rss_mb": rss_mb,
                "total_mb": mem_info["total_mb"],
                "used_mb": mem_info["used_mb"],
                "free_mb": mem_info["free_mb"],
                "pressure": mem_info["pressure"],
                "device": mem_info["device"],
            },
            "vlm": vlm_st,
            "active_investigation": active_inv,
        }


def create_app(runtime: ArgusRuntime | None = None) -> FastAPI:
    rt = runtime or ArgusRuntime()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = rt
        await rt.start()
        try:
            yield
        finally:
            await rt.stop()

    app = FastAPI(
        title="Project ARGUS — 6-Camera Live Surveillance API",
        version="2.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:3001",
        ],
        allow_origin_regex=r"https?://(localhost|127\.0\.0\.1|192\.168\.\d+\.\d+)(:\d+)?",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    rt.event_bus.evidence_dir.mkdir(parents=True, exist_ok=True)
    app.mount(
        "/evidence",
        StaticFiles(directory=str(rt.event_bus.evidence_dir)),
        name="evidence",
    )

    # ------------------------------------------------------------------ Cameras
    @app.get("/api/cameras")
    async def list_cameras() -> dict[str, Any]:
        return {"cameras": [w.status_dict() for w in rt.cameras.values()]}

    @app.post("/api/cameras")
    async def add_camera(req: CameraCreateRequest) -> dict[str, Any]:
        worker = await rt.add_or_replace_camera(
            name=req.name.strip(),
            url=req.url,
            camera_id=req.id,
        )
        return {"status": "ok", "camera": worker.status_dict()}

    @app.delete("/api/cameras/{camera_id}")
    async def delete_camera(camera_id: str) -> dict[str, Any]:
        removed = await rt.remove_camera(camera_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' not found")
        return {"status": "deleted", "id": camera_id}

    @app.get("/api/cameras/{camera_id}/snapshot.jpg")
    async def camera_snapshot(camera_id: str) -> Response:
        worker = rt.get_camera(camera_id)
        if worker is None:
            raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' not found")
        jpg = worker.latest_jpeg() or _PLACEHOLDER_JPEG
        return Response(
            content=jpg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )

    @app.get("/api/cameras/{camera_id}/stream.mjpg")
    async def camera_mjpeg_stream(camera_id: str, request: Request) -> StreamingResponse:
        worker = rt.get_camera(camera_id)
        if worker is None:
            raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' not found")

        async def frame_generator():
            try:
                last_seq, first = worker.latest_jpeg_with_seq()
                first_bytes = first or _PLACEHOLDER_JPEG
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(first_bytes)).encode("ascii")
                    + b"\r\n\r\n"
                    + first_bytes
                    + b"\r\n"
                )
                while True:
                    if await request.is_disconnected():
                        break
                    if rt.get_camera(camera_id) is not worker:
                        break
                    seq, jpg = await worker.wait_next_jpeg_seq(last_seq, timeout=0.45)
                    if jpg and seq != last_seq:
                        last_seq = seq
                    else:
                        jpg = jpg or _PLACEHOLDER_JPEG
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpg)).encode("ascii")
                        + b"\r\n\r\n"
                        + jpg
                        + b"\r\n"
                    )
                    await asyncio.sleep(0.035)
            except asyncio.CancelledError:
                return

        return StreamingResponse(
            frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )

    # ------------------------------------------------------------------ Events
    @app.get("/api/events")
    async def get_events(
        limit: int = Query(100, ge=1, le=500),
        camera: str | None = Query(None),
        kind: str | None = Query(None),
    ) -> dict[str, Any]:
        events = await asyncio.to_thread(
            rt.event_bus.store.query_events,
            limit=limit,
            camera_id=camera or None,
            kind=kind or None,
        )
        return {"events": events, "count": len(events)}

    # ------------------------------------------------------------------ Investigations
    @app.post("/api/investigations")
    async def start_investigation(request: Request) -> dict[str, Any]:
        ctype = (request.headers.get("content-type") or "").lower()
        query_text = ""
        images: list[bytes | str] = []

        if "multipart/form-data" in ctype:
            form = await request.form()
            query_text = str(form.get("query_text") or "").strip()
            for key in ("images", "image", "files", "file"):
                for item in form.getlist(key):
                    if hasattr(item, "read"):
                        raw_bytes = await item.read()
                        if raw_bytes:
                            images.append(raw_bytes)
                    elif isinstance(item, str) and item.strip():
                        images.append(item.strip())
        else:
            body = await request.json()
            req_obj = InvestigationCreateRequest(**body)
            query_text = req_obj.query_text.strip()
            images = list(req_obj.images)

        if not query_text and not images:
            raise HTTPException(
                status_code=400, detail="Provide query_text and/or at least one reference image"
            )

        if rt.search_engine is not None:
            inv = await rt.search_engine.start_investigation(query_text=query_text, images=images)
            return inv

        # Pre-Step-5 minimal fallback record
        inv_id = str(uuid.uuid4())
        fallback_inv = {
            "id": inv_id,
            "created": iso_now(),
            "status": "active",
            "query_text": query_text,
            "parsed_targets": {"targets": [], "needs_face_match": bool(images)},
            "reference_images": [],
        }
        await asyncio.to_thread(rt.event_bus.store.save_investigation, fallback_inv)
        return fallback_inv

    @app.get("/api/investigations")
    async def list_investigations_endpoint() -> dict[str, Any]:
        if rt.search_engine is not None:
            return {"active": rt.search_engine.active_summary()}
        return {"active": None}

    @app.get("/api/investigations/{inv_id}")
    async def get_investigation(inv_id: str) -> dict[str, Any]:
        if rt.search_engine is not None:
            res = await rt.search_engine.get_investigation_details(inv_id)
            if res is None:
                raise HTTPException(status_code=404, detail="Investigation not found")
            return res

        inv = await asyncio.to_thread(rt.event_bus.store.get_investigation, inv_id)
        if inv is None:
            raise HTTPException(status_code=404, detail="Investigation not found")
        matches = await asyncio.to_thread(
            rt.event_bus.store.query_events, 200, None, None, inv_id
        )
        identities = await asyncio.to_thread(rt.event_bus.store.list_identities, inv_id)
        return {**inv, "matches": matches, "identities": identities}

    @app.post("/api/investigations/{inv_id}/stop")
    async def stop_investigation(inv_id: str) -> dict[str, Any]:
        if rt.search_engine is not None:
            stopped = await rt.search_engine.stop_investigation(inv_id)
            if not stopped:
                raise HTTPException(status_code=404, detail="Investigation not found")
            return stopped

        inv = await asyncio.to_thread(rt.event_bus.store.get_investigation, inv_id)
        if inv is None:
            raise HTTPException(status_code=404, detail="Investigation not found")
        inv["status"] = "stopped"
        await asyncio.to_thread(rt.event_bus.store.save_investigation, inv)
        return inv

    # ------------------------------------------------------------------ System
    @app.get("/api/system")
    async def get_system() -> dict[str, Any]:
        return rt.system_snapshot()

    # ------------------------------------------------------------------ WebSockets
    @app.websocket("/ws/events")
    async def ws_events(ws: WebSocket) -> None:
        await ws.accept()
        queue = rt.event_bus.subscribe()
        try:
            while True:
                ev = await queue.get()
                await ws.send_json(ev)
        except (WebSocketDisconnect, asyncio.CancelledError):
            pass
        except Exception as e:
            log.debug("ws_events closed: %s", e)
        finally:
            rt.event_bus.unsubscribe(queue)

    @app.websocket("/ws/system")
    async def ws_system(ws: WebSocket) -> None:
        await ws.accept()
        try:
            while True:
                await ws.send_json(rt.system_snapshot())
                await asyncio.sleep(1.0)
        except (WebSocketDisconnect, asyncio.CancelledError):
            pass
        except Exception as e:
            log.debug("ws_system closed: %s", e)

    @app.websocket("/ws/cameras/{camera_id}")
    async def ws_camera_frames(ws: WebSocket, camera_id: str) -> None:
        """Zero-deadlock binary JPEG WebSocket stream (bypasses browser 6-socket HTTP/1.1 limit)."""
        await ws.accept()
        try:
            last_seq = -1
            while True:
                worker = rt.get_camera(camera_id)
                if worker is None:
                    await ws.close(code=1008)
                    return
                seq, jpg = await worker.wait_next_jpeg_seq(last_seq, timeout=0.6)
                if jpg and seq != last_seq:
                    last_seq = seq
                    await ws.send_bytes(jpg)
                elif last_seq == -1:
                    await ws.send_bytes(jpg or _PLACEHOLDER_JPEG)
                    last_seq = seq
                await asyncio.sleep(0.03)
        except (WebSocketDisconnect, asyncio.CancelledError):
            pass
        except Exception as e:
            log.debug("ws_camera_frames[%s] closed: %s", camera_id, e)

    @app.websocket("/ws/ingest/{camera_id}")
    async def ws_ingest_camera(ws: WebSocket, camera_id: str) -> None:
        """Accept live binary JPEG or base64 frames pushed from a mobile/browser WebSocket camera."""
        await ws.accept()
        worker = rt.get_camera(camera_id)
        if worker is None:
            worker = await rt.add_or_replace_camera(
                name=f"WS Live ({camera_id})",
                url=f"push://{camera_id}",
                camera_id=camera_id,
            )
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                raw: bytes | None = msg.get("bytes")
                if raw is None and msg.get("text"):
                    txt = str(msg["text"]).strip()
                    if txt.startswith("data:image") and "," in txt:
                        txt = txt.split(",", 1)[1]
                    if len(txt) > 64:
                        try:
                            raw = base64.b64decode(txt)
                        except Exception:
                            raw = None
                if raw:
                    arr = np.frombuffer(raw, dtype=np.uint8)
                    img = await asyncio.to_thread(cv2.imdecode, arr, cv2.IMREAD_COLOR)
                    if img is not None:
                        worker.grabber.push_external_frame(img)
        except (WebSocketDisconnect, asyncio.CancelledError):
            pass
        except Exception as e:
            log.debug("ws_ingest_camera[%s] closed: %s", camera_id, e)

    return app


_default_app: FastAPI | None = None


def __getattr__(name: str) -> Any:
    global _default_app
    if name == "app":
        if _default_app is None:
            _default_app = create_app()
        return _default_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(
        "live_vlm_webui.argus.api_server:create_app",
        factory=True,
        host="0.0.0.0",
        port=port,
        reload=False,
        log_level="info",
    )
