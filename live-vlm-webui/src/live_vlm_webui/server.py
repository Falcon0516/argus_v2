# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
WebRTC Live VLM WebUI Server
Main server that handles WebRTC connections and serves the web interface
"""

import asyncio
import ipaddress
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import uuid
from collections import defaultdict
from typing import Optional

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

import aiohttp
from aiohttp import web
from aiortc import (
    RTCConfiguration,
    RTCIceServer,
    RTCPeerConnection,
    RTCSessionDescription,
)
from aiortc.contrib.media import MediaRelay

from .gpu_monitor import create_monitor
from .rtsp_track import RTSPVideoTrack
from .video_processor import VideoProcessorTrack
from .vlm_service import VLMService

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Global objects
relay = MediaRelay()
pcs = set()
vlm_service = None  # Kept for backwards compat; default session uses sessions["default"]
websockets = set()  # Track active WebSocket connections (all)
gpu_monitor = None  # GPU monitoring instance
gpu_monitor_task = None  # Background task for GPU monitoring
rtsp_tracks = {}  # Track active RTSP streams {session_id: (rtsp_track, processor_track)}

# Multi-session state (0.4.0)
default_vlm_config = {}  # Set at startup; used to create new sessions
sessions = {}  # session_id -> {"vlm_service": VLMService}
session_websockets = defaultdict(set)  # session_id -> set of ws
ws_to_session = {}  # ws -> session_id

# ARGUS integration state (disabled by default)
server_loop: Optional[asyncio.AbstractEventLoop] = None
argus_enabled_global = False
argus_orchestrator = None
argus_system_prompt = None
argus_settings = None
argus_db = None
argus_media = None
argus_cache = None
argus_memory = None
argus_nlp_logger = None
argus_tracker = None
argus_investigation = None


def init_argus(
    mock_agents: bool = False,
    models_root: Optional[str] = None,
    pool_size: Optional[int] = None,
    stride: Optional[int] = None,
    config_dir: Optional[str] = None,
    loop: Optional[asyncio.AbstractEventLoop] = None,
):
    """Initialize ARGUS orchestrator singleton in passive mode."""
    global argus_orchestrator, argus_enabled_global, argus_system_prompt, argus_settings, server_loop
    global argus_db, argus_media, argus_cache, argus_memory, argus_nlp_logger, argus_tracker, argus_investigation
    if loop is not None:
        server_loop = loop
    else:
        try:
            server_loop = asyncio.get_running_loop()
        except RuntimeError:
            pass

    if argus_orchestrator is not None:
        return argus_orchestrator

    import shutil
    from pathlib import Path

    # Lazy imports from .argus so core startup doesn't import argus unless flag is on
    from .argus.app import build_orchestrator
    from .argus.config import Settings, load_settings
    from .argus.prompts import build_system_prompt
    from .argus.registry import ModelRegistry

    app_cfg_dir = Path(config_dir) if config_dir else get_app_config_dir()
    app_cfg_dir.mkdir(parents=True, exist_ok=True)

    bundled_models = Path(__file__).parent / "argus" / "config" / "models.yaml"
    bundled_settings = Path(__file__).parent / "argus" / "config" / "settings.yaml"

    models_yaml = app_cfg_dir / "models.yaml"
    if not models_yaml.exists() or (
        bundled_models.exists() and bundled_models.stat().st_mtime > models_yaml.stat().st_mtime
    ):
        if bundled_models.exists():
            shutil.copy(bundled_models, models_yaml)
        else:
            models_yaml = bundled_models

    settings_yaml = app_cfg_dir / "settings.yaml"
    if not settings_yaml.exists():
        if bundled_settings.exists():
            shutil.copy(bundled_settings, settings_yaml)

    if settings_yaml.exists():
        settings = load_settings(settings_yaml)
    else:
        settings = Settings()

    # Apply overrides
    settings.paths.registry = str(models_yaml)
    if models_root:
        settings.paths.models_root = str(models_root)
    elif (
        not Path(settings.paths.models_root).is_absolute()
        or not Path(settings.paths.models_root).exists()
    ):
        argus_clone = Path("/Users/falcon/Downloads/Argus")
        if argus_clone.exists() and (argus_clone / "realtime-weapon-detection").exists():
            settings.paths.models_root = str(argus_clone)
        else:
            default_models = app_cfg_dir / "models"
            default_models.mkdir(parents=True, exist_ok=True)
            settings.paths.models_root = str(default_models)

    if pool_size is not None and pool_size > 0:
        settings.orchestrator.max_loaded_models = pool_size
    if stride is not None and stride > 0:
        settings.orchestrator.agent_stride = stride

    logs_dir = app_cfg_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    settings.paths.events_log = str(logs_dir / "events.jsonl")

    # Wire event sink callback to asyncio event loop and NLP Logger
    def on_event(event):
        global server_loop, argus_nlp_logger
        target_loop = server_loop
        if target_loop is None or target_loop.is_closed():
            try:
                target_loop = asyncio.get_running_loop()
            except RuntimeError:
                target_loop = None
        if target_loop and target_loop.is_running():
            target_loop.call_soon_threadsafe(_dispatch_event, event)

        # Log event asynchronously via NLP Logger to SQLite FTS5 and Redis
        if argus_nlp_logger is not None:
            try:
                argus_nlp_logger.log_event_async(
                    camera_id=event.camera_id,
                    model=event.model,
                    label=event.label,
                    severity=event.severity,
                    confidence=event.confidence,
                    scene_description=event.scene_description,
                    attributes=event.attributes,
                )
            except Exception as nlp_err:
                logger.debug(f"NLP logger error: {nlp_err}")

    def _dispatch_event(event):
        msg = json.dumps({"type": "argus_event", "event": event.to_dict()})
        send_to_session(event.camera_id, msg)

    registry = ModelRegistry.from_yaml(settings.resolve(settings.paths.registry))
    argus_system_prompt = build_system_prompt(
        registry, max_models=settings.orchestrator.max_models_per_frame
    )

    argus_orchestrator = build_orchestrator(
        settings,
        mock_agents=mock_agents,
        echo_events=False,
        passive=True,
    )
    argus_orchestrator.sink.callbacks.append(on_event)

    # Initialize surveillance intelligence subsystems
    from .argus.investigation import InvestigationEngine
    from .argus.memory_manager import MemoryManager
    from .argus.nlp_logger import NLPLogger
    from .argus.storage import CacheManager, MediaManager, SurveillanceDB
    from .argus.tracker_cross_cam import CrossCameraTracker

    argus_db = SurveillanceDB()
    argus_media = MediaManager()
    argus_cache = CacheManager()
    argus_memory = MemoryManager()
    argus_nlp_logger = NLPLogger(db=argus_db, media_manager=argus_media, cache_manager=argus_cache)
    argus_tracker = CrossCameraTracker(
        db=argus_db, media_manager=argus_media, cache_manager=argus_cache
    )
    argus_investigation = InvestigationEngine(
        db=argus_db, tracker=argus_tracker, media_manager=argus_media
    )

    argus_settings = settings
    argus_enabled_global = True
    logger.info(
        "ARGUS orchestrator initialized in passive mode (pool_size=%d, stride=%d)",
        settings.orchestrator.max_loaded_models,
        settings.orchestrator.agent_stride,
    )
    return argus_orchestrator


def close_argus_session(session_id: str):
    """Release pinned agents and remove CameraSession when session ends or ARGUS is disabled."""
    session = sessions.get(session_id)
    if session:
        cs = session.pop("argus_session", None)
        if cs and argus_orchestrator:
            try:
                argus_orchestrator.close_session(cs)
                logger.info(f"[{session_id}] Closed ARGUS CameraSession and released agents")
            except Exception as e:
                logger.error(f"[{session_id}] Error closing ARGUS CameraSession: {e}")
        session["argus_enabled"] = False
        session["argus_busy"] = False


def get_session_frame_callback(session_id: str):
    """Callback invoked by VideoProcessorTrack for every incoming raw video frame."""

    def frame_callback(av_frame, frame_idx: int):
        if not argus_enabled_global or argus_orchestrator is None:
            return
        session = sessions.get(session_id)
        if not session or not session.get("argus_enabled"):
            return
        cs = session.get("argus_session")
        if not cs:
            return

        with cs.lock:
            active = list(cs.active)
        if not active:
            return

        stride = argus_orchestrator.cfg.agent_stride
        if frame_idx % stride != 0:
            return

        # Drop-if-busy: if previous inference for this session is still executing, skip frame
        if session.get("argus_busy"):
            return

        session["argus_busy"] = True

        try:
            bgr_frame = av_frame.to_ndarray(format="bgr24")
        except Exception as e:
            session["argus_busy"] = False
            logger.error(f"[{session_id}] Error converting frame for ARGUS: {e}")
            return

        global server_loop
        try:
            current_loop = asyncio.get_running_loop()
            server_loop = current_loop
        except RuntimeError:
            session["argus_busy"] = False
            return

        def do_run():
            try:
                return argus_orchestrator.run_agents(cs, bgr_frame, idx=frame_idx)
            except Exception as e:
                logger.error(f"[{session_id}] Error during agent run: {e}")
                return None

        async def run_async():
            try:
                report = await current_loop.run_in_executor(None, do_run)
                if report:
                    dets_summary = []
                    for res in report.results:
                        if res.error:
                            err_msg = {
                                "type": "argus_error",
                                "model": res.model,
                                "error": res.error,
                            }
                            send_to_session(session_id, json.dumps(err_msg))
                        for d in res.detections:
                            dets_summary.append(
                                {
                                    "model": res.model,
                                    "label": d.label,
                                    "confidence": d.confidence,
                                    "bbox": list(d.bbox) if d.bbox else None,
                                    "attributes": d.attributes,
                                }
                            )
                            # Cross-camera tracking and suspect correlation
                            if argus_tracker is not None:
                                try:
                                    etype = "person"
                                    lbl_lower = d.label.lower()
                                    if (
                                        "vehicle" in res.model.lower()
                                        or "car" in lbl_lower
                                        or "plate" in lbl_lower
                                    ):
                                        etype = "vehicle"
                                    elif "face" in res.model.lower() or "face" in lbl_lower:
                                        etype = "face"
                                    elif "baggage" in res.model.lower() or "bag" in lbl_lower:
                                        etype = "baggage"

                                    track_res = argus_tracker.process_detection(
                                        camera_id=session_id,
                                        entity_type=etype,
                                        label=d.label,
                                        confidence=d.confidence,
                                        bbox=d.bbox,
                                        frame=bgr_frame,
                                        attributes=d.attributes,
                                    )
                                    if track_res.get("suspect_alert"):
                                        alert_msg = {
                                            "type": "argus_suspect_alert",
                                            "alert": track_res["suspect_alert"],
                                        }
                                        send_to_session(session_id, json.dumps(alert_msg))
                                except Exception as track_err:
                                    logger.debug(f"Tracking error: {track_err}")
                    report_msg = {
                        "type": "argus_report",
                        "camera_id": session_id,
                        "frame_index": frame_idx,
                        "active_models": report.active_models,
                        "detections": dets_summary,
                    }
                    send_to_session(session_id, json.dumps(report_msg))
            except Exception as ex:
                logger.error(f"[{session_id}] Error in run_async for ARGUS: {ex}")
            finally:
                session["argus_busy"] = False

        asyncio.create_task(run_async())

    return frame_callback


def get_or_create_session(session_id: str):
    """Get or create per-session state (VLM service). Thread-safe for aiohttp."""
    if session_id not in sessions:
        cfg = default_vlm_config
        sessions[session_id] = {
            "vlm_service": VLMService(
                model=cfg.get("model", "meta/llama-3.2-11b-vision-instruct"),
                api_base=cfg.get("api_base", "http://localhost:8000/v1"),
                api_key=cfg.get("api_key", "EMPTY"),
                prompt=cfg.get("prompt", "Describe what you see in this image in one sentence."),
                reasoning_effort=cfg.get("reasoning_effort"),
                max_tokens=cfg.get("max_tokens", 512),
            ),
            "show_request_payload": False,
            "show_response_payload": False,
        }
        logger.info(f"Created new session: {session_id}")
    return sessions[session_id]


def send_to_session(session_id: str, message: str):
    """Send a message only to WebSocket clients in this session."""
    global server_loop
    for ws in list(session_websockets.get(session_id, set())):
        try:
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(ws.send_str(message))
            except RuntimeError:
                target_loop = server_loop
                if target_loop and target_loop.is_running():
                    target_loop.call_soon_threadsafe(
                        lambda w=ws, m=message: target_loop.create_task(w.send_str(m))
                    )
                else:
                    logger.warning(f"No running event loop to send message to session {session_id}")
        except Exception as e:
            logger.error(f"Error sending to session {session_id}: {e}")


def get_session_callback(session_id: str):
    """Return a text_callback that sends VLM results only to this session."""

    def callback(text: str, metrics: dict):
        out = {"type": "vlm_response", "text": text, "metrics": metrics}
        session = sessions.get(session_id)
        if session and session.get("vlm_service"):
            svc = session["vlm_service"]
            if session.get("show_request_payload"):
                payload = svc.get_last_request_payload()
                if payload is not None:
                    out["request_payload"] = payload
            if session.get("show_response_payload"):
                payload = svc.get_last_response_payload()
                if payload is not None:
                    try:
                        out["response_payload"] = json.loads(json.dumps(payload, default=str))
                    except (TypeError, ValueError):
                        out["response_payload"] = payload

        # ARGUS scene routing integration
        if session and session.get("argus_enabled") and argus_orchestrator:
            total_inf = metrics.get("total_inferences", 0)
            cs = session.get("argus_session")
            if (
                cs
                and total_inf != session.get("last_argus_inf_count")
                and not metrics.get("is_processing", False)
            ):
                session["last_argus_inf_count"] = total_inf
                from .argus.router import parse_decision

                latency = metrics.get("last_latency_ms", 0.0)
                decision = parse_decision(
                    text,
                    argus_orchestrator.registry,
                    max_models=argus_orchestrator.cfg.max_models_per_frame,
                    latency_ms=latency,
                )
                argus_orchestrator.apply_decision(cs, decision)

                dec_msg = {
                    "type": "argus_decision",
                    "description": decision.description,
                    "models": list(decision.models),
                    "invalid": list(decision.invalid),
                    "error": decision.error,
                    "latency_ms": decision.latency_ms,
                    "raw": decision.raw,
                }
                send_to_session(session_id, json.dumps(dec_msg))

                pool_msg = {
                    "type": "argus_pool",
                    "active": list(cs.active),
                    "loaded": argus_orchestrator.pool.loaded(),
                    "status": argus_orchestrator.pool.status(),
                }
                send_to_session(session_id, json.dumps(pool_msg))

        send_to_session(session_id, json.dumps(out))

    return callback


def is_port_available(port, host="0.0.0.0"):
    """Check if a port is available for binding"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((host, port))
        sock.close()
        return True
    except OSError:
        return False


def find_process_using_port(port):
    """Find what process is using a port (Linux/Unix only)"""
    try:
        # Try lsof first (more reliable)
        result = subprocess.run(
            ["lsof", "-i", f":{port}", "-t"], capture_output=True, text=True, timeout=2
        )
        if result.returncode == 0 and result.stdout.strip():
            pid = result.stdout.strip().split()[0]
            # Get process name
            name_result = subprocess.run(
                ["ps", "-p", pid, "-o", "comm="], capture_output=True, text=True, timeout=2
            )
            if name_result.returncode == 0:
                return f"PID {pid} ({name_result.stdout.strip()})"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        # lsof not available, try netstat
        try:
            result = subprocess.run(
                ["netstat", "-tulpn"], capture_output=True, text=True, timeout=2
            )
            for line in result.stdout.split("\n"):
                if f":{port}" in line and "LISTEN" in line:
                    parts = line.split()
                    if len(parts) >= 7:
                        return parts[-1]  # PID/Program name
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
    return "unknown process"


def find_available_port(start_port=8080, max_attempts=10):
    """Find next available port starting from start_port"""
    for port in range(start_port, start_port + max_attempts):
        if is_port_available(port):
            return port
    return None


def is_loopback_host(host):
    """Return True when a server host value is limited to localhost."""
    normalized = (host or "").strip().lower().strip("[]")
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


async def detect_local_service_and_model():
    """
    Auto-detect available local VLM services and select a model
    Returns: (api_base, model_name) or (None, None) if no service found
    """
    services = [
        ("http://localhost:11434/v1", "Ollama"),
        ("http://localhost:8000/v1", "vLLM"),
        ("http://localhost:30000/v1", "SGLang"),
    ]

    for api_base, service_name in services:
        try:
            # Try to connect to the service
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=2)) as session:
                async with session.get(f"{api_base}/models") as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        models = data.get("data", [])
                        if models:
                            # Prefer vision models
                            vision_keywords = ["vision", "llava", "llama-3.2", "gemini"]
                            for model in models:
                                model_id = model.get("id", "")
                                if any(keyword in model_id.lower() for keyword in vision_keywords):
                                    logger.info(f"✅ Auto-detected {service_name} at {api_base}")
                                    logger.info(f"   Selected model: {model_id}")
                                    return (api_base, model_id)

                            # If no vision model found, use the first one
                            model_id = models[0].get("id", "")
                            logger.info(f"✅ Auto-detected {service_name} at {api_base}")
                            logger.info(
                                f"   Selected model: {model_id} (vision model preferred but not found)"
                            )
                            return (api_base, model_id)
        except Exception as e:
            logger.debug(f"Service {service_name} not available at {api_base}: {e}")
            continue

    return (None, None)


async def index(request):
    """Serve the main HTML page"""
    content = open(os.path.join(os.path.dirname(__file__), "static", "index.html"), "r").read()
    return web.Response(content_type="text/html", text=content)


async def models(request):
    """Return available models from the VLM API"""
    try:
        # Check if custom API base and key are provided in query params
        api_base = request.rel_url.query.get("api_base")
        api_key = request.rel_url.query.get("api_key")

        if api_base:
            # Query models from the provided API endpoint
            from openai import AsyncOpenAI

            temp_client = AsyncOpenAI(base_url=api_base, api_key=api_key if api_key else "EMPTY")
            models_response = await temp_client.models.list()
            models_list = [
                {"id": model.id, "name": model.id, "current": False}
                for model in models_response.data
            ]
            return web.Response(
                content_type="application/json", text=json.dumps({"models": models_list})
            )
        else:
            # Use default session's VLM service (backwards compat when no api_base in query)
            default_svc = get_or_create_session("default")["vlm_service"]
            models_response = await default_svc.client.models.list()
            models_list = [
                {"id": model.id, "name": model.id, "current": model.id == default_svc.model}
                for model in models_response.data
            ]
            return web.Response(
                content_type="application/json", text=json.dumps({"models": models_list})
            )
    except Exception as e:
        logger.error(f"Error fetching models: {e}")
        # Return current model as fallback
        if sessions.get("default"):
            default_svc = sessions["default"]["vlm_service"]
            return web.Response(
                content_type="application/json",
                text=json.dumps(
                    {
                        "models": [
                            {"id": default_svc.model, "name": default_svc.model, "current": True}
                        ]
                    }
                ),
            )
        return web.Response(
            content_type="application/json", text=json.dumps({"models": [], "error": str(e)})
        )


async def detect_services(request):
    """Detect available local VLM services"""
    services = [
        {"name": "Ollama", "url": "http://localhost:11434/v1", "port": 11434, "path": "/api/tags"},
        {"name": "vLLM", "url": "http://localhost:8000/v1", "port": 8000, "path": "/v1/models"},
        {"name": "SGLang", "url": "http://localhost:30000/v1", "port": 30000, "path": "/v1/models"},
    ]

    detected = []

    async def check_service(service):
        """Check if a service is running by probing its endpoint"""
        try:
            timeout = aiohttp.ClientTimeout(total=1.0)  # 1 second timeout
            async with aiohttp.ClientSession(timeout=timeout) as session:
                url = f"http://localhost:{service['port']}{service['path']}"
                async with session.get(url) as response:
                    if response.status in [200, 404]:  # 404 is ok, means server is running
                        logger.info(f"Detected {service['name']} at {service['url']}")
                        return service
        except (aiohttp.ClientError, asyncio.TimeoutError):
            pass
        return None

    # Check all services concurrently
    results = await asyncio.gather(*[check_service(s) for s in services])
    detected = [s for s in results if s is not None]

    # Default to NVIDIA API Catalog if no local services found
    if not detected:
        detected.append(
            {
                "name": "NVIDIA API Catalog",
                "url": "https://integrate.api.nvidia.com/v1",
                "port": None,
                "path": None,
                "requires_key": True,
            }
        )

    return web.Response(
        content_type="application/json",
        text=json.dumps({"detected": detected, "default": detected[0] if detected else None}),
    )


async def websocket_handler(request):
    """Handle WebSocket connections for text updates. Supports ?session_id= for multi-session."""
    ws = web.WebSocketResponse()
    await ws.prepare(request)

    # Session ID from query or generate new (client should send same id in /offer)
    session_id = request.query.get("session_id", "").strip() or str(uuid.uuid4())
    ws_to_session[ws] = session_id
    session_websockets[session_id].add(ws)
    websockets.add(ws)
    logger.info(
        f"WebSocket client connected. session_id={session_id}, total clients: {len(websockets)}"
    )

    session = get_or_create_session(session_id)
    svc = session["vlm_service"]

    try:
        # Send initial message with current server configuration (include session_id if we generated it)
        await ws.send_json(
            {
                "type": "status",
                "text": "Connected to server",
                "status": "Ready",
                "session_id": session_id,
            }
        )

        # Send current server configuration for this session
        from .video_processor import VideoProcessorTrack as _VPT

        await ws.send_json(
            {
                "type": "server_config",
                "model": svc.model,
                "api_base": svc.api_base,
                "prompt": svc.prompt,
                "reasoning_effort": svc.reasoning_effort,
                "max_tokens": svc.max_tokens,
                "process_every": _VPT.process_every_n_frames,
                "session_id": session_id,
                "argus_available": argus_orchestrator is not None,
                "argus_enabled": session.get("argus_enabled", False),
            }
        )

        if argus_orchestrator is not None:
            await ws.send_json(
                {
                    "type": "argus_status",
                    "available": True,
                    "enabled": session.get("argus_enabled", False),
                    "locked": session.get("argus_enabled", False),
                    "models": argus_orchestrator.registry.names(),
                }
            )

        # Keep connection alive and handle incoming messages
        async for msg in ws:
            if msg.type == web.WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                    # Re-resolve session in case it was recreated
                    session_data = get_or_create_session(session_id)
                    svc = session_data["vlm_service"]

                    if data.get("type") == "update_prompt":
                        if session_data.get("argus_enabled"):
                            logger.info(
                                f"[{session_id}] Prompt update ignored: ARGUS mode is active"
                            )
                            await ws.send_json(
                                {
                                    "type": "argus_error",
                                    "error": "Prompt is controlled by ARGUS while ARGUS mode is enabled.",
                                }
                            )
                            continue

                        new_prompt = data.get("prompt", "").strip()
                        max_tokens = data.get("max_tokens")
                        if new_prompt and svc:
                            svc.update_prompt(new_prompt, max_tokens)
                            logger.info(
                                f"[{session_id}] Prompt updated: {new_prompt}, max_tokens: {max_tokens}"
                            )

                            await ws.send_json(
                                {
                                    "type": "prompt_updated",
                                    "prompt": new_prompt,
                                    "max_tokens": max_tokens,
                                }
                            )

                    elif data.get("type") == "update_reasoning":
                        effort = data.get("reasoning_effort")
                        reply = {"type": "reasoning_updated"}
                        if effort not in (None, "none", "low", "medium", "high"):
                            reply["error"] = "Unsupported thinking setting"
                        else:
                            svc.reasoning_effort = effort
                            logger.info(f"[{session_id}] Reasoning effort updated: {effort}")
                        reply["reasoning_effort"] = svc.reasoning_effort
                        await ws.send_json(reply)

                    elif data.get("type") == "update_model":
                        new_model = data.get("model", "").strip()
                        api_base = data.get("api_base", "").strip()
                        api_key = data.get("api_key", "").strip()

                        if new_model and svc:
                            svc.model = new_model
                            if api_base:
                                svc.update_api_settings(api_base, api_key if api_key else None)
                                logger.info(
                                    f"[{session_id}] Model updated: {new_model}, API: {api_base}"
                                )
                            else:
                                logger.info(f"[{session_id}] Model updated: {new_model}")

                            await ws.send_json(
                                {
                                    "type": "model_updated",
                                    "model": new_model,
                                    "api_base": svc.api_base,
                                }
                            )

                    elif data.get("type") == "update_processing":
                        process_every = data.get("process_every", 30)
                        try:
                            process_every = int(process_every)
                            if 1 <= process_every <= 3600:
                                from .video_processor import VideoProcessorTrack

                                old_value = VideoProcessorTrack.process_every_n_frames
                                VideoProcessorTrack.process_every_n_frames = process_every
                                logger.info(
                                    f"[{session_id}] Processing interval updated: {old_value} → {process_every} frames"
                                )

                                await ws.send_json(
                                    {"type": "processing_updated", "process_every": process_every}
                                )
                            else:
                                logger.warning(
                                    f"Processing interval out of range (1-3600): {process_every}"
                                )
                        except ValueError:
                            logger.error(f"Invalid processing interval: {process_every}")

                    elif data.get("type") == "set_debug":
                        session_data = get_or_create_session(session_id)
                        if "show_request_payload" in data:
                            session_data["show_request_payload"] = bool(
                                data["show_request_payload"]
                            )
                        if "show_response_payload" in data:
                            session_data["show_response_payload"] = bool(
                                data["show_response_payload"]
                            )
                        logger.debug(
                            f"[{session_id}] Debug: request_payload="
                            f"{session_data.get('show_request_payload')}, response_payload="
                            f"{session_data.get('show_response_payload')}"
                        )

                    elif data.get("type") == "update_max_latency":
                        max_latency = data.get("max_latency", 0.0)
                        try:
                            max_latency = float(max_latency)
                            if 0 <= max_latency <= 10.0:
                                from .video_processor import VideoProcessorTrack

                                old_value = VideoProcessorTrack.max_frame_latency
                                VideoProcessorTrack.max_frame_latency = max_latency
                                status = "disabled" if max_latency == 0 else f"{max_latency:.1f}s"
                                old_status = "disabled" if old_value == 0 else f"{old_value:.1f}s"
                                logger.info(
                                    f"[{session_id}] Max frame latency updated: {old_status} → {status}"
                                )

                                await ws.send_json(
                                    {"type": "max_latency_updated", "max_latency": max_latency}
                                )
                            else:
                                logger.warning(f"Max latency out of range (0-10.0): {max_latency}")
                        except ValueError:
                            logger.error(f"Invalid max latency value: {max_latency}")

                    elif data.get("type") == "set_argus":
                        enabled = bool(data.get("enabled", False))
                        if not argus_orchestrator:
                            await ws.send_json(
                                {
                                    "type": "argus_status",
                                    "available": False,
                                    "enabled": False,
                                    "error": "ARGUS is not enabled on this server. Start with --argus or LIVE_VLM_ARGUS=1.",
                                }
                            )
                        elif enabled:
                            session_data = get_or_create_session(session_id)
                            svc = session_data["vlm_service"]
                            if not session_data.get("argus_enabled"):
                                session_data["saved_prompt"] = svc.prompt
                                session_data["saved_max_tokens"] = svc.max_tokens
                                new_max_tokens = max(svc.max_tokens, 512)
                                svc.update_prompt(argus_system_prompt, new_max_tokens)
                                cs = argus_orchestrator.new_session(session_id)
                                session_data["argus_session"] = cs
                                session_data["argus_enabled"] = True
                                session_data["argus_busy"] = False
                                session_data["last_argus_inf_count"] = svc.total_inferences
                                logger.info(
                                    f"[{session_id}] Enabled ARGUS mode; prompt set to scene router prompt"
                                )

                            await ws.send_json(
                                {
                                    "type": "argus_status",
                                    "available": True,
                                    "enabled": True,
                                    "locked": True,
                                    "prompt": argus_system_prompt,
                                    "max_tokens": svc.max_tokens,
                                    "models": argus_orchestrator.registry.names(),
                                }
                            )
                            await ws.send_json(
                                {
                                    "type": "prompt_updated",
                                    "prompt": argus_system_prompt,
                                    "max_tokens": svc.max_tokens,
                                    "locked": True,
                                }
                            )
                        else:
                            session_data = get_or_create_session(session_id)
                            svc = session_data["vlm_service"]
                            if session_data.get("argus_enabled"):
                                saved_prompt = session_data.pop(
                                    "saved_prompt",
                                    default_vlm_config.get(
                                        "prompt",
                                        "Describe what you see in this image in one sentence.",
                                    ),
                                )
                                saved_max_tokens = session_data.pop(
                                    "saved_max_tokens",
                                    default_vlm_config.get("max_tokens", 512),
                                )
                                svc.update_prompt(saved_prompt, saved_max_tokens)
                                cs = session_data.pop("argus_session", None)
                                if cs:
                                    argus_orchestrator.close_session(cs)
                                session_data["argus_enabled"] = False
                                session_data["argus_busy"] = False
                                logger.info(f"[{session_id}] Disabled ARGUS mode; restored prompt")

                            await ws.send_json(
                                {
                                    "type": "argus_status",
                                    "available": True,
                                    "enabled": False,
                                    "locked": False,
                                    "prompt": svc.prompt,
                                    "max_tokens": svc.max_tokens,
                                }
                            )
                            await ws.send_json(
                                {
                                    "type": "prompt_updated",
                                    "prompt": svc.prompt,
                                    "max_tokens": svc.max_tokens,
                                    "locked": False,
                                }
                            )

                    elif data.get("type") == "get_argus_status":
                        if argus_orchestrator:
                            st = argus_orchestrator.status()
                            session_data = sessions.get(session_id, {})
                            cs = session_data.get("argus_session")
                            active = list(cs.active) if cs else []
                            await ws.send_json(
                                {
                                    "type": "argus_status",
                                    "available": True,
                                    "enabled": session_data.get("argus_enabled", False),
                                    "pool": st.get("pool"),
                                    "active_models": active,
                                    "recent_events": st.get("recent_events", []),
                                }
                            )
                        else:
                            await ws.send_json(
                                {
                                    "type": "argus_status",
                                    "available": False,
                                    "enabled": False,
                                }
                            )
                except json.JSONDecodeError:
                    logger.error("Invalid JSON from client")
                except Exception as e:
                    logger.error(f"Error handling client message: {e}")
            elif msg.type == web.WSMsgType.ERROR:
                logger.error(f"WebSocket error: {ws.exception()}")
    finally:
        session_websockets[session_id].discard(ws)
        ws_to_session.pop(ws, None)
        websockets.discard(ws)
        # Close ARGUS CameraSession if no clients remain for this session
        if not session_websockets.get(session_id):
            close_argus_session(session_id)
        logger.info(
            f"WebSocket client disconnected. session_id={session_id}, total clients: {len(websockets)}"
        )

    return ws


def broadcast_text_update(text: str, metrics: dict):
    """Broadcast text update and metrics to all connected WebSocket clients"""
    if not websockets:
        return

    message = json.dumps({"type": "vlm_response", "text": text, "metrics": metrics})

    # Send to all connected clients
    dead_websockets = set()
    for ws in websockets:
        try:
            # Use asyncio to send without blocking
            asyncio.create_task(ws.send_str(message))
        except Exception as e:
            logger.error(f"Error sending to websocket: {e}")
            dead_websockets.add(ws)

    # Clean up dead connections
    websockets.difference_update(dead_websockets)


def broadcast_gpu_stats(stats: dict):
    """Broadcast GPU stats to all connected WebSocket clients"""
    if not websockets:
        return

    message = json.dumps({"type": "gpu_stats", "stats": stats})

    # Send to all connected clients
    dead_websockets = set()
    for ws in websockets:
        try:
            asyncio.create_task(ws.send_str(message))
        except Exception as e:
            logger.error(f"Error sending GPU stats to websocket: {e}")
            dead_websockets.add(ws)

    # Clean up dead connections
    websockets.difference_update(dead_websockets)


async def gpu_monitor_loop():
    """Background task to periodically collect and broadcast GPU stats"""
    global gpu_monitor

    if not gpu_monitor:
        logger.warning("GPU monitor not initialized, skipping monitoring")
        return

    logger.info("GPU monitoring loop started")

    try:
        while True:
            # Get current stats
            stats = gpu_monitor.get_stats()

            # Update history with current stats
            gpu_monitor.update_history(stats)

            # Add history to stats
            stats["history"] = gpu_monitor.get_history()

            # Broadcast to all connected clients
            broadcast_gpu_stats(stats)

            # Update every 0.25 seconds for detailed GPU monitoring
            await asyncio.sleep(0.25)
    except asyncio.CancelledError:
        logger.info("GPU monitoring loop cancelled")
    except Exception as e:
        logger.error(f"Error in GPU monitoring loop: {e}")


async def offer(request):
    """Handle WebRTC offer from client (supports both webcam and RTSP). Uses session_id for per-session VLM."""
    params = await request.json()
    offer_sdp = RTCSessionDescription(sdp=params["sdp"], type=params["type"])
    rtsp_url = params.get("rtsp_url")  # Optional RTSP URL for IP camera mode
    session_id = params.get("session_id", "default")

    session = get_or_create_session(session_id)
    session_vlm = session["vlm_service"]
    session_callback = get_session_callback(session_id)
    session_frame_callback = (
        get_session_frame_callback(session_id) if argus_enabled_global else None
    )

    # Create RTCPeerConnection with STUN servers for Docker/NAT compatibility
    config = RTCConfiguration(
        iceServers=[
            RTCIceServer(urls=["stun:stun.l.google.com:19302"]),
            RTCIceServer(urls=["stun:stun1.l.google.com:19302"]),
        ]
    )
    pc = RTCPeerConnection(configuration=config)
    pcs.add(pc)

    # Store RTSP track for cleanup
    rtsp_cleanup_track = None

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        logger.info(f"Connection state: {pc.connectionState}")
        if pc.connectionState in ["failed", "closed"]:
            # Clean up RTSP track if exists
            if rtsp_cleanup_track:
                rtsp_cleanup_track.stop()
                logger.info("RTSP track stopped on connection close")
            await pc.close()
            pcs.discard(pc)

    @pc.on("iceconnectionstatechange")
    async def on_iceconnectionstatechange():
        logger.info(f"ICE connection state: {pc.iceConnectionState}")
        if pc.iceConnectionState == "failed":
            logger.error("ICE connection failed - check firewall/NAT settings")

    @pc.on("icegatheringstatechange")
    async def on_icegatheringstatechange():
        logger.info(f"ICE gathering state: {pc.iceGatheringState}")

    # If RTSP URL provided, create RTSP track instead of waiting for browser track
    if rtsp_url:
        logger.info(f"[{session_id}] Creating RTSP track for: {rtsp_url}")
        try:
            rtsp_track = RTSPVideoTrack(rtsp_url)
            rtsp_cleanup_track = rtsp_track  # Store for cleanup

            # Wait for initial connection to get stream info
            await asyncio.sleep(0.5)

            # Wrap RTSP track with relay first (same pattern as webcam)
            relayed_rtsp = relay.subscribe(rtsp_track)

            processor_track = VideoProcessorTrack(
                relayed_rtsp,
                session_vlm,
                text_callback=session_callback,
                frame_callback=session_frame_callback,
            )

            # Add processor directly to peer connection
            pc.addTrack(processor_track)
            logger.info("Added RTSP processor track to peer connection")

        except Exception as e:
            logger.error(f"Failed to create RTSP track: {e}")
            return web.Response(
                status=500,
                content_type="application/json",
                text=json.dumps({"error": f"Failed to connect to RTSP stream: {str(e)}"}),
            )
    else:
        # Webcam mode: wait for browser to send track
        @pc.on("track")
        def on_track(track):
            logger.info(f"Received track: {track.kind}")

            if track.kind == "video":
                # Create processor track with this session's VLM and session-scoped callback
                processor_track = VideoProcessorTrack(
                    relay.subscribe(track),
                    session_vlm,
                    text_callback=session_callback,
                    frame_callback=session_frame_callback,
                )

                # Add processed track back to connection
                pc.addTrack(processor_track)
                logger.info("Added processed video track back to peer connection")

            @track.on("ended")
            async def on_ended():
                logger.info(f"Track {track.kind} ended")

    # Handle offer
    await pc.setRemoteDescription(offer_sdp)

    # Create answer - this must happen after tracks are added
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    logger.info(f"Created answer with {len(pc.getTransceivers())} transceivers")

    return web.Response(
        content_type="application/json",
        text=json.dumps({"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}),
    )


async def rtsp_start(request):
    """
    Start RTSP stream processing.

    Accepts RTSP URL and creates a video processing pipeline.

    POST /api/rtsp/start
    Body: {"rtsp_url": "rtsp://...", "session_id": "optional-id"}
    """
    try:
        data = await request.json()
        rtsp_url = data.get("rtsp_url")
        session_id = data.get("session_id", "default")

        if not rtsp_url:
            logger.warning("RTSP start request missing rtsp_url")
            return web.Response(
                status=400,
                content_type="application/json",
                text=json.dumps({"error": "Missing rtsp_url parameter"}),
            )

        # Check if session already exists
        if session_id in rtsp_tracks:
            logger.warning(f"RTSP session {session_id} already exists, stopping it first")
            await _stop_rtsp_session(session_id)

        logger.info(f"Starting RTSP stream for session {session_id}")

        # Create RTSP video track
        try:
            rtsp_track = RTSPVideoTrack(rtsp_url)
        except Exception as e:
            logger.error(f"Failed to create RTSP track: {e}")
            return web.Response(
                status=500,
                content_type="application/json",
                text=json.dumps({"error": f"Failed to connect to RTSP stream: {str(e)}"}),
            )

        # Create processor track with this session's VLM and session-scoped callback
        session = get_or_create_session(session_id)
        session_vlm = session["vlm_service"]
        session_callback = get_session_callback(session_id)
        session_frame_callback = (
            get_session_frame_callback(session_id) if argus_enabled_global else None
        )
        processor_track = VideoProcessorTrack(
            rtsp_track,
            session_vlm,
            text_callback=session_callback,
            frame_callback=session_frame_callback,
        )

        # Start background task to consume frames
        async def consume_frames():
            """Background task to continuously pull frames from processor track"""
            try:
                while not rtsp_track._stopped:
                    try:
                        _ = await processor_track.recv()
                        # Frame is processed, just discard it (VLM analysis happens in recv())
                    except StopAsyncIteration:
                        logger.info(f"RTSP stream {session_id} ended")
                        break
                    except Exception as e:
                        logger.error(f"Error consuming RTSP frame for {session_id}: {e}")
                        break
            finally:
                logger.info(f"Frame consumption stopped for {session_id}")

        frame_task = asyncio.create_task(consume_frames())

        # Store reference with frame task
        rtsp_tracks[session_id] = (rtsp_track, processor_track, frame_task)

        # Get stream stats
        stats = rtsp_track.get_stats()

        logger.info(
            f"RTSP stream started: {session_id} - {stats.get('codec')} "
            f"{stats.get('width')}x{stats.get('height')}"
        )

        return web.Response(
            content_type="application/json",
            text=json.dumps({"status": "started", "session_id": session_id, "stream_info": stats}),
        )

    except Exception as e:
        logger.error(f"Error starting RTSP: {e}", exc_info=True)
        return web.Response(
            status=500, content_type="application/json", text=json.dumps({"error": str(e)})
        )


async def rtsp_stop(request):
    """
    Stop RTSP stream processing.

    POST /api/rtsp/stop
    Body: {"session_id": "optional-id"}
    """
    try:
        data = await request.json()
        session_id = data.get("session_id", "default")

        await _stop_rtsp_session(session_id)

        return web.Response(
            content_type="application/json",
            text=json.dumps({"status": "stopped", "session_id": session_id}),
        )

    except Exception as e:
        logger.error(f"Error stopping RTSP: {e}", exc_info=True)
        return web.Response(
            status=500, content_type="application/json", text=json.dumps({"error": str(e)})
        )


async def rtsp_status(request):
    """
    Get status of all RTSP streams.

    GET /api/rtsp/status
    """
    try:
        status_list = []

        for session_id, (rtsp_track, processor_track, frame_task) in rtsp_tracks.items():
            stats = rtsp_track.get_stats()
            status_list.append(
                {
                    "session_id": session_id,
                    "connected": stats.get("connected"),
                    "frames_received": stats.get("frames_received"),
                    "stream_info": {
                        "codec": stats.get("codec"),
                        "width": stats.get("width"),
                        "height": stats.get("height"),
                        "fps": stats.get("fps"),
                    },
                }
            )

        return web.Response(
            content_type="application/json",
            text=json.dumps({"active_streams": len(rtsp_tracks), "streams": status_list}),
        )

    except Exception as e:
        logger.error(f"Error getting RTSP status: {e}", exc_info=True)
        return web.Response(
            status=500, content_type="application/json", text=json.dumps({"error": str(e)})
        )


async def _stop_rtsp_session(session_id: str):
    """Helper function to stop an RTSP session"""
    if session_id in rtsp_tracks:
        rtsp_track, processor_track, frame_task = rtsp_tracks[session_id]

        # Cancel frame consumption task
        if frame_task and not frame_task.done():
            frame_task.cancel()
            try:
                await frame_task
            except asyncio.CancelledError:
                pass

        # Stop tracks
        try:
            processor_track.stop()
        except Exception as e:
            logger.warning(f"Error stopping processor track: {e}")

        try:
            rtsp_track.stop()
        except Exception as e:
            logger.warning(f"Error stopping RTSP track: {e}")

        # Remove from tracking
        del rtsp_tracks[session_id]
        close_argus_session(session_id)
        logger.info(f"RTSP stream stopped: {session_id}")
    else:
        logger.warning(f"RTSP session {session_id} not found")


async def on_startup(app):
    """Initialize resources on server startup"""
    global gpu_monitor, gpu_monitor_task, server_loop
    try:
        server_loop = asyncio.get_running_loop()
    except RuntimeError:
        pass

    # Initialize GPU monitor
    try:
        gpu_monitor = create_monitor()
        logger.info("GPU monitor initialized")
    except Exception as e:
        logger.error(f"Failed to initialize GPU monitor: {e}")
        gpu_monitor = None

    # Start GPU monitoring background task
    if gpu_monitor:
        gpu_monitor_task = asyncio.create_task(gpu_monitor_loop())
        logger.info("GPU monitoring task started")


async def on_shutdown(app):
    """Cleanup on server shutdown"""
    global gpu_monitor, gpu_monitor_task

    logger.info("Shutting down server...")

    # Stop GPU monitoring task
    if gpu_monitor_task:
        gpu_monitor_task.cancel()
        try:
            await gpu_monitor_task
        except asyncio.CancelledError:
            pass
        logger.info("GPU monitoring task stopped")

    # Cleanup GPU monitor
    if gpu_monitor:
        gpu_monitor.cleanup()
        logger.info("GPU monitor cleaned up")

    # Close all websockets and clear session state
    for ws in list(websockets):
        await ws.close()
    websockets.clear()
    session_websockets.clear()
    ws_to_session.clear()

    # Close all RTSP streams
    for session_id in list(rtsp_tracks.keys()):
        await _stop_rtsp_session(session_id)
    logger.info("RTSP streams closed")

    # Close all peer connections
    coros = [pc.close() for pc in pcs]
    await asyncio.gather(*coros)
    pcs.clear()

    # Close ARGUS orchestrator if initialized
    global argus_orchestrator, argus_nlp_logger
    if argus_nlp_logger:
        try:
            argus_nlp_logger.shutdown()
        except Exception:
            pass
    if argus_orchestrator:
        try:
            argus_orchestrator.close()
            logger.info("ARGUS orchestrator shut down")
        except Exception as e:
            logger.error(f"Error shutting down ARGUS orchestrator: {e}")

    logger.info("Cleanup complete")


async def argus_status_endpoint(request):
    """Return status of ARGUS orchestrator if enabled."""
    if not argus_orchestrator:
        return web.Response(
            content_type="application/json",
            text=json.dumps({"available": False, "enabled": False}),
        )
    st = argus_orchestrator.status()
    st["available"] = True
    st["enabled"] = argus_enabled_global
    return web.Response(
        content_type="application/json",
        text=json.dumps(st),
    )


async def argus_media_crop_endpoint(request):
    """Serve cropped image files."""
    filename = request.match_info.get("filename")
    if not filename or not argus_media:
        return web.Response(status=404, text="Not Found")
    file_path = argus_media.get_file_path(filename)
    if not file_path or not file_path.exists():
        return web.Response(status=404, text="Not Found")
    return web.FileResponse(file_path)


async def argus_investigate_chat_endpoint(request):
    """Handle natural language police inquiry with Groq."""
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)
    query = data.get("query", "").strip()
    if not query:
        return web.json_response({"error": "Query parameter required"}, status=400)
    if not argus_investigation:
        init_argus()
    res = await asyncio.to_thread(argus_investigation.query_natural_language, query)
    return web.json_response(res)


async def argus_investigate_image_endpoint(request):
    """Handle visual image search."""
    import base64

    if not argus_investigation:
        init_argus()
    if request.content_type.startswith("multipart/"):
        reader = await request.multipart()
        field = await reader.next()
        content = await field.read()
        res = await asyncio.to_thread(argus_investigation.search_by_image, content)
        return web.json_response(res)
    else:
        try:
            data = await request.json()
            b64 = data.get("image_b64")
            if not b64:
                return web.json_response({"error": "image_b64 required"}, status=400)
            raw = base64.b64decode(b64.split(",")[-1])
            res = await asyncio.to_thread(argus_investigation.search_by_image, raw)
            return web.json_response(res)
        except Exception as e:
            return web.json_response({"error": str(e)}, status=400)


async def argus_entities_endpoint(request):
    """List tracked entities and suspects."""
    if not argus_db:
        init_argus()
    etype = request.rel_url.query.get("type")
    only_suspects = request.rel_url.query.get("suspects_only") == "1"
    limit = int(request.rel_url.query.get("limit", "50"))
    entities = await asyncio.to_thread(argus_db.list_entities, etype, only_suspects, limit)
    return web.json_response({"entities": entities})


async def argus_flag_suspect_endpoint(request):
    """Mark or unmark an entity as a suspect."""
    entity_id = request.match_info.get("id")
    if not entity_id or not argus_db:
        return web.json_response({"error": "Invalid entity ID"}, status=400)
    try:
        data = await request.json()
    except Exception:
        data = {}
    is_suspect = data.get("is_suspect", True)
    ok = await asyncio.to_thread(argus_db.flag_suspect, entity_id, is_suspect)
    return web.json_response(
        {"status": "ok" if ok else "not_found", "entity_id": entity_id, "is_suspect": is_suspect}
    )


async def argus_events_endpoint(request):
    """Query surveillance event logs with FTS5 search."""
    if not argus_db:
        init_argus()
    q = request.rel_url.query.get("query")
    sev = request.rel_url.query.get("severity")
    cam = request.rel_url.query.get("camera_id")
    limit = int(request.rel_url.query.get("limit", "50"))
    events = await asyncio.to_thread(argus_db.search_events, q, None, None, cam, sev, limit)
    return web.json_response({"events": events})


async def argus_stats_endpoint(request):
    """Return database and memory stats."""
    if not argus_db or not argus_memory:
        init_argus()
    db_stats = await asyncio.to_thread(argus_db.get_statistics)
    mem_stats = await asyncio.to_thread(argus_memory.get_memory_info)
    return web.json_response({"db": db_stats, "memory": mem_stats})


async def create_app(
    test_mode=False,
    enable_argus=False,
    argus_mock_agents=False,
    argus_models_root=None,
    argus_pool_size=None,
    argus_stride=None,
    argus_config_dir=None,
):
    """
    Create and configure the aiohttp web application.

    Args:
        test_mode: If True, skip GPU monitoring and use test configuration
        enable_argus: If True, initialize ARGUS orchestrator integration
        argus_mock_agents: If True, use mock agents for testing/demo
        argus_models_root: Path to models directory
        argus_pool_size: Maximum loaded models in pool
        argus_stride: Agent frame stride
        argus_config_dir: Path to config directory

    Returns:
        Configured web.Application instance
    """
    # Check if ARGUS should be enabled via argument or environment variable
    should_enable_argus = enable_argus or os.environ.get("LIVE_VLM_ARGUS", "").lower() in (
        "1",
        "true",
        "yes",
    )
    if should_enable_argus:
        init_argus(
            mock_agents=(
                argus_mock_agents
                or os.environ.get("LIVE_VLM_ARGUS_MOCK_AGENTS", "").lower() in ("1", "true", "yes")
            ),
            models_root=argus_models_root or os.environ.get("LIVE_VLM_ARGUS_MODELS_ROOT"),
            pool_size=argus_pool_size
            or (
                int(os.environ.get("LIVE_VLM_ARGUS_POOL_SIZE"))
                if os.environ.get("LIVE_VLM_ARGUS_POOL_SIZE")
                else None
            ),
            stride=argus_stride
            or (
                int(os.environ.get("LIVE_VLM_ARGUS_STRIDE"))
                if os.environ.get("LIVE_VLM_ARGUS_STRIDE")
                else None
            ),
            config_dir=argus_config_dir or os.environ.get("LIVE_VLM_ARGUS_CONFIG_DIR"),
        )

    # Create web application
    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/models", models)
    app.router.add_get("/detect-services", detect_services)
    app.router.add_get("/ws", websocket_handler)
    app.router.add_post("/offer", offer)

    # RTSP endpoints
    app.router.add_post("/api/rtsp/start", rtsp_start)
    app.router.add_post("/api/rtsp/stop", rtsp_stop)
    app.router.add_get("/api/rtsp/status", rtsp_status)

    # ARGUS endpoints
    app.router.add_get("/api/argus/status", argus_status_endpoint)
    app.router.add_get("/api/argus/media/crops/{filename}", argus_media_crop_endpoint)
    app.router.add_post("/api/argus/investigate/chat", argus_investigate_chat_endpoint)
    app.router.add_post("/api/argus/investigate/image", argus_investigate_image_endpoint)
    app.router.add_get("/api/argus/entities", argus_entities_endpoint)
    app.router.add_post("/api/argus/entities/{id}/flag_suspect", argus_flag_suspect_endpoint)
    app.router.add_get("/api/argus/events", argus_events_endpoint)
    app.router.add_get("/api/argus/stats", argus_stats_endpoint)

    # Serve static files (images, etc.)
    # Always serve from static/images within the package (works for both pip and dev installs)
    images_dir = os.path.join(os.path.dirname(__file__), "static", "images")
    images_dir = os.path.abspath(images_dir)

    if os.path.exists(images_dir):
        app.router.add_static("/images", images_dir, name="images")
        logger.info(f"Serving static files from: {images_dir}")
    else:
        logger.warning(f"⚠️  Static images directory not found: {images_dir}")

    # Serve favicon files
    favicon_dir = os.path.join(os.path.dirname(__file__), "static", "favicon")
    favicon_dir = os.path.abspath(favicon_dir)

    if os.path.exists(favicon_dir):
        app.router.add_static("/favicon", favicon_dir, name="favicon")
        logger.info(f"Serving favicon files from: {favicon_dir}")
    else:
        logger.warning(f"⚠️  Favicon directory not found: {favicon_dir}")

    if not test_mode:
        app.on_startup.append(on_startup)
        app.on_shutdown.append(on_shutdown)

    return app


def get_app_config_dir():
    """Get the application config directory following OS conventions"""
    import os
    from pathlib import Path

    # Follow XDG Base Directory spec on Linux, use OS-appropriate paths elsewhere
    if os.name == "posix":
        if "darwin" in os.sys.platform.lower():
            # macOS
            config_dir = Path.home() / "Library" / "Application Support" / "live-vlm-webui"
        else:
            # Linux/Unix (including Jetson)
            config_dir = (
                Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "live-vlm-webui"
            )
    else:
        # Windows
        config_dir = Path(os.environ.get("APPDATA", Path.home())) / "live-vlm-webui"

    # Create directory if it doesn't exist
    config_dir.mkdir(parents=True, exist_ok=True)
    return config_dir


def generate_self_signed_cert(cert_path="cert.pem", key_path="key.pem"):
    """Generate a self-signed SSL certificate if it doesn't exist"""
    import os
    import subprocess

    if os.path.exists(cert_path) and os.path.exists(key_path):
        return True

    logger.info("🔐 Generating self-signed SSL certificate...")
    logger.info(f"   Saving to: {os.path.dirname(os.path.abspath(cert_path)) or '.'}")
    try:
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:4096",
                "-nodes",
                "-out",
                cert_path,
                "-keyout",
                key_path,
                "-days",
                "365",
                "-subj",
                "/CN=localhost",
            ],
            check=True,
            capture_output=True,
        )
        logger.info(f"✅ Generated {cert_path} and {key_path}")
        return True
    except FileNotFoundError:
        logger.warning("⚠️  openssl not found - cannot auto-generate certificates")
        logger.warning(
            "⚠️  Install openssl: sudo apt install openssl (Linux) or brew install openssl (Mac)"
        )
        return False
    except subprocess.CalledProcessError as e:
        logger.warning(f"⚠️  Failed to generate certificates: {e}")
        return False


def main():
    """Main entry point"""
    import argparse
    import ssl

    from . import __version__

    parser = argparse.ArgumentParser(
        description="WebRTC Live VLM WebUI - Real-time vision model interaction",
        epilog="Examples:\n"
        "  vLLM:    python server.py --model llama-3.2-11b-vision-instruct --api-base http://localhost:8000/v1\n"
        "  SGLang:  python server.py --model llama-3.2-11b-vision-instruct --api-base http://localhost:30000/v1\n"
        "  Ollama:  python server.py --model llava:7b --api-base http://localhost:11434/v1\n"
        "  HTTPS:   python server.py --model llava:7b --api-base http://localhost:11434/v1 --ssl-cert cert.pem --ssl-key key.pem\n"
        "  Kiosk:   python server.py --localhost-http --model llava:7b --api-base http://localhost:11434/v1",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    default_prompt = os.environ.get(
        "LIVE_VLM_DEFAULT_PROMPT",
        "Describe what you see in this image in one sentence.",
    )
    try:
        default_max_tokens = int(os.environ.get("LIVE_VLM_MAX_TOKENS", "512"))
    except ValueError:
        logger.warning("Invalid LIVE_VLM_MAX_TOKENS value; using 512")
        default_max_tokens = 512
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8090, help="Port to bind to (default: 8090)")
    parser.add_argument(
        "--auto-port",
        action="store_true",
        help="Automatically find available port if default is taken",
    )
    parser.add_argument(
        "--model", help="VLM model name (optional, will auto-detect if not specified)"
    )
    parser.add_argument(
        "--api-base", help="VLM API base URL (optional, will auto-detect or use NVIDIA NGC)"
    )
    parser.add_argument(
        "--api-key",
        default="EMPTY",
        help="API key - use 'EMPTY' for local servers, required for NVIDIA NGC/OpenAI (default: EMPTY)",
    )
    parser.add_argument(
        "--prompt",
        default=default_prompt,
        help="Prompt to send to VLM (default can be set with LIVE_VLM_DEFAULT_PROMPT)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=default_max_tokens,
        help="Maximum tokens to generate (default: 512, or LIVE_VLM_MAX_TOKENS)",
    )
    # Get default SSL cert paths (platform-specific)
    default_config_dir = get_app_config_dir()
    default_cert_path = str(default_config_dir / "cert.pem")
    default_key_path = str(default_config_dir / "key.pem")

    parser.add_argument("--process-every", type=int, default=30, help="Process every Nth frame")
    parser.add_argument(
        "--ssl-cert",
        default=None,  # Will be set to config dir if not specified
        help=f"Path to SSL certificate file (default: {default_cert_path}, auto-generated if missing)",
    )
    parser.add_argument(
        "--ssl-key",
        default=None,  # Will be set to config dir if not specified
        help=f"Path to SSL private key file (default: {default_key_path}, auto-generated if missing)",
    )
    parser.add_argument(
        "--no-ssl",
        action="store_true",
        help="Disable SSL (webcam works on http://localhost; remote access requires HTTPS)",
    )
    parser.add_argument(
        "--localhost-http",
        action="store_true",
        help=(
            "Serve HTTP on 127.0.0.1 for same-device kiosk use. "
            "This avoids self-signed certificate prompts while keeping the browser on localhost."
        ),
    )

    parser.add_argument(
        "--reasoning-effort",
        choices=["none", "low", "medium", "high"],
        default=None,
        help="Optional reasoning setting for compatible backends; 'none' disables Ollama thinking",
    )

    # ARGUS orchestrator integration flags
    parser.add_argument(
        "--argus",
        action="store_true",
        default=os.environ.get("LIVE_VLM_ARGUS", "").lower() in ("1", "true", "yes"),
        help="Enable Project ARGUS scene router & agent orchestrator integration",
    )
    parser.add_argument(
        "--argus-mock-agents",
        action="store_true",
        default=os.environ.get("LIVE_VLM_ARGUS_MOCK_AGENTS", "").lower() in ("1", "true", "yes"),
        help="Force mock detection agents for ARGUS testing/demo without weights",
    )
    parser.add_argument(
        "--argus-models-root",
        default=os.environ.get("LIVE_VLM_ARGUS_MODELS_ROOT"),
        help="Path to ARGUS models directory (default: <config_dir>/models or ./models)",
    )
    parser.add_argument(
        "--argus-pool-size",
        type=int,
        default=int(os.environ.get("LIVE_VLM_ARGUS_POOL_SIZE", "3")),
        help="Maximum simultaneously loaded ARGUS detection agents (default: 3)",
    )
    parser.add_argument(
        "--argus-stride",
        type=int,
        default=int(os.environ.get("LIVE_VLM_ARGUS_STRIDE", "2")),
        help="Frame stride for active ARGUS agent inference (default: 2)",
    )

    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("--max-tokens must be >= 1")
    if args.localhost_http:
        args.host = "127.0.0.1"
        args.no_ssl = True

    # Cloud deployment: env overrides for default API base, model, and frame interval
    if os.environ.get("LIVE_VLM_API_BASE"):
        if not args.api_base:
            args.api_base = os.environ.get("LIVE_VLM_API_BASE").strip()
            logger.info(f"Using API base from env: {args.api_base}")
    if os.environ.get("LIVE_VLM_DEFAULT_MODEL"):
        if not args.model:
            args.model = os.environ.get("LIVE_VLM_DEFAULT_MODEL").strip()
            logger.info(f"Using default model from env: {args.model}")
    if os.environ.get("LIVE_VLM_PROCESS_EVERY"):
        try:
            args.process_every = int(os.environ.get("LIVE_VLM_PROCESS_EVERY"))
            logger.info(f"Using process_every from env: {args.process_every}")
        except ValueError:
            pass

    # Set default SSL cert paths to config directory if not specified
    if args.ssl_cert is None:
        config_dir = get_app_config_dir()
        args.ssl_cert = str(config_dir / "cert.pem")
    if args.ssl_key is None:
        config_dir = get_app_config_dir()
        args.ssl_key = str(config_dir / "key.pem")

    # Auto-detect service and model if not specified
    api_base = args.api_base
    model = args.model
    api_key = args.api_key

    # Check if Groq environment configuration is present
    groq_key = (
        os.environ.get("GROQ_API_KEY_ROUTER")
        or os.environ.get("GROQ_API_KEY")
        or os.environ.get("VLM_API_KEY")
    )
    if groq_key:
        if not api_key or api_key == "EMPTY":
            api_key = groq_key
        if not api_base:
            api_base = os.environ.get("GROQ_API_BASE", "https://api.groq.com/openai/v1")
        if not model:
            model = os.environ.get("GROQ_ROUTER_MODEL", "qwen/qwen3.8-27b")

    if not model or not api_base:
        logger.info("No model/API specified, auto-detecting local services...")
        detected_api_base, detected_model = asyncio.run(detect_local_service_and_model())

        if detected_api_base and detected_model:
            if not api_base:
                api_base = detected_api_base
            if not model:
                model = detected_model
        else:
            # Fall back to NVIDIA NGC
            logger.warning("⚠️  No local VLM service found (Ollama, vLLM, SGLang)")
            logger.info("📡 Falling back to NVIDIA API Catalog")
            logger.info("   You'll need an API key from: https://build.nvidia.com")
            if not api_base:
                api_base = "https://integrate.api.nvidia.com/v1"
            if not model:
                model = (
                    os.environ.get("LIVE_VLM_DEFAULT_MODEL") or "meta/llama-3.2-11b-vision-instruct"
                ).strip()
                if os.environ.get("LIVE_VLM_DEFAULT_MODEL"):
                    logger.info(f"Using default model from env: {model}")
            if api_key == "EMPTY":
                logger.warning("⚠️  API key required for NVIDIA API Catalog")
                logger.warning("   Set with: --api-key YOUR_API_KEY")
                logger.warning("   Or use WebUI to configure API settings after starting")

    # Initialize VLM service and default session for multi-session support
    global vlm_service, default_vlm_config
    vlm_service = VLMService(
        model=model,
        api_base=api_base,
        api_key=api_key,
        prompt=args.prompt,
        reasoning_effort=args.reasoning_effort,
        max_tokens=args.max_tokens,
    )
    default_vlm_config = {
        "model": model,
        "api_base": api_base,
        "api_key": api_key,
        "prompt": args.prompt,
        "reasoning_effort": args.reasoning_effort,
        "max_tokens": args.max_tokens,
    }
    sessions["default"] = {
        "vlm_service": vlm_service,
        "show_request_payload": False,
        "show_response_payload": False,
    }

    # Log initialization with better formatting
    service_name = "Local" if "localhost" in api_base or "127.0.0.1" in api_base else "Cloud"
    logger.info("Initialized VLM service:")
    logger.info(f"  Model: {model}")
    logger.info(f"  API: {api_base} ({service_name})")
    logger.info(f"  Prompt: {args.prompt}")

    # Update frame processing rate in VideoProcessorTrack if needed
    # (This is a bit hacky but works for this demo)
    VideoProcessorTrack.process_every_n_frames = args.process_every

    # Create web application using create_app
    app = asyncio.run(
        create_app(
            test_mode=False,
            enable_argus=args.argus,
            argus_mock_agents=args.argus_mock_agents,
            argus_models_root=args.argus_models_root,
            argus_pool_size=args.argus_pool_size,
            argus_stride=args.argus_stride,
        )
    )

    # Setup SSL (auto-generate certificates if needed)
    ssl_context = None
    protocol = "http"
    if not args.no_ssl:
        # Try to auto-generate if certificates don't exist
        if not os.path.exists(args.ssl_cert) or not os.path.exists(args.ssl_key):
            success = generate_self_signed_cert(args.ssl_cert, args.ssl_key)
            if not success:
                # FAIL FAST - SSL is required for webcam access
                logger.error("")
                logger.error("❌ Cannot start server without SSL certificates")
                logger.error("❌ Remote webcam access requires HTTPS!")
                logger.error("")
                logger.error("🔧 To fix, install openssl:")
                logger.error("   Linux/Jetson: sudo apt install openssl")
                logger.error("   macOS: brew install openssl")
                logger.error("")
                logger.error("   Then restart the server")
                logger.error("")
                logger.error("⚠️  For a local kiosk, use --localhost-http and http://localhost")
                logger.error("")
                sys.exit(1)

        # Load certificates (they must exist at this point)
        if os.path.exists(args.ssl_cert) and os.path.exists(args.ssl_key):
            ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_context.load_cert_chain(args.ssl_cert, args.ssl_key)
            protocol = "https"
            logger.info("SSL enabled - using HTTPS")
        else:
            # This should never happen, but just in case
            logger.error("❌ SSL certificates missing after generation - unexpected error")
            sys.exit(1)
    else:
        logger.warning("⚠️  SSL disabled with --no-ssl flag")
        if args.localhost_http or is_loopback_host(args.host):
            logger.info("Using localhost HTTP mode for same-device browser access")
            logger.info("Open http://localhost:%s on this machine for webcam access", args.port)
        else:
            logger.warning("⚠️  Webcam access may not work from non-local HTTP origins")
            logger.warning("⚠️  Use HTTPS for browsers connecting from another device")

    # Get network addresses
    import socket
    import subprocess

    # Run server
    logger.info(f"Starting server on {args.host}:{args.port}")
    logger.info("")
    logger.info("=" * 70)
    logger.info("Access the server at:")
    logger.info(f"  Local:   {protocol}://localhost:{args.port}")

    # Get network interfaces - try multiple methods for cross-platform support
    network_ips = []

    # Method 1: hostname -I (Linux)
    try:
        result = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=1)
        if result.returncode == 0:
            ips = result.stdout.strip().split()
            for ip in ips:
                # Filter out loopback and docker bridges (172.17.x.x)
                if not ip.startswith("127.") and not ip.startswith("172.17."):
                    network_ips.append(ip)
    except Exception:
        pass

    # Method 2: Socket method (cross-platform fallback)
    if not network_ips:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            if ip and ip != "127.0.0.1":
                network_ips.append(ip)
        except Exception:
            pass

    # Display all found network IPs
    for ip in network_ips:
        logger.info(f"  Network: {protocol}://{ip}:{args.port}")

    logger.info("=" * 70)
    logger.info("")
    logger.info("Press Ctrl+C to stop")

    # Setup signal handlers for graceful shutdown
    def signal_handler(signum, frame):
        logger.info("\nReceived signal to terminate. Shutting down gracefully...")
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        web.run_app(app, host=args.host, port=args.port, ssl_context=ssl_context)
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
    except Exception as e:
        logger.error(f"Server error: {e}")


def stop():
    """Stop the running live-vlm-webui server"""
    import sys
    import time

    try:
        import psutil
    except ImportError:
        logger.error("psutil is required for the stop command")
        logger.error("Install it with: pip install live-vlm-webui[dev]")
        sys.exit(1)

    print("Stopping Live VLM WebUI server...")

    # Find and kill processes running live_vlm_webui.server
    found = False
    killed = []

    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            cmdline = proc.info.get("cmdline")
            if cmdline:
                cmdline_str = " ".join(cmdline)
                if "live_vlm_webui.server" in cmdline_str or "live-vlm-webui" in cmdline_str:
                    # Don't kill the stop command itself
                    if "stop" not in cmdline_str:
                        found = True
                        print(f"  Stopping process {proc.info['pid']}: {proc.info['name']}")
                        proc.terminate()
                        killed.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass

    if not found:
        print("✓ No running server found")
        return

    # Wait for graceful shutdown
    time.sleep(2)

    # Force kill if still running
    for proc in killed:
        try:
            if proc.is_running():
                print(f"  Force killing process {proc.pid}")
                proc.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    # Final verification
    time.sleep(1)
    still_running = False
    for proc in psutil.process_iter(["cmdline"]):
        try:
            cmdline = proc.info.get("cmdline")
            if cmdline:
                cmdline_str = " ".join(cmdline)
                if "live_vlm_webui.server" in cmdline_str or "live-vlm-webui" in cmdline_str:
                    if "stop" not in cmdline_str:
                        still_running = True
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass

    if still_running:
        print("❌ Failed to stop server")
        sys.exit(1)
    else:
        print("✓ Server stopped successfully")


if __name__ == "__main__":
    main()
