"""Dashboard WebSocket handler — streams events to the web dashboard."""
import asyncio
import json
import logging
from typing import Set

from fastapi import WebSocket, WebSocketDisconnect

from argus import config

logger = logging.getLogger(__name__)

# Active dashboard WebSocket connections
_connections: Set[WebSocket] = set()


async def dashboard_ws_endpoint(websocket: WebSocket):
    """WebSocket endpoint that streams events from Redis pub/sub to the dashboard."""
    await websocket.accept()
    _connections.add(websocket)
    logger.info(f"Dashboard WS connected. Total: {len(_connections)}")

    try:
        import redis.asyncio as aioredis
        r = aioredis.Redis(host=config.REDIS_HOST, port=config.REDIS_PORT,
                           decode_responses=True)
        pubsub = r.pubsub()
        await pubsub.subscribe("argus:events:new")

        # Send initial data
        try:
            from argus.mac.event_tracker.tracker import get_tracker
            tracker = get_tracker()
            data = await tracker.get_dashboard_data()
            await websocket.send_json({"type": "initial", "data": data})
        except Exception as e:
            logger.warning(f"Could not send initial data: {e}")

        # Stream events
        while True:
            message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
            if message and message["type"] == "message":
                try:
                    event_data = json.loads(message["data"])
                    await websocket.send_json({"type": "event", "data": event_data})
                except Exception as e:
                    logger.error(f"WS send error: {e}")
                    break

            # Also check for client messages (keepalive/commands)
            try:
                # Non-blocking receive with short timeout
                data = await asyncio.wait_for(websocket.receive_text(), timeout=0.1)
                # Handle client commands if needed
            except asyncio.TimeoutError:
                pass
            except WebSocketDisconnect:
                break

    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"Dashboard WS error: {e}")
    finally:
        _connections.discard(websocket)
        logger.info(f"Dashboard WS disconnected. Total: {len(_connections)}")
        try:
            await pubsub.unsubscribe()
            await r.close()
        except Exception:
            pass


async def presentation_ws_endpoint(websocket: WebSocket):
    """WebSocket endpoint that streams full agent state to the presentation dashboard."""
    await websocket.accept()
    logger.info("Presentation WS connected")

    try:
        import redis.asyncio as aioredis
        r = aioredis.Redis(host=config.REDIS_HOST, port=config.REDIS_PORT, decode_responses=True)
        pubsub = r.pubsub()
        await pubsub.subscribe("argus:agent:state")

        # Send initial configuration with actual camera URLs for smooth streaming
        try:
            cameras = [{"cam_id": c["cam_id"], "rtsp_url": c["rtsp_url"]} for c in config.CAMERAS]
            await websocket.send_json({"type": "config", "cameras": cameras})
        except Exception as e:
            logger.warning(f"Could not send config: {e}")

        while True:
            message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
            if message and message["type"] == "message":
                try:
                    state_data = json.loads(message["data"])
                    await websocket.send_json({"type": "agent_state", "data": state_data})
                except Exception as e:
                    logger.error(f"Presentation WS send error: {e}")
                    break

            try:
                await asyncio.wait_for(websocket.receive_text(), timeout=0.1)
            except asyncio.TimeoutError:
                pass
            except WebSocketDisconnect:
                break

    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"Presentation WS error: {e}")
    finally:
        logger.info("Presentation WS disconnected")
        try:
            await pubsub.unsubscribe()
            await r.close()
        except Exception:
            pass


async def broadcast_to_dashboards(data: dict) -> None:
    """Broadcast a message to all connected dashboard WebSockets."""
    dead = set()
    for ws in _connections:
        try:
            await ws.send_json(data)
        except Exception:
            dead.add(ws)
    _connections.difference_update(dead)
