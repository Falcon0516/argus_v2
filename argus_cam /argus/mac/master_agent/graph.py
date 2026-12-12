"""Frame processing entry point — routes frames to the camera agent."""
import asyncio
import logging
import time
from typing import Dict, Any

from argus.mac.master_agent.camera_agent import get_camera_agent
from argus.mac.event_tracker.tracker import get_tracker

logger = logging.getLogger(__name__)

# Track if the tracker has been initialized
_tracker_initialized = False


async def _ensure_tracker():
    """Ensure the EventTracker is initialized."""
    global _tracker_initialized
    if not _tracker_initialized:
        tracker = get_tracker()
        await tracker.start()
        _tracker_initialized = True


async def process_frame(cam_id: str, frame_b64: str, frame_no: int, custom_prompt: str = None, vlm_service: Any = None, rtsp_url: str = "") -> dict:
    """
    Process a single frame through the camera agent pipeline.

    Args:
        cam_id: Camera identifier
        frame_b64: Base64-encoded JPEG frame
        frame_no: Frame sequence number
        custom_prompt: Optional custom prompt to override the default
        vlm_service: Optional initialized VLMService instance to bypass config
        rtsp_url: Optional stream URL to pass down to dashboards

    Returns:
        dict with cam_id, threat_level, reasons, models_skipped
    """
    await _ensure_tracker()

    # Check for active investigation in Redis
    investigation_active = False
    investigation_brief = None
    try:
        import redis.asyncio as aioredis
        r = aioredis.Redis(host="localhost", port=6379, decode_responses=True)
        brief_json = await r.get("argus:investigation:active")
        await r.close()
        if brief_json:
            import json
            investigation_brief = json.loads(brief_json)
            investigation_active = True
    except Exception:
        pass  # Redis not available, no investigation tracking

    # Build initial state
    initial_state: Dict[str, Any] = {
        "cam_id": cam_id,
        "rtsp_url": rtsp_url,
        "frame_ts": time.time(),
        "frame_b64": frame_b64,
        "frame_no": frame_no,
        "custom_prompt": custom_prompt,
        "vlm_service": vlm_service,
        "vlm_description": "",
        "vlm_keywords": [],
        "yolo_detections": [],
        "plates_detected": [],
        "faces_detected": [],
        "violence_score": 0.0,
        "mob_score": 0.0,
        "crowd_count": 0,
        "threat_level": "none",
        "threat_reasons": [],
        "active_tracks": {},
        "events_to_log": [],
        "models_skipped": [],
        "investigation_active": investigation_active,
        "investigation_brief": investigation_brief,
    }

    # Get or create the camera agent
    agent = get_camera_agent(cam_id)

    # Run the agent
    try:
        result = await agent.ainvoke(initial_state)
        
        # Publish full state to Redis for the Presentation Dashboard
        try:
            import redis.asyncio as aioredis
            import json
            r = aioredis.Redis(host="localhost", port=6379)
            # Remove non-serializable objects
            pub_state = dict(result)
            pub_state.pop("investigation_brief", None)
            pub_state.pop("vlm_service", None)
            await r.publish("argus:agent:state", json.dumps(pub_state))
            await r.close()
        except Exception as e:
            logger.warning(f"Failed to publish agent state to Redis: {e}")
            
        return {
            "cam_id": cam_id,
            "threat_level": result.get("threat_level", "none"),
            "reasons": result.get("threat_reasons", []),
            "models_skipped": result.get("models_skipped", []),
            "vlm_description": result.get("vlm_description", "")[:200],
            "yolo_data": {
                "count": len(result.get("yolo_detections", [])),
                "detections": result.get("yolo_detections", [])[:5],
                "plates": [p.get("text", "") for p in result.get("plates_detected", [])],
            },
            "face_data": {
                "count": len(result.get("faces_detected", [])),
                "matches": [{"name": f.get("name", "Unknown")} for f in result.get("faces_detected", [])],
            },
            "violence_score": result.get("violence_score", 0.0),
            "mob_score": result.get("mob_score", 0.0),
            "crowd_count": result.get("crowd_count", 0),
        }
    except Exception as e:
        logger.error(f"Camera agent error [{cam_id}]: {e}", exc_info=True)
        return {
            "cam_id": cam_id,
            "threat_level": "none",
            "reasons": [f"Agent error: {str(e)[:100]}"],
            "models_skipped": ["all"],
            "vlm_description": "",
        }
