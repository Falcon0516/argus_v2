"""Base VLM node — sends frame to the VLM for scene description."""
import base64
import io
import logging
from typing import Any, Dict

from PIL import Image

from argus import config
from argus.mac.master_agent.state import CameraState

logger = logging.getLogger(__name__)

# Suspicious keywords to extract from VLM response
SUSPICIOUS_KEYWORDS = [
    "weapon", "gun", "knife", "fight", "fire", "smoke", "crowd",
    "suspicious", "running", "fall", "accident", "break", "theft",
    "blood", "assault", "robbery", "intrusion", "explosion", "panic",
]

# Dictionary to hold independent VLMService instances for each camera (to prevent rate limits)
_vlm_services = {}

def _get_vlm_service(cam_id: str):
    """Lazy-init a dedicated VLM service instance per camera."""
    if cam_id not in _vlm_services:
        try:
            # Find camera config to get its specific API key
            cam_api_key = config.VLM_API_KEY
            for c in config.CAMERAS:
                if c["cam_id"] == cam_id:
                    cam_api_key = c.get("api_key", config.VLM_API_KEY)
                    break
                    
            from live_vlm_webui.vlm_service import VLMService
            _vlm_services[cam_id] = VLMService(
                model=config.VLM_MODEL,
                api_base=config.VLM_API_BASE,
                api_key=cam_api_key,
                prompt=config.VLM_PROMPT_ARGUS,
            )
            logger.info(f"VLM service initialized for {cam_id}: model={config.VLM_MODEL}, api={config.VLM_API_BASE}")
        except Exception as e:
            logger.error(f"Failed to initialize VLM service for {cam_id}: {e}")
            return None
    return _vlm_services[cam_id]


def _extract_keywords(text: str) -> list:
    """Extract suspicious keywords from VLM response text."""
    text_lower = text.lower()
    return [kw for kw in SUSPICIOUS_KEYWORDS if kw in text_lower]


async def run(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    VLM node: analyze frame and extract scene description + keywords.

    Reads: frame_b64
    Writes: vlm_description, vlm_keywords
    """
    try:
        cam_id = state.get("cam_id", "default")
        
        # Use dynamic VLM service passed from UI if available, else fallback to hardcoded config
        vlm = state.get("vlm_service")
        if not vlm:
            vlm = _get_vlm_service(cam_id)
            
        if vlm is None:
            state["vlm_description"] = "VLM unavailable"
            state["vlm_keywords"] = []
            if "models_skipped" not in state:
                state["models_skipped"] = []
            state["models_skipped"] = list(state["models_skipped"]) + ["vlm"]
            return state

        # Decode base64 frame to PIL Image
        frame_bytes = base64.b64decode(state["frame_b64"])
        pil_image = Image.open(io.BytesIO(frame_bytes))

        # Check for custom prompt
        custom_prompt = state.get("custom_prompt")

        # Call VLM
        description = await vlm.analyze_image(pil_image, prompt=custom_prompt)

        # Extract keywords
        keywords = _extract_keywords(description)

        state["vlm_description"] = description
        state["vlm_keywords"] = keywords

        logger.debug(f"VLM [{state['cam_id']}]: {description[:100]}... keywords={keywords}")

    except Exception as e:
        logger.error(f"VLM node error: {e}", exc_info=True)
        state["vlm_description"] = "VLM unavailable"
        state["vlm_keywords"] = []
        if "models_skipped" not in state:
            state["models_skipped"] = []
        state["models_skipped"] = list(state["models_skipped"]) + ["vlm"]

    return state
