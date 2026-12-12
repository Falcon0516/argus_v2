import logging
import httpx
from typing import Dict, Any

from argus import config

logger = logging.getLogger(__name__)

async def detect(frame_b64: str, cam_id: str) -> Dict[str, Any]:
    """Call Roboflow Inference API for object detection."""
    api_key = config.ROBOFLOW_API_KEY
    model_id = config.ROBOFLOW_MODEL_ID
    
    if not api_key:
        logger.debug(f"Roboflow [{cam_id}]: No API key, returning mock data")
        return {"detections": []}

    url = f"https://detect.roboflow.com/{model_id}?api_key={api_key}"
    
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                url,
                data=frame_b64,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=2.0
            )
            
            if resp.status_code == 200:
                data = resp.json()
                detections = []
                for p in data.get("predictions", []):
                    # Roboflow returns x,y center and width, height.
                    # Convert to xyxy for consistency with other parts of the app.
                    x, y, w, h = p.get("x", 0), p.get("y", 0), p.get("width", 0), p.get("height", 0)
                    bbox = [x - w/2, y - h/2, x + w/2, y + h/2]
                    
                    detections.append({
                        "class_name": p.get("class", "object"),
                        "confidence": float(p.get("confidence", 0.0)),
                        "bbox": bbox
                    })
                return {"detections": detections}
            else:
                logger.warning(f"Roboflow returned {resp.status_code}: {resp.text}")
                return {"detections": []}
                
    except httpx.TimeoutException:
        logger.debug(f"Roboflow [{cam_id}]: Timeout")
        return {"detections": []}
    except Exception as e:
        logger.error(f"Roboflow [{cam_id}] error: {e}")
        return {"detections": []}
