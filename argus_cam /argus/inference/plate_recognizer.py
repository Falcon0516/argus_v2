import logging
import httpx
from typing import Dict, Any

from argus import config

logger = logging.getLogger(__name__)

async def detect(frame_b64: str, cam_id: str) -> Dict[str, Any]:
    """Call Plate Recognizer API for LPR."""
    token = config.PLATE_RECOGNIZER_TOKEN
    
    if not token:
        logger.debug(f"Plate Recognizer [{cam_id}]: No token, returning mock data")
        return {"plates": []}

    url = "https://api.platerecognizer.com/v1/plate-reader/"
    
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                url,
                data={"upload": f"data:image/jpeg;base64,{frame_b64}"},
                headers={"Authorization": f"Token {token}"},
                timeout=3.0
            )
            
            if resp.status_code in (200, 201):
                data = resp.json()
                plates = []
                for res in data.get("results", []):
                    bbox = res.get("box", {})
                    plates.append({
                        "text": res.get("plate", "").upper(),
                        "confidence": float(res.get("score", 0.0)),
                        "bbox": [bbox.get("xmin", 0), bbox.get("ymin", 0), bbox.get("xmax", 0), bbox.get("ymax", 0)]
                    })
                return {"plates": plates}
            else:
                logger.warning(f"Plate Recognizer returned {resp.status_code}: {resp.text}")
                return {"plates": []}
                
    except httpx.TimeoutException:
        logger.debug(f"Plate Recognizer [{cam_id}]: Timeout")
        return {"plates": []}
    except Exception as e:
        logger.error(f"Plate Recognizer [{cam_id}] error: {e}")
        return {"plates": []}
