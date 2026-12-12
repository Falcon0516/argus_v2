import logging
import asyncio
import json
from typing import Dict, Any

from argus import config

logger = logging.getLogger(__name__)

try:
    from google import genai
    from google.genai import types
    _GEMINI_AVAILABLE = True
except ImportError:
    _GEMINI_AVAILABLE = False
    logger.warning("google-genai not installed. Gemini threat analysis will be skipped.")

async def analyze(frame_b64: str, cam_id: str) -> Dict[str, Any]:
    """Call Google Gemini 2.0 Flash for threat analysis (violence/mob)."""
    api_key = config.GEMINI_API_KEY
    model = config.GEMINI_MODEL
    
    if not api_key or not _GEMINI_AVAILABLE:
        logger.debug(f"Gemini [{cam_id}]: No API key or genai not installed, returning mock data")
        return {"violence_score": 0.0, "mob_score": 0.0, "crowd_count": 0}

    try:
        # We need to run synchronous genai calls in an executor for now, or use async if supported
        loop = asyncio.get_event_loop()
        
        def _run_gemini():
            client = genai.Client(api_key=api_key)
            prompt = (
                "Analyze this surveillance frame for potential threats. "
                "1. Give a violence_score from 0.0 to 1.0 (where 1.0 is active physical fighting, weapons drawn, or severe danger). "
                "2. Count the number of people to estimate crowd_count. "
                "3. Give a mob_score from 0.0 to 1.0 (where 1.0 is a chaotic, dense, aggressive mob). "
                "Output as strict JSON with keys: violence_score (float), mob_score (float), crowd_count (int)."
            )
            
            response = client.models.generate_content(
                model=model,
                contents=[
                    types.Part.from_bytes(data=frame_b64, mime_type='image/jpeg'),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
            
            text = response.text
            # It should be JSON
            data = json.loads(text)
            return {
                "violence_score": float(data.get("violence_score", 0.0)),
                "mob_score": float(data.get("mob_score", 0.0)),
                "crowd_count": int(data.get("crowd_count", 0))
            }
            
        result = await loop.run_in_executor(None, _run_gemini)
        return result

    except Exception as e:
        logger.error(f"Gemini [{cam_id}] error: {e}")
        return {"violence_score": 0.0, "mob_score": 0.0, "crowd_count": 0}
