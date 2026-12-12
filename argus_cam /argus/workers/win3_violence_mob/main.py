"""
Win3: Violence, Mob, and Weapon Detection
Run with: uvicorn argus.workers.win3_violence_mob.main:app --host 0.0.0.0 --port 8003
"""
import base64
import io
import logging

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# Usually, violence detection uses an action recognition model (e.g. SlowFast, ResNet-3D)
# or a specific custom YOLO model trained on fighting/weapons.
_ML_AVAILABLE = False


app = FastAPI(title="Argus Win3 - Violence & Mob")


class FrameRequest(BaseModel):
    frame_b64: str
    cam_id: str
    frame_no: int


def decode_image(b64_str: str) -> np.ndarray:
    try:
        raw = base64.b64decode(b64_str)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image decode error: {e}")


@app.post("/detect/violence", response_model=dict)
async def detect_violence(req: FrameRequest):
    img = decode_image(req.frame_b64)
    score = 0.0
    
    if not _ML_AVAILABLE:
        # Mock spike in violence score every 100 frames
        if req.frame_no % 100 == 0:
            score = 0.85
            
    return {"cam_id": req.cam_id, "frame_no": req.frame_no, "violence_score": score}


@app.post("/detect/mob", response_model=dict)
async def detect_mob(req: FrameRequest):
    img = decode_image(req.frame_b64)
    crowd_count = 0
    mob_score = 0.0
    
    if not _ML_AVAILABLE:
        # Mock crowd spike every 200 frames
        if req.frame_no % 200 == 0:
            crowd_count = 15
            mob_score = 0.90
            
    return {"cam_id": req.cam_id, "frame_no": req.frame_no, "mob_score": mob_score, "crowd_count": crowd_count}


@app.get("/health")
async def health():
    return {"status": "ok", "ml_available": _ML_AVAILABLE}
