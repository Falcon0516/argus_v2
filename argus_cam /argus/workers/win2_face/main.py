"""
Win2: InsightFace Face Detection & Recognition
Run with: uvicorn argus.workers.win2_face.main:app --host 0.0.0.0 --port 8002
"""
import base64
import io
import logging

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel
from typing import List

logger = logging.getLogger(__name__)

try:
    from insightface.app import FaceAnalysis
    _FACE_AVAILABLE = True
    # app_face = FaceAnalysis(name='buffalo_l')
    # app_face.prepare(ctx_id=0, det_size=(640, 640))
except ImportError:
    _FACE_AVAILABLE = False
    logger.warning("InsightFace not installed. Running in mock mode.")


app = FastAPI(title="Argus Win2 - Face Detection")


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


@app.post("/detect/faces", response_model=dict)
async def detect_faces(req: FrameRequest):
    img = decode_image(req.frame_b64)
    faces_out = []
    
    if _FACE_AVAILABLE:
        # faces = app_face.get(img)
        # for face in faces:
        #     faces_out.append({
        #         "bbox": face.bbox.tolist(),
        #         "det_score": float(face.det_score),
        #         "embedding": face.embedding.tolist()
        #     })
        pass
    else:
        # Mock face every 40 frames
        if req.frame_no % 40 == 0:
            faces_out.append({
                "bbox": [200, 100, 250, 150],
                "det_score": 0.95,
                "embedding": [0.1] * 512
            })
            
    return {"cam_id": req.cam_id, "frame_no": req.frame_no, "faces": faces_out}


@app.get("/health")
async def health():
    return {"status": "ok", "face_available": _FACE_AVAILABLE}
