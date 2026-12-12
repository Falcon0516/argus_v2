"""
Win1: YOLOv8 Object Detection & License Plate Recognition
Run with: uvicorn argus.workers.win1_yolo_lpr.main:app --host 0.0.0.0 --port 8001
"""
import base64
import io
import logging

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel
from typing import List, Optional

logger = logging.getLogger(__name__)

# --- Model setup (mocked until ultralytics/easyocr are installed on Windows) ---
try:
    from ultralytics import YOLO
    import easyocr
    _YOLO_AVAILABLE = True
    # In production, specify path: YOLO("yolov8n.pt")
    # yolo_model = YOLO("yolov8n.pt")
    # reader = easyocr.Reader(['en'], gpu=True)
except ImportError:
    _YOLO_AVAILABLE = False
    logger.warning("Ultralytics or EasyOCR not installed. Running in mock mode.")


app = FastAPI(title="Argus Win1 - YOLO & LPR")


class FrameRequest(BaseModel):
    frame_b64: str
    cam_id: str
    frame_no: int


class Detection(BaseModel):
    class_name: str
    confidence: float
    bbox: List[float]


class PlateDetection(BaseModel):
    text: str
    confidence: float
    bbox: List[float]


def decode_image(b64_str: str) -> np.ndarray:
    try:
        raw = base64.b64decode(b64_str)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        # Convert to OpenCV BGR
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image decode error: {e}")


@app.post("/detect/objects", response_model=dict)
async def detect_objects(req: FrameRequest):
    img = decode_image(req.frame_b64)
    detections = []
    
    if _YOLO_AVAILABLE:
        # results = yolo_model(img, verbose=False)
        # for r in results:
        #     for box in r.boxes:
        #         cls_id = int(box.cls[0])
        #         conf = float(box.conf[0])
        #         name = yolo_model.names[cls_id]
        #         xyxy = box.xyxy[0].tolist()
        #         detections.append({"class_name": name, "confidence": conf, "bbox": xyxy})
        pass
    else:
        # Mock detection for testing pipeline
        if req.frame_no % 30 == 0:
            detections.append({"class_name": "person", "confidence": 0.85, "bbox": [10, 10, 100, 200]})
    
    return {"cam_id": req.cam_id, "frame_no": req.frame_no, "detections": detections}


@app.post("/detect/plates", response_model=dict)
async def detect_plates(req: FrameRequest):
    img = decode_image(req.frame_b64)
    plates = []
    
    if _YOLO_AVAILABLE:
        # gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # result = reader.readtext(gray)
        # for (bbox, text, prob) in result:
        #     # Format bbox from easyocr coordinates
        #     flat_bbox = [bbox[0][0], bbox[0][1], bbox[2][0], bbox[2][1]]
        #     plates.append({"text": text, "confidence": prob, "bbox": flat_bbox})
        pass
    else:
        # Mock plate every 50 frames to trigger watchlist logic
        if req.frame_no % 50 == 0:
            plates.append({"text": "MH12AB1234", "confidence": 0.92, "bbox": [50, 50, 150, 80]})
            
    return {"cam_id": req.cam_id, "frame_no": req.frame_no, "plates": plates}


@app.get("/health")
async def health():
    return {"status": "ok", "yolo_available": _YOLO_AVAILABLE}
