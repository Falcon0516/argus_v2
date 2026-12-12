import logging
import base64
import io
import cv2
import numpy as np
from PIL import Image
from typing import Dict, Any

logger = logging.getLogger(__name__)

# Load OpenCV's built-in face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def decode_image(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    # OpenCV uses BGR
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

async def detect(frame_b64: str, cam_id: str) -> Dict[str, Any]:
    """Local face detection using OpenCV Haar Cascades."""
    try:
        import asyncio
        loop = asyncio.get_event_loop()
        
        def _run_cv2():
            img = decode_image(frame_b64)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )
            
            faces_out = []
            for (x, y, w, h) in faces:
                faces_out.append({
                    "bbox": [int(x), int(y), int(x + w), int(y + h)],
                    "det_score": 0.9,  # Haar doesn't give confidence scores
                    "embedding": []
                })
            return faces_out

        faces = await loop.run_in_executor(None, _run_cv2)
        return {"faces": faces}

    except Exception as e:
        logger.error(f"Face detector [{cam_id}] error: {e}")
        return {"faces": []}
