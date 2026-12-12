"""Face evidence capture — save full frame and cropped face images."""
import base64
import io
import logging
import os
import time
import json
import hashlib
from typing import Dict, Any, Optional, List

from argus import config

logger = logging.getLogger(__name__)


def _ensure_face_evidence_dir() -> str:
    """Create and return the face evidence directory."""
    face_dir = os.path.join(config.EVIDENCE_DIR, "faces")
    os.makedirs(face_dir, exist_ok=True)
    return face_dir


def _decode_frame(frame_b64: str):
    """Decode base64 frame to PIL Image and numpy array."""
    try:
        from PIL import Image
        import numpy as np

        raw = base64.b64decode(frame_b64)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        arr = np.array(img)
        return img, arr
    except ImportError:
        logger.warning("PIL/numpy not available for face evidence processing")
        return None, None


def estimate_face_size(face_bbox: List[float], frame_width: int, frame_height: int) -> str:
    """Estimate face size category from the bounding box proportion."""
    x1, y1, x2, y2 = face_bbox
    face_area = (x2 - x1) * (y2 - y1)
    frame_area = frame_width * frame_height

    if frame_area == 0:
        return "unknown"

    ratio = face_area / frame_area

    if ratio > 0.05:
        return "close-up"
    elif ratio > 0.01:
        return "medium"
    else:
        return "distant"


async def save_face_evidence(
    frame_b64: str,
    cam_id: str,
    face_name: str,
    face_bbox: List[float],
    confidence: float,
    frame_no: int,
    vlm_service: Any = None,
) -> Optional[Dict[str, Any]]:
    """
    Save face evidence: full frame and cropped face.

    Returns metadata dict with file paths and analysis results, or None on failure.
    """
    try:
        img, arr = _decode_frame(frame_b64)
        if img is None:
            return None

        face_dir = _ensure_face_evidence_dir()
        ts = int(time.time())
        safe_name = face_name.replace(" ", "_").replace("/", "-")
        base_name = f"{cam_id}_{safe_name}_{ts}"

        h, w = arr.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in face_bbox]

        # 1. Save full frame
        full_path = os.path.join(face_dir, f"{base_name}_full.jpg")
        raw = base64.b64decode(frame_b64)
        with open(full_path, "wb") as f:
            f.write(raw)

        # 2. Crop face (expand bbox slightly for context)
        face_w = x2 - x1
        face_h = y2 - y1
        expand_x = int(face_w * 0.4)
        expand_y = int(face_h * 0.4)

        f_x1 = max(0, x1 - expand_x)
        f_y1 = max(0, y1 - expand_y)
        f_x2 = min(w, x2 + expand_x)
        f_y2 = min(h, y2 + expand_y)

        face_crop = img.crop((f_x1, f_y1, f_x2, f_y2))
        face_crop_path = os.path.join(face_dir, f"{base_name}_face.jpg")
        face_crop.save(face_crop_path, "JPEG", quality=95)

        # 3. Estimate face size
        face_size = estimate_face_size(face_bbox, w, h)

        # 4. VLM Description
        face_description = ""
        if vlm_service is not None:
            prompt = "Describe the person in this image concisely in 1-2 sentences. Mention apparent gender, skin tone, hair color, and clothing if visible."
            try:
                face_description = await vlm_service.analyze_image(face_crop, prompt)
            except Exception as e:
                logger.error(f"VLM face description failed: {e}")

        # 5. Compute hash
        sha256 = hashlib.sha256(raw).hexdigest()

        metadata = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts)),
            "timestamp_unix": ts,
            "cam_id": cam_id,
            "face_name": face_name,
            "confidence": round(confidence, 3),
            "frame_no": frame_no,
            "face_size": face_size,
            "face_description": face_description,
            "bbox": [x1, y1, x2, y2],
            "frame_dimensions": [w, h],
            "full_frame_path": os.path.basename(full_path),
            "face_crop_path": os.path.basename(face_crop_path),
            "evidence_hash": sha256[:16],
        }

        # Save metadata JSON
        meta_path = os.path.join(face_dir, f"{base_name}_meta.json")
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(
            f"Face evidence saved: {face_name} ({face_size}) "
            f"→ {face_dir}"
        )

        return metadata

    except Exception as e:
        logger.error(f"Failed to save face evidence: {e}", exc_info=True)
        return None
