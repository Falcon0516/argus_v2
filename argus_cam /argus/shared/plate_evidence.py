"""License plate evidence capture — save plate images, analyze vehicle color & size."""
import base64
import io
import logging
import os
import time
import json
import hashlib
from typing import Dict, Any, Optional, Tuple, List
from collections import Counter

from argus import config

logger = logging.getLogger(__name__)

# Human-readable color mapping (HSV-based)
COLOR_NAMES = {
    "red": (0, 15),
    "orange": (15, 30),
    "yellow": (30, 45),
    "lime": (45, 75),
    "green": (75, 150),
    "cyan": (150, 180),
    "blue": (180, 250),
    "purple": (250, 290),
    "pink": (290, 330),
    "red": (330, 360),
}

# Size categories based on vehicle-to-plate ratio
SIZE_CATEGORIES = {
    "motorcycle": (0, 0.02),
    "compact": (0.02, 0.05),
    "sedan": (0.05, 0.09),
    "suv": (0.09, 0.15),
    "truck": (0.15, 1.0),
}


def _ensure_plate_evidence_dir() -> str:
    """Create and return the plate evidence directory."""
    plate_dir = os.path.join(config.EVIDENCE_DIR, "plates")
    os.makedirs(plate_dir, exist_ok=True)
    return plate_dir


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
        logger.warning("PIL/numpy not available for plate evidence processing")
        return None, None


def analyze_vehicle_color(frame_b64: str, plate_bbox: List[float]) -> Dict[str, Any]:
    """
    Analyze the dominant vehicle color by sampling pixels around the license plate.

    Strategy: Sample the region ABOVE the plate (which is typically the car body),
    then use simple color frequency analysis to find the dominant color.

    Returns:
        {"color_name": "blue", "rgb": [45, 80, 180], "hex": "#2D50B4", "confidence": 0.7}
    """
    try:
        import numpy as np

        _, arr = _decode_frame(frame_b64)
        if arr is None:
            return {"color_name": "unknown", "rgb": [128, 128, 128], "hex": "#808080", "confidence": 0.0}

        h, w = arr.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in plate_bbox]

        # Sample region: expand above and to the sides of the plate
        plate_w = x2 - x1
        plate_h = y2 - y1

        # Vehicle body is typically above the plate
        sample_x1 = max(0, x1 - plate_w)
        sample_x2 = min(w, x2 + plate_w)
        sample_y1 = max(0, y1 - plate_h * 4)  # Go up 4x plate height
        sample_y2 = max(0, y1 - int(plate_h * 0.5))  # Stop just above plate

        if sample_y2 <= sample_y1:
            # Plate is at top of frame, sample below instead
            sample_y1 = min(h, y2 + int(plate_h * 0.5))
            sample_y2 = min(h, y2 + plate_h * 4)

        if sample_y2 <= sample_y1 or sample_x2 <= sample_x1:
            return {"color_name": "unknown", "rgb": [128, 128, 128], "hex": "#808080", "confidence": 0.0}

        region = arr[sample_y1:sample_y2, sample_x1:sample_x2]

        if region.size == 0:
            return {"color_name": "unknown", "rgb": [128, 128, 128], "hex": "#808080", "confidence": 0.0}

        # Reshape to list of pixels
        pixels = region.reshape(-1, 3)

        # Remove very dark (shadows) and very bright (reflections) pixels
        brightness = pixels.mean(axis=1)
        mask = (brightness > 30) & (brightness < 240)
        filtered = pixels[mask]

        if len(filtered) < 10:
            filtered = pixels

        # Find dominant color using simple averaging of most common color range
        avg_color = filtered.mean(axis=0).astype(int)
        r, g, b = int(avg_color[0]), int(avg_color[1]), int(avg_color[2])

        # Determine color name
        color_name = _rgb_to_name(r, g, b)

        # Calculate confidence based on color variance (lower variance = higher confidence)
        variance = filtered.std(axis=0).mean()
        confidence = max(0.1, min(1.0, 1.0 - (variance / 128.0)))

        hex_color = f"#{r:02X}{g:02X}{b:02X}"

        return {
            "color_name": color_name,
            "rgb": [r, g, b],
            "hex": hex_color,
            "confidence": round(confidence, 2),
        }

    except Exception as e:
        logger.error(f"Vehicle color analysis failed: {e}")
        return {"color_name": "unknown", "rgb": [128, 128, 128], "hex": "#808080", "confidence": 0.0}


def _rgb_to_name(r: int, g: int, b: int) -> str:
    """Convert RGB to a human-readable color name."""
    # Check for achromatic colors first
    max_c = max(r, g, b)
    min_c = min(r, g, b)
    saturation = (max_c - min_c) / max(max_c, 1)
    brightness = (r + g + b) / 3

    if brightness < 40:
        return "black"
    if brightness > 210 and saturation < 0.15:
        return "white"
    if saturation < 0.12:
        if brightness < 100:
            return "dark gray"
        elif brightness < 170:
            return "gray"
        else:
            return "silver"

    # Convert to HSV-like hue
    if max_c == min_c:
        hue = 0
    elif max_c == r:
        hue = 60 * ((g - b) / (max_c - min_c)) % 360
    elif max_c == g:
        hue = 60 * ((b - r) / (max_c - min_c)) + 120
    else:
        hue = 60 * ((r - g) / (max_c - min_c)) + 240

    if hue < 0:
        hue += 360

    # Map hue to color name
    if hue < 15 or hue >= 345:
        return "red"
    elif hue < 35:
        return "orange"
    elif hue < 55:
        return "yellow"
    elif hue < 80:
        return "lime green"
    elif hue < 160:
        return "green"
    elif hue < 195:
        return "cyan"
    elif hue < 260:
        return "blue"
    elif hue < 290:
        return "purple"
    elif hue < 345:
        return "pink"

    return "unknown"


def estimate_vehicle_size(plate_bbox: List[float], frame_width: int, frame_height: int) -> str:
    """
    Estimate vehicle size category from the plate bounding box proportion.

    Smaller plates relative to frame = farther away / larger vehicle.
    Larger plates relative to frame = closer / smaller vehicle.
    """
    x1, y1, x2, y2 = plate_bbox
    plate_area = (x2 - x1) * (y2 - y1)
    frame_area = frame_width * frame_height

    if frame_area == 0:
        return "unknown"

    ratio = plate_area / frame_area

    # Larger ratio means plate is closer/bigger in frame
    # This is a rough heuristic
    if ratio > 0.02:
        return "compact"  # Close to camera = likely small vehicle
    elif ratio > 0.008:
        return "sedan"
    elif ratio > 0.003:
        return "SUV/large"
    else:
        return "truck/distant"


async def save_plate_evidence(
    frame_b64: str,
    cam_id: str,
    plate_text: str,
    plate_bbox: List[float],
    confidence: float,
    frame_no: int,
    vlm_service: Any = None,
) -> Optional[Dict[str, Any]]:
    """
    Save plate evidence: full frame, cropped vehicle, and plate crop.

    Returns metadata dict with file paths and analysis results, or None on failure.
    """
    try:
        img, arr = _decode_frame(frame_b64)
        if img is None:
            return None

        plate_dir = _ensure_plate_evidence_dir()
        ts = int(time.time())
        ts_ms = int(time.time() * 1000)
        safe_plate = plate_text.replace(" ", "_").replace("/", "-")
        base_name = f"{cam_id}_{safe_plate}_{ts}"

        h, w = arr.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in plate_bbox]

        # 1. Save full frame
        full_path = os.path.join(plate_dir, f"{base_name}_full.jpg")
        raw = base64.b64decode(frame_b64)
        with open(full_path, "wb") as f:
            f.write(raw)

        # 2. Crop vehicle (expand plate bbox 3x for full vehicle visibility)
        plate_w = x2 - x1
        plate_h = y2 - y1
        expand_x = plate_w * 3
        expand_y_up = plate_h * 6    # More room above (vehicle body)
        expand_y_down = plate_h * 2  # Less room below

        veh_x1 = max(0, x1 - expand_x)
        veh_y1 = max(0, y1 - expand_y_up)
        veh_x2 = min(w, x2 + expand_x)
        veh_y2 = min(h, y2 + expand_y_down)

        vehicle_crop = img.crop((veh_x1, veh_y1, veh_x2, veh_y2))
        vehicle_path = os.path.join(plate_dir, f"{base_name}_vehicle.jpg")
        vehicle_crop.save(vehicle_path, "JPEG", quality=90)

        # 3. Crop plate only
        plate_pad = 5
        p_x1 = max(0, x1 - plate_pad)
        p_y1 = max(0, y1 - plate_pad)
        p_x2 = min(w, x2 + plate_pad)
        p_y2 = min(h, y2 + plate_pad)

        plate_crop = img.crop((p_x1, p_y1, p_x2, p_y2))
        plate_crop_path = os.path.join(plate_dir, f"{base_name}_plate.jpg")
        plate_crop.save(plate_crop_path, "JPEG", quality=95)

        # 4. Analyze vehicle color
        color_info = analyze_vehicle_color(frame_b64, plate_bbox)

        # 5. Estimate vehicle size
        vehicle_size = estimate_vehicle_size(plate_bbox, w, h)

        # 6. VLM Description
        vehicle_description = ""
        if vlm_service is not None:
            prompt = "Describe the vehicle in this image concisely in 5-10 words (e.g. 'A black SUV', 'A white Sedan'). Do not mention the license plate."
            try:
                vehicle_description = await vlm_service.analyze_image(vehicle_crop, prompt)
            except Exception as e:
                logger.error(f"VLM vehicle description failed: {e}")

        # 7. Compute hash
        sha256 = hashlib.sha256(raw).hexdigest()

        metadata = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts)),
            "timestamp_unix": ts,
            "cam_id": cam_id,
            "plate_text": plate_text,
            "confidence": round(confidence, 3),
            "frame_no": frame_no,
            "vehicle_color": color_info["color_name"],
            "vehicle_color_hex": color_info["hex"],
            "vehicle_color_rgb": color_info["rgb"],
            "color_confidence": color_info["confidence"],
            "vehicle_size": vehicle_size,
            "vehicle_description": vehicle_description,
            "bbox": [x1, y1, x2, y2],
            "frame_dimensions": [w, h],
            "full_frame_path": os.path.basename(full_path),
            "vehicle_crop_path": os.path.basename(vehicle_path),
            "plate_crop_path": os.path.basename(plate_crop_path),
            "evidence_hash": sha256[:16],
        }

        # Save metadata JSON
        meta_path = os.path.join(plate_dir, f"{base_name}_meta.json")
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(
            f"Plate evidence saved: {plate_text} ({color_info['color_name']} {vehicle_size}) "
            f"→ {plate_dir}"
        )

        return metadata

    except Exception as e:
        logger.error(f"Failed to save plate evidence: {e}", exc_info=True)
        return None
