"""Media crop storage and archival for surveillance detections."""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("argus.storage.media")


class MediaManager:
    """Manages saving and retrieving image crops of detected suspects, faces, and vehicles."""

    def __init__(self, media_dir: str | Path | None = None):
        if media_dir is None:
            media_dir = os.environ.get("ARGUS_MEDIA_DIR", "data/media/crops")
        self.media_dir = Path(media_dir).resolve()
        self.media_dir.mkdir(parents=True, exist_ok=True)
        log.info(f"MediaManager initialized with crop directory: {self.media_dir}")

    def save_crop(
        self,
        frame: np.ndarray,
        bbox: tuple[float, float, float, float] | list[float] | None,
        prefix: str = "crop",
    ) -> str | None:
        """Crop the bounding box region from the frame and save it as a JPEG.

        Args:
            frame: Full BGR video frame.
            bbox: (x1, y1, x2, y2) in pixel coordinates.
            prefix: Filename prefix (e.g. 'face', 'person', 'car', 'plate').

        Returns:
            Relative web URI (e.g. '/api/argus/media/crops/person_a1b2c3.jpg') or None if failed.
        """
        if frame is None or frame.size == 0:
            return None

        h, w = frame.shape[:2]
        if bbox:
            x1, y1, x2, y2 = bbox
            # Clamp to frame bounds
            x1 = max(0, min(int(x1), w - 1))
            y1 = max(0, min(int(y1), h - 1))
            x2 = max(x1 + 1, min(int(x2), w))
            y2 = max(y1 + 1, min(int(y2), h))
            crop = frame[y1:y2, x1:x2]
        else:
            # If no bbox provided, resize and save thumbnail of full frame
            crop = cv2.resize(frame, (min(w, 640), min(h, 360)))

        if crop.size == 0:
            return None

        filename = f"{prefix}_{uuid.uuid4().hex[:12]}.jpg"
        file_path = self.media_dir / filename

        try:
            cv2.imwrite(str(file_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            return f"/api/argus/media/crops/{filename}"
        except Exception as e:
            log.error(f"Failed to save detection crop to {file_path}: {e}")
            return None

    def get_file_path(self, filename: str) -> Path | None:
        """Resolve a filename to its absolute path if it exists within media_dir."""
        # Sanitize filename against directory traversal
        clean_name = Path(filename).name
        target = self.media_dir / clean_name
        return target if target.exists() else None
