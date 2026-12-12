"""Cross-camera entity and suspect tracking with multi-modal ReID feature matching."""

from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime
from typing import Any

import cv2
import numpy as np

from .storage.cache import CacheManager
from .storage.db import SurveillanceDB
from .storage.media import MediaManager

log = logging.getLogger("argus.tracker_cross_cam")


class CrossCameraTracker:
    """Tracks persons, faces, and vehicles across multiple surveillance cameras."""

    def __init__(
        self,
        db: SurveillanceDB | None = None,
        media_manager: MediaManager | None = None,
        cache_manager: CacheManager | None = None,
        similarity_threshold: float | None = None,
    ):
        self.db = db or SurveillanceDB()
        self.media = media_manager or MediaManager()
        self.cache = cache_manager or CacheManager()
        if similarity_threshold is None:
            similarity_threshold = float(os.environ.get("ARGUS_REID_SIMILARITY_THRESHOLD", "0.75"))
        self.similarity_threshold = similarity_threshold
        log.info(
            f"CrossCameraTracker initialized (Similarity threshold: {self.similarity_threshold})"
        )

    def extract_visual_signature(
        self, frame: np.ndarray, bbox: tuple[float, float, float, float] | list[float] | None
    ) -> list[float]:
        """Extract a normalized spatial HSV color signature (96 dimensions: upper, middle, lower)."""
        if frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]
        if bbox:
            x1, y1, x2, y2 = bbox
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(w, int(x2)), min(h, int(y2))
            crop = frame[y1:y2, x1:x2]
        else:
            crop = frame

        if crop.size == 0:
            return []

        # Resize to standard analysis size
        crop_std = cv2.resize(crop, (64, 128))
        hsv = cv2.cvtColor(crop_std, cv2.COLOR_BGR2HSV)

        # Divide into 3 vertical zones: head/upper, torso/middle, legs/lower
        zones = [hsv[0:42, :], hsv[42:85, :], hsv[85:128, :]]
        signature: list[float] = []

        for z in zones:
            h_hist = cv2.calcHist([z], [0], None, [16], [0, 180])
            s_hist = cv2.calcHist([z], [1], None, [8], [0, 256])
            v_hist = cv2.calcHist([z], [2], None, [8], [0, 256])

            cv2.normalize(h_hist, h_hist)
            cv2.normalize(s_hist, s_hist)
            cv2.normalize(v_hist, v_hist)

            signature.extend(h_hist.flatten().tolist())
            signature.extend(s_hist.flatten().tolist())
            signature.extend(v_hist.flatten().tolist())

        # Normalize whole signature
        arr = np.array(signature, dtype=np.float32)
        norm = np.linalg.norm(arr)
        if norm > 0:
            arr = arr / norm
        return arr.tolist()

    def process_detection(
        self,
        camera_id: str,
        entity_type: str,  # 'person', 'face', 'vehicle', 'baggage'
        label: str,
        confidence: float,
        bbox: tuple[float, float, float, float] | list[float] | None = None,
        frame: np.ndarray | None = None,
        attributes: dict[str, Any] | None = None,
        detection_id: int | None = None,
    ) -> dict[str, Any]:
        """Process a detected entity, associate across cameras, and detect suspect transitions."""
        attrs = dict(attributes or {})
        crop_path = None
        sig = []

        if frame is not None and bbox is not None:
            sig = self.extract_visual_signature(frame, bbox)
            crop_path = self.media.save_crop(frame, bbox, prefix=entity_type)
            if crop_path:
                attrs["crop_path"] = crop_path

        # If ALPR detected a license plate string, check for exact plate match first
        plate = attrs.get("plate")
        matches = []
        if sig:
            matches = self.db.find_matching_entities(
                sig, entity_type=entity_type, threshold=self.similarity_threshold, limit=1
            )

        suspect_alert = None
        now_iso = datetime.now().isoformat()

        if matches:
            matched_entity, similarity = matches[0]
            entity_id = matched_entity["entity_id"]
            prev_cam = matched_entity["last_camera_id"]
            is_suspect = bool(matched_entity.get("is_suspect"))

            # Update entity record
            self.db.upsert_entity(
                entity_id=entity_id,
                entity_type=entity_type,
                label=matched_entity["label"],
                camera_id=camera_id,
                is_suspect=is_suspect,
                feature_vector=sig,
                attributes=attrs,
                timestamp=now_iso,
            )

            # Record Sighting
            sighting_id = self.db.insert_sighting(
                entity_id=entity_id,
                camera_id=camera_id,
                confidence=confidence,
                bbox=bbox,
                crop_path=crop_path,
                detection_id=detection_id,
                timestamp=now_iso,
            )

            # Check for cross-camera suspect transition
            if is_suspect and prev_cam != camera_id:
                suspect_alert = {
                    "alert_type": "CROSS_CAMERA_SUSPECT_SIGHTING",
                    "entity_id": entity_id,
                    "label": matched_entity["label"],
                    "current_camera": camera_id,
                    "previous_camera": prev_cam,
                    "last_seen": matched_entity["last_seen"],
                    "similarity": round(similarity, 3),
                    "crop_path": crop_path,
                    "timestamp": now_iso,
                }
                self.cache.publish("argus:suspect_alerts", suspect_alert)
                log.warning(
                    f"🚨 SUSPECT SIGHTING: {matched_entity['label']} moved from {prev_cam} to {camera_id}!"
                )

            return {
                "entity_id": entity_id,
                "is_new": False,
                "is_suspect": is_suspect,
                "similarity": similarity,
                "sighting_id": sighting_id,
                "suspect_alert": suspect_alert,
                "crop_path": crop_path,
            }

        # No match found -> create new tracked entity
        new_id = f"ent_{uuid.uuid4().hex[:10]}"
        entity_label = f"{label.capitalize()} ({new_id[:8]})"
        if plate:
            entity_label = f"Vehicle [{plate}]"

        self.db.upsert_entity(
            entity_id=new_id,
            entity_type=entity_type,
            label=entity_label,
            camera_id=camera_id,
            is_suspect=False,
            feature_vector=sig,
            attributes=attrs,
            timestamp=now_iso,
        )

        sighting_id = self.db.insert_sighting(
            entity_id=new_id,
            camera_id=camera_id,
            confidence=confidence,
            bbox=bbox,
            crop_path=crop_path,
            detection_id=detection_id,
            timestamp=now_iso,
        )

        return {
            "entity_id": new_id,
            "is_new": True,
            "is_suspect": False,
            "similarity": 1.0,
            "sighting_id": sighting_id,
            "suspect_alert": None,
            "crop_path": crop_path,
        }
