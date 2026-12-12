"""Live Police Search & Cross-Camera Suspect/Vehicle Tracking (Section 6).

Capabilities:
1. Natural-language query parsing via Prompt 4C (`llama-3.3-70b-versatile`).
2. Vehicle / Missing Object live search:
   - Edge YOLOv8n candidate boxes -> fast HSV color histogram pre-filter -> Prompt 4D VLM confirmation.
3. Person with Reference Photo (or clothing description):
   - Runs shared InsightFace (`buffalo_sc`) ONLY on frames where `edge.person_count > 0`.
   - Compares 512-d cosine similarity (`threshold ~ 0.42`, configurable via `ARGUS_FACE_THRESHOLD`).
   - Falls back to 96-d 3-zone spatial HSV body ReID (`CrossCameraTracker` algorithm) + clothing color
     when no face is visible.
4. License Plate search:
   - Runs shared Fast-ALPR ONLY when `edge.vehicle_count > 0` and investigation specifies a plate
     (or `LOG_ALL_PLATES=1`), matching within Levenshtein edit distance <= 1.
5. Global Identity Store (`identities` SQLite table):
   - Appends every confirmed camera sighting to build ordered cross-camera timelines:
     `cam1 10:42:03 -> cam3 10:42:51 -> cam5 10:43:30`.
6. Evidence Discipline:
   - Writes search/identity evidence JPEGs ONLY while an investigation is `active`.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .demo_prompts import (
    build_candidate_confirm_prompt,
    build_police_query_prompt,
    format_target_description,
)
from .edge_yolo import EdgeBox, EdgeSnapshot, SharedModelHub
from .event_bus import (
    EventBus,
    crop_with_padding,
    iso_now,
    sanitize_slug,
    save_evidence_jpegs,
)
from .vlm.key_router import GroqVLMService

log = logging.getLogger("argus.live_search")

COLOR_WORDS = (
    "red",
    "blue",
    "green",
    "yellow",
    "orange",
    "white",
    "black",
    "silver",
    "grey",
    "gray",
)


def extract_visual_signature_96d(
    frame_bgr: np.ndarray,
    bbox: tuple[float, float, float, float] | list[float] | None = None,
) -> np.ndarray | None:
    """96-d 3-zone spatial HSV body ReID vector (same algorithm as CrossCameraTracker)."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    h, w = frame_bgr.shape[:2]
    if bbox is not None and len(bbox) == 4:
        x1, y1 = max(0, int(bbox[0])), max(0, int(bbox[1]))
        x2, y2 = min(w, int(bbox[2])), min(h, int(bbox[3]))
        if x2 <= x1 + 6 or y2 <= y1 + 6:
            return None
        crop = frame_bgr[y1:y2, x1:x2]
    else:
        crop = frame_bgr

    if crop.size == 0:
        return None

    crop_std = cv2.resize(crop, (64, 128))
    hsv = cv2.cvtColor(crop_std, cv2.COLOR_BGR2HSV)
    zones = (hsv[0:42, :], hsv[42:85, :], hsv[85:128, :])

    parts: list[np.ndarray] = []
    for z in zones:
        h_hist = cv2.calcHist([z], [0], None, [16], [0, 180])
        s_hist = cv2.calcHist([z], [1], None, [8], [0, 256])
        v_hist = cv2.calcHist([z], [2], None, [8], [0, 256])
        cv2.normalize(h_hist, h_hist)
        cv2.normalize(s_hist, s_hist)
        cv2.normalize(v_hist, v_hist)
        parts.extend((h_hist.flatten(), s_hist.flatten(), v_hist.flatten()))

    vec = np.concatenate(parts).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-6:
        return None
    return vec / norm


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-6 or nb <= 1e-6:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def color_match_ratio(crop_bgr: np.ndarray, color_name: str | None) -> float:
    """Compute fraction of pixels in central crop matching named HSV color target."""
    if not color_name or crop_bgr is None or crop_bgr.size == 0:
        return 1.0

    cname = color_name.strip().lower()
    h, w = crop_bgr.shape[:2]
    # Focus on central 72% region to exclude background pavement/walls
    y1, y2 = int(h * 0.14), max(int(h * 0.14) + 2, int(h * 0.86))
    x1, x2 = int(w * 0.14), max(int(w * 0.14) + 2, int(w * 0.86))
    roi = crop_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        roi = crop_bgr

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    if cname == "red":
        mask = ((hue <= 13) | (hue >= 165)) & (sat >= 65) & (val >= 48)
    elif cname == "blue":
        mask = (hue >= 94) & (hue <= 136) & (sat >= 55) & (val >= 45)
    elif cname == "green":
        mask = (hue >= 36) & (hue <= 88) & (sat >= 50) & (val >= 42)
    elif cname == "yellow":
        mask = (hue >= 16) & (hue <= 35) & (sat >= 65) & (val >= 65)
    elif cname == "orange":
        mask = (hue >= 9) & (hue <= 24) & (sat >= 75) & (val >= 65)
    elif cname == "white":
        mask = (sat <= 52) & (val >= 172)
    elif cname == "black":
        mask = val <= 65
    elif cname in ("silver", "grey", "gray"):
        mask = (sat <= 55) & (val >= 60) & (val <= 188)
    else:
        return 1.0

    return float(np.count_nonzero(mask)) / float(max(1, mask.size))


def normalize_plate_text(text: str) -> str:
    return "".join(ch for ch in text.upper() if ch.isalnum())


def levenshtein_distance(s1: str, s2: str) -> int:
    """Compute edit distance between two normalized plate strings."""
    if s1 == s2:
        return 0
    if not s1:
        return len(s2)
    if not s2:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, start=1):
        curr = [i]
        for j, c2 in enumerate(s2, start=1):
            cost = 0 if c1 == c2 else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def extract_color_from_text(text: str | None) -> str | None:
    if not text:
        return None
    low = text.lower()
    for c in COLOR_WORDS:
        if re.search(rf"\b{c}\b", low):
            return c
    return None


def decode_reference_image(item: bytes | str) -> np.ndarray | None:
    """Decode raw bytes, base64 data URL, raw base64 string, or local file path into BGR image."""
    raw_bytes: bytes | None = None
    if isinstance(item, (bytes, bytearray)):
        raw_bytes = bytes(item)
    elif isinstance(item, str):
        s = item.strip()
        if not s:
            return None
        if s.startswith("data:image") and "," in s:
            b64_part = s.split(",", 1)[1]
            raw_bytes = base64.b64decode(b64_part)
        else:
            p = Path(s)
            if p.is_file():
                img = cv2.imread(str(p))
                if img is not None:
                    return img
            try:
                raw_bytes = base64.b64decode(s, validate=False)
            except Exception:
                return None

    if not raw_bytes:
        return None
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


@dataclass
class ActiveInvestigationState:
    id: str
    created: str
    created_mono: float
    status: str
    query_text: str
    parsed_targets: dict[str, Any]
    reference_images: list[str]
    face_embeddings: list[np.ndarray] = field(default_factory=list)
    reid_signatures: list[np.ndarray] = field(default_factory=list)
    ref_dominant_color: str | None = None
    match_count: int = 0
    # Per-(camera, key) cooldown timestamps to avoid spamming Groq/SQLite
    cooldowns: dict[str, float] = field(default_factory=dict)


class LiveSearchEngine:
    """Async cross-camera live search engine hooked into every CameraWorker's edge loop."""

    def __init__(
        self,
        vlm: GroqVLMService,
        event_bus: EventBus,
        mock: bool | None = None,
        face_threshold: float | None = None,
        reid_threshold: float | None = None,
    ):
        self.vlm = vlm
        self.event_bus = event_bus
        self.mock = (
            mock
            if mock is not None
            else os.environ.get("MOCK", "0").strip().lower() in ("1", "true")
        )
        self.face_threshold = (
            face_threshold
            if face_threshold is not None
            else float(os.environ.get("ARGUS_FACE_THRESHOLD", "0.42"))
        )
        self.reid_threshold = (
            reid_threshold
            if reid_threshold is not None
            else float(os.environ.get("ARGUS_REID_THRESHOLD", "0.74"))
        )
        self.log_all_plates = os.environ.get("LOG_ALL_PLATES", "0").strip().lower() in (
            "1",
            "true",
        )

        self._active: ActiveInvestigationState | None = None
        self._cam_busy: set[str] = set()
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="argus-live-search")

    async def close(self) -> None:
        self._active = None
        self._executor.shutdown(wait=False, cancel_futures=True)

    def active_summary(self) -> dict[str, Any] | None:
        inv = self._active
        if inv is None or inv.status != "active":
            return None
        return {
            "id": inv.id,
            "created": inv.created,
            "status": inv.status,
            "query_text": inv.query_text,
            "parsed_targets": inv.parsed_targets,
            "reference_images": inv.reference_images,
            "match_count": inv.match_count,
        }

    def has_candidate(self, camera_id: str, edge: EdgeSnapshot) -> bool:
        """Fast synchronous check used by CameraWorker Trigger D."""
        inv = self._active
        if inv is None or inv.status != "active":
            return False
        targets = inv.parsed_targets.get("targets") or []
        for t in targets:
            kind = str(t.get("kind") or "")
            if kind == "person" and edge.person_count > 0:
                return True
            if kind == "vehicle" and edge.vehicle_count > 0:
                return True
            if kind == "object" and (len(edge.objects) > 0 or edge.person_count > 0):
                return True
        if inv.face_embeddings or inv.reid_signatures:
            return edge.person_count > 0
        return False

    # ------------------------------------------------------------------ lifecycle
    async def start_investigation(
        self,
        query_text: str,
        images: list[bytes | str] | None = None,
    ) -> dict[str, Any]:
        """Parse police query via 4C (`llama-3.3-70b-versatile`), extract reference embeddings, and activate."""
        if self._active is not None and self._active.status == "active":
            await self.stop_investigation(self._active.id)

        inv_id = str(uuid.uuid4())
        created = iso_now()
        images = images or []

        # 1. Parse query_text with Prompt 4C
        parsed_targets: dict[str, Any]
        if query_text.strip():
            q_clean = query_text.strip()
            res = await self.vlm.parse_police_query(q_clean, build_police_query_prompt(q_clean))
            if res.ok and isinstance(res.data.get("targets"), list) and res.data["targets"]:
                parsed_targets = {
                    "targets": res.data["targets"],
                    "needs_face_match": bool(res.data.get("needs_face_match")) or bool(images),
                }
            else:
                parsed_targets = self._heuristic_parse_query(query_text.strip(), has_images=bool(images))
        else:
            parsed_targets = {
                "targets": [
                    {
                        "kind": "person",
                        "color": None,
                        "type": "person",
                        "clothing": None,
                        "plate": None,
                        "extra": "Reference photo suspect",
                    }
                ],
                "needs_face_match": True,
            }

        # 2. Decode reference images, save thumbnails, extract Face + ReID embeddings
        ref_urls, face_embs, reid_sigs, dom_color = await asyncio.to_thread(
            self._prepare_reference_images, inv_id, images
        )

        state = ActiveInvestigationState(
            id=inv_id,
            created=created,
            created_mono=time.monotonic(),
            status="active",
            query_text=query_text.strip(),
            parsed_targets=parsed_targets,
            reference_images=ref_urls,
            face_embeddings=face_embs,
            reid_signatures=reid_sigs,
            ref_dominant_color=dom_color,
        )
        self._active = state

        record = {
            "id": state.id,
            "created": state.created,
            "status": state.status,
            "query_text": state.query_text,
            "parsed_targets": state.parsed_targets,
            "reference_images": state.reference_images,
        }
        await asyncio.to_thread(self.event_bus.store.save_investigation, record)

        await self.event_bus.publish(
            {
                "camera_id": "system",
                "kind": "system",
                "type": "investigation_started",
                "severity": "info",
                "confidence": 1.0,
                "description": (
                    f"Live BOLO started: '{state.query_text or 'Suspect Photo Search'}' "
                    f"({len(face_embs)} face emb, {len(reid_sigs)} ReID sig)."
                ),
                "model": "live_search",
                "investigation_id": inv_id,
            }
        )
        return {**record, "matches": [], "identities": []}

    async def stop_investigation(self, inv_id: str) -> dict[str, Any] | None:
        if self._active is not None and self._active.id == inv_id:
            self._active.status = "stopped"
            inv_record = {
                "id": self._active.id,
                "created": self._active.created,
                "status": "stopped",
                "query_text": self._active.query_text,
                "parsed_targets": self._active.parsed_targets,
                "reference_images": self._active.reference_images,
            }
            self._active = None
            await asyncio.to_thread(self.event_bus.store.save_investigation, inv_record)
            await self.event_bus.publish(
                {
                    "camera_id": "system",
                    "kind": "system",
                    "type": "investigation_stopped",
                    "severity": "info",
                    "confidence": 1.0,
                    "description": f"Investigation {inv_id[:8]} stopped.",
                    "model": "live_search",
                    "investigation_id": inv_id,
                }
            )
            return inv_record

        stored = await asyncio.to_thread(self.event_bus.store.get_investigation, inv_id)
        if stored is None:
            return None
        stored["status"] = "stopped"
        await asyncio.to_thread(self.event_bus.store.save_investigation, stored)
        return stored

    async def get_investigation_details(self, inv_id: str) -> dict[str, Any] | None:
        if self._active is not None and self._active.id == inv_id:
            base = {
                "id": self._active.id,
                "created": self._active.created,
                "status": self._active.status,
                "query_text": self._active.query_text,
                "parsed_targets": self._active.parsed_targets,
                "reference_images": self._active.reference_images,
            }
        else:
            base = await asyncio.to_thread(self.event_bus.store.get_investigation, inv_id)
            if base is None:
                return None

        matches = await asyncio.to_thread(
            self.event_bus.store.query_events, 200, None, None, inv_id
        )
        # Exclude system start/stop messages from matches list
        match_events = [
            e for e in matches if e.get("kind") in ("search_match", "identity_sighting")
        ]
        identities = await asyncio.to_thread(self.event_bus.store.list_identities, inv_id)
        return {
            **base,
            "match_count": len(match_events),
            "matches": match_events,
            "identities": identities,
        }

    def _prepare_reference_images(
        self, inv_id: str, images: list[bytes | str]
    ) -> tuple[list[str], list[np.ndarray], list[np.ndarray], str | None]:
        ref_urls: list[str] = []
        face_embs: list[np.ndarray] = []
        reid_sigs: list[np.ndarray] = []
        dominant_color: str | None = None

        inv_dir = Path(self.event_bus.evidence_dir) / "investigations" / sanitize_slug(inv_id)
        for idx, item in enumerate(images):
            bgr = decode_reference_image(item)
            if bgr is None:
                continue
            inv_dir.mkdir(parents=True, exist_ok=True)
            fname = f"ref_{idx + 1}.jpg"
            cv2.imwrite(str(inv_dir / fname), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            ref_urls.append(f"/evidence/investigations/{sanitize_slug(inv_id)}/{fname}")

            # Extract InsightFace 512-d embedding (even in mock mode if real photo has a face & buffalo_sc cached!)
            run_real_face = (not self.mock) or (
                os.environ.get("ARGUS_REAL_FACE_IN_MOCK", "1").strip() == "1"
            )
            if run_real_face:
                faces = SharedModelHub.run_face_analysis(bgr)
                if faces:
                    # Pick largest face in reference photo
                    best_face = max(
                        faces,
                        key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                        if getattr(f, "bbox", None) is not None
                        else 0.0,
                    )
                    emb = getattr(best_face, "normed_embedding", None)
                    if emb is None:
                        emb = getattr(best_face, "embedding", None)
                    if emb is not None:
                        arr = np.asarray(emb, dtype=np.float32)
                        norm = float(np.linalg.norm(arr))
                        if norm > 1e-6:
                            face_embs.append(arr / norm)

            # Always extract 96-d 3-zone spatial HSV body ReID fallback vector
            sig = extract_visual_signature_96d(bgr, None)
            if sig is not None:
                reid_sigs.append(sig)

            # Detect dominant clothing hue in torso region for fallback filtering
            if dominant_color is None:
                h, w = bgr.shape[:2]
                torso = bgr[int(h * 0.25) : int(h * 0.72), int(w * 0.18) : int(w * 0.82)]
                best_c, best_r = None, 0.20
                for cname in ("red", "blue", "green", "yellow", "white", "black"):
                    r = color_match_ratio(torso, cname)
                    if r > best_r:
                        best_c, best_r = cname, r
                dominant_color = best_c

        return ref_urls, face_embs, reid_sigs, dominant_color

    def _heuristic_parse_query(self, query_text: str, has_images: bool) -> dict[str, Any]:
        color = extract_color_from_text(query_text)
        low = query_text.lower()
        plate_m = re.search(
            r"\b([A-Z]{2}\s*\d{1,2}\s*[A-Z]{1,3}\s*\d{3,4}|[A-Z0-9]{6,10})\b",
            query_text.upper(),
        )
        plate = (
            normalize_plate_text(plate_m.group(1))
            if plate_m and any(ch.isdigit() for ch in plate_m.group(1))
            else None
        )
        if any(w in low for w in ("car", "sedan", "suv", "truck", "van", "motorcycle", "bike", "plate")) or plate:
            kind = "vehicle"
            t_type = next(
                (w for w in ("motorcycle", "bike", "suv", "sedan", "truck", "van", "car") if w in low),
                "vehicle",
            )
        elif any(w in low for w in ("backpack", "bag", "suitcase", "package")) and not any(
            p in low for p in ("man", "woman", "person", "suspect", "wearing")
        ):
            kind = "object"
            t_type = next((w for w in ("backpack", "suitcase", "bag", "package") if w in low), "object")
        else:
            kind = "person"
            t_type = "person"

        return {
            "targets": [
                {
                    "kind": kind,
                    "color": color,
                    "type": t_type,
                    "clothing": query_text if kind == "person" else None,
                    "plate": plate,
                    "extra": query_text,
                }
            ],
            "needs_face_match": has_images or kind == "person",
        }

    # ------------------------------------------------------------------ per-frame hook
    def on_camera_frame(
        self,
        camera_id: str,
        raw_frame: np.ndarray,
        annotated_frame: np.ndarray,
        edge: EdgeSnapshot,
    ) -> None:
        """Non-blocking hook invoked by CameraWorker after each Edge YOLOv8n pass."""
        inv = self._active
        if (inv is None or inv.status != "active") and not self.log_all_plates:
            return
        if camera_id in self._cam_busy:
            return

        self._cam_busy.add(camera_id)
        asyncio.create_task(
            self._process_frame_async(camera_id, raw_frame, annotated_frame, edge, inv)
        )

    async def _process_frame_async(
        self,
        camera_id: str,
        raw_frame: np.ndarray,
        annotated_frame: np.ndarray,
        edge: EdgeSnapshot,
        inv: ActiveInvestigationState | None,
    ) -> None:
        try:
            now = time.monotonic()
            # Optional passive plate logging if LOG_ALL_PLATES=1 even without an investigation
            if inv is None or inv.status != "active":
                if self.log_all_plates and edge.vehicle_count > 0 and not self.mock:
                    await self._check_plates(
                        camera_id, raw_frame, annotated_frame, edge, None, None, now
                    )
                return

            targets = inv.parsed_targets.get("targets") or []
            for idx, target in enumerate(targets):
                if self._active is None or self._active.id != inv.id:
                    return
                kind = str(target.get("kind") or "person").lower()
                plate_target = target.get("plate")

                if plate_target and edge.vehicle_count > 0:
                    await self._check_plates(
                        camera_id,
                        raw_frame,
                        annotated_frame,
                        edge,
                        inv,
                        normalize_plate_text(str(plate_target)),
                        now,
                    )

                if kind in ("vehicle", "object") and not (plate_target and not target.get("color") and not target.get("type")):
                    await self._check_vehicle_or_object(
                        camera_id, raw_frame, annotated_frame, edge, inv, target, idx, now
                    )
                elif kind == "person":
                    await self._check_person_target(
                        camera_id, raw_frame, annotated_frame, edge, inv, target, idx, now
                    )

            # Also run reference-photo face/ReID if targets didn't include a 'person' entry
            if (inv.face_embeddings or inv.reid_signatures) and not any(
                str(t.get("kind") or "").lower() == "person" for t in targets
            ):
                await self._check_person_target(
                    camera_id,
                    raw_frame,
                    annotated_frame,
                    edge,
                    inv,
                    {"kind": "person", "type": "person", "extra": "Reference photo suspect"},
                    99,
                    now,
                )
        except Exception as e:
            log.debug("[%s] LiveSearch frame error: %s", camera_id, e)
        finally:
            self._cam_busy.discard(camera_id)

    # ------------------------------------------------------------------ Path A: Vehicle / Object
    async def _check_vehicle_or_object(
        self,
        camera_id: str,
        raw_frame: np.ndarray,
        annotated_frame: np.ndarray,
        edge: EdgeSnapshot,
        inv: ActiveInvestigationState,
        target: dict[str, Any],
        target_idx: int,
        now: float,
    ) -> None:
        ckey = f"vo:{camera_id}:{target_idx}"
        if now < inv.cooldowns.get(ckey, 0.0):
            return

        kind = str(target.get("kind") or "vehicle").lower()
        target_color = extract_color_from_text(target.get("color")) or extract_color_from_text(
            target.get("extra")
        )
        target_type = str(target.get("type") or "").lower()

        candidates: list[EdgeBox] = []
        if kind == "vehicle":
            for vb in edge.vehicles:
                if target_type in ("motorcycle", "bike") and vb.label not in ("motorcycle", "bicycle"):
                    continue
                candidates.append(vb)
        else:
            candidates.extend(edge.objects)
            # If searching for a bag/backpack carried by a person and YOLO only boxed the person
            if not candidates and any(w in target_type for w in ("backpack", "bag")):
                candidates.extend(edge.persons)

        if not candidates:
            return

        # HSV Color Histogram Pre-Filter in thread executor
        survivor: tuple[EdgeBox, np.ndarray, float] | None = None
        for eb in candidates:
            crop = crop_with_padding(raw_frame, eb.bbox, pad_ratio=0.18)
            ratio = color_match_ratio(crop, target_color)
            min_ratio = 0.13 if kind == "vehicle" else 0.10
            if target_color and ratio < min_ratio:
                continue
            survivor = (eb, crop, ratio)
            break

        if survivor is None:
            return

        eb, vlm_crop, hsv_ratio = survivor
        inv.cooldowns[ckey] = now + 5.5

        desc = format_target_description(target)
        prompt = build_candidate_confirm_prompt(desc)
        vlm_res = await self.vlm.verify_crop(camera_id, vlm_crop, prompt)
        if not vlm_res.ok:
            return

        # Re-check investigation still active before saving evidence (Section 6 rule)
        if self._active is None or self._active.id != inv.id or inv.status != "active":
            return

        matched = bool(vlm_res.data.get("match", False))
        vlm_conf = float(vlm_res.data.get("confidence", 0.85 if matched else 0.0))
        if not matched or vlm_conf < 0.50:
            return

        reason = str(
            vlm_res.data.get("reason")
            or f"Matched {desc} (HSV color ratio {hsv_ratio:.0%})."
        ).strip()
        type_slug = sanitize_slug(f"{target_color or ''}_{target_type or kind}".strip("_"))

        await self._emit_confirmed_match(
            inv=inv,
            camera_id=camera_id,
            kind="search_match",
            ev_type=type_slug,
            severity="warning",
            confidence=round(max(eb.confidence, vlm_conf), 3),
            description=reason,
            model="live-search-vlm",
            raw_frame=raw_frame,
            annotated_frame=annotated_frame,
            bbox=eb.bbox,
            identity_id=f"target_{inv.id[:8]}_{target_idx}",
            identity_label=desc.title(),
            vlm_meta={
                "stage": 2,
                "model": vlm_res.model,
                "latency_ms": vlm_res.latency_ms,
                "key_index": vlm_res.key_index,
            },
        )

    # ------------------------------------------------------------------ Path B: Person (Face -> ReID -> Clothing 4D)
    async def _check_person_target(
        self,
        camera_id: str,
        raw_frame: np.ndarray,
        annotated_frame: np.ndarray,
        edge: EdgeSnapshot,
        inv: ActiveInvestigationState,
        target: dict[str, Any],
        target_idx: int,
        now: float,
    ) -> None:
        if edge.person_count <= 0:
            return

        ckey = f"person:{camera_id}:{target_idx}"
        if now < inv.cooldowns.get(ckey, 0.0):
            return

        suspect_id = f"suspect_{inv.id[:8]}"
        suspect_label = (
            f"Suspect ({inv.query_text[:32]})" if inv.query_text else "Reference Photo Suspect"
        )

        # MOCK=1 staggered 3-camera timeline simulation when searching for a suspect across synthetic cams
        if self.mock and (inv.face_embeddings or inv.reid_signatures or target.get("kind") == "person"):
            cam_delays = {"cam1": 0.2, "cam3": 1.1, "cam5": 2.0}
            if camera_id in cam_delays and (now - inv.created_mono) >= cam_delays[camera_id]:
                pb = edge.persons[0]
                target_col = (
                    extract_color_from_text(target.get("color"))
                    or extract_color_from_text(target.get("clothing"))
                    or inv.ref_dominant_color
                )
                crop = crop_with_padding(raw_frame, pb.bbox, pad_ratio=0.15)
                if target_col and target_col not in ("blue",) and color_match_ratio(crop, target_col) < 0.08:
                    # Still allow reference-photo match on synthetic cams even if photo clothing wasn't blue
                    if not (inv.face_embeddings or inv.reid_signatures):
                        return

                inv.cooldowns[ckey] = now + 8.5
                sim_conf = 0.89 if inv.face_embeddings else 0.83
                mode_str = (
                    "InsightFace 512-d cosine similarity"
                    if inv.face_embeddings
                    else "Body ReID + clothing profile"
                )
                await self._emit_confirmed_match(
                    inv=inv,
                    camera_id=camera_id,
                    kind="identity_sighting" if (inv.face_embeddings or inv.reid_signatures) else "search_match",
                    ev_type="person:suspect",
                    severity="critical" if (inv.face_embeddings or inv.reid_signatures) else "warning",
                    confidence=sim_conf,
                    description=f"Suspect sighted on {camera_id} via {mode_str} (score {sim_conf:.2f}).",
                    model="face-recognition-live" if inv.face_embeddings else "person-reid-search",
                    raw_frame=raw_frame,
                    annotated_frame=annotated_frame,
                    bbox=pb.bbox,
                    identity_id=suspect_id,
                    identity_label=suspect_label,
                    vlm_meta={"stage": 2, "model": "insightface-buffalo_sc", "latency_ms": 28.0, "key_index": -1},
                )
                return

        # 1. Real InsightFace 512-d Face Match (runs ONLY because edge.person_count > 0!)
        if inv.face_embeddings:
            face_hit = await asyncio.get_running_loop().run_in_executor(
                self._executor,
                self._match_face_in_frame,
                raw_frame,
                edge.persons,
                inv.face_embeddings,
            )
            if face_hit is not None:
                best_sim, matched_bbox, emb_list = face_hit
                inv.cooldowns[ckey] = now + 6.5
                if self._active is None or self._active.id != inv.id or inv.status != "active":
                    return
                await self._emit_confirmed_match(
                    inv=inv,
                    camera_id=camera_id,
                    kind="identity_sighting",
                    ev_type="person:suspect",
                    severity="critical",
                    confidence=round(best_sim, 3),
                    description=(
                        f"InsightFace biometric match on {camera_id} "
                        f"(cosine similarity {best_sim:.2f} >= {self.face_threshold:.2f})."
                    ),
                    model="face-recognition-live",
                    raw_frame=raw_frame,
                    annotated_frame=annotated_frame,
                    bbox=matched_bbox,
                    identity_id=suspect_id,
                    identity_label=suspect_label,
                    embedding=emb_list,
                    vlm_meta={"stage": 2, "model": "insightface-buffalo_sc", "latency_ms": 34.0, "key_index": -1},
                )
                return

        # 2. Fallback: Body ReID 96-d Spatial HSV Signature + Clothing Color when face is not visible
        if inv.reid_signatures:
            target_col = (
                extract_color_from_text(target.get("color"))
                or extract_color_from_text(target.get("clothing"))
                or inv.ref_dominant_color
            )
            best_reid_sim = 0.0
            best_pb: EdgeBox | None = None
            for pb in edge.persons:
                sig = extract_visual_signature_96d(raw_frame, pb.bbox)
                if sig is None:
                    continue
                sim = max(cosine_sim(sig, ref_s) for ref_s in inv.reid_signatures)
                if target_col:
                    p_crop = crop_with_padding(raw_frame, pb.bbox, pad_ratio=0.05)
                    if color_match_ratio(p_crop, target_col) < 0.09:
                        sim *= 0.82
                if sim > best_reid_sim:
                    best_reid_sim = sim
                    best_pb = pb

            if best_pb is not None and best_reid_sim >= self.reid_threshold:
                inv.cooldowns[ckey] = now + 6.5
                if self._active is None or self._active.id != inv.id or inv.status != "active":
                    return
                await self._emit_confirmed_match(
                    inv=inv,
                    camera_id=camera_id,
                    kind="identity_sighting",
                    ev_type="person:reid_match",
                    severity="warning",
                    confidence=round(best_reid_sim, 3),
                    description=(
                        f"Body ReID appearance fallback match on {camera_id} "
                        f"(face occluded; HSV spatial similarity {best_reid_sim:.2f})."
                    ),
                    model="person-reid-search",
                    raw_frame=raw_frame,
                    annotated_frame=annotated_frame,
                    bbox=best_pb.bbox,
                    identity_id=suspect_id,
                    identity_label=suspect_label,
                    vlm_meta={"stage": 2, "model": "reid-hsv-96d", "latency_ms": 4.0, "key_index": -1},
                )
                return

        # 3. Text-only Person Clothing Query (no reference photo uploaded) -> HSV pre-filter + 4D VLM
        if not inv.face_embeddings and not inv.reid_signatures:
            clothing_col = extract_color_from_text(target.get("color")) or extract_color_from_text(
                target.get("clothing")
            )
            candidate_pb: EdgeBox | None = None
            candidate_crop: np.ndarray | None = None
            for pb in edge.persons:
                crop = crop_with_padding(raw_frame, pb.bbox, pad_ratio=0.20)
                if clothing_col and color_match_ratio(crop, clothing_col) < 0.10:
                    continue
                candidate_pb = pb
                candidate_crop = crop
                break

            if candidate_pb is None or candidate_crop is None:
                return

            inv.cooldowns[ckey] = now + 6.5
            desc = format_target_description(target)
            vlm_res = await self.vlm.verify_crop(
                camera_id, candidate_crop, build_candidate_confirm_prompt(desc)
            )
            if not vlm_res.ok or not vlm_res.data.get("match"):
                return
            vlm_conf = float(vlm_res.data.get("confidence", 0.82))
            if vlm_conf < 0.50:
                return
            if self._active is None or self._active.id != inv.id or inv.status != "active":
                return

            await self._emit_confirmed_match(
                inv=inv,
                camera_id=camera_id,
                kind="search_match",
                ev_type="person:bolo",
                severity="warning",
                confidence=round(vlm_conf, 3),
                description=str(vlm_res.data.get("reason") or f"Matched person BOLO: {desc}"),
                model="person-reid-search",
                raw_frame=raw_frame,
                annotated_frame=annotated_frame,
                bbox=candidate_pb.bbox,
                identity_id=suspect_id,
                identity_label=suspect_label,
                vlm_meta={
                    "stage": 2,
                    "model": vlm_res.model,
                    "latency_ms": vlm_res.latency_ms,
                    "key_index": vlm_res.key_index,
                },
            )

    def _match_face_in_frame(
        self,
        raw_frame: np.ndarray,
        persons: list[EdgeBox],
        ref_embeddings: list[np.ndarray],
    ) -> tuple[float, tuple[float, float, float, float], list[float]] | None:
        """Run InsightFace on person regions (and full frame if close-up) and compare cosine similarity."""
        faces = SharedModelHub.run_face_analysis(raw_frame)
        best_sim = -1.0
        best_bbox: tuple[float, float, float, float] | None = None
        best_emb: np.ndarray | None = None

        for f in faces:
            emb = getattr(f, "normed_embedding", None)
            if emb is None:
                emb = getattr(f, "embedding", None)
            if emb is None:
                continue
            arr = np.asarray(emb, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm <= 1e-6:
                continue
            arr = arr / norm
            sim = max(cosine_sim(arr, ref_e) for ref_e in ref_embeddings)
            if sim > best_sim:
                best_sim = sim
                fb = getattr(f, "bbox", None)
                if fb is not None and len(fb) >= 4:
                    best_bbox = (float(fb[0]), float(fb[1]), float(fb[2]), float(fb[3]))
                else:
                    best_bbox = persons[0].bbox
                best_emb = arr

        # If full-frame det_size=(320,320) missed a smaller face inside a person bbox, probe top person crops
        if best_sim < self.face_threshold:
            for pb in persons[:2]:
                crop = crop_with_padding(raw_frame, pb.bbox, pad_ratio=0.18)
                sub_faces = SharedModelHub.run_face_analysis(crop)
                for f in sub_faces:
                    emb = getattr(f, "normed_embedding", None)
                    if emb is None:
                        emb = getattr(f, "embedding", None)
                    if emb is None:
                        continue
                    arr = np.asarray(emb, dtype=np.float32)
                    norm = float(np.linalg.norm(arr))
                    if norm <= 1e-6:
                        continue
                    arr = arr / norm
                    sim = max(cosine_sim(arr, ref_e) for ref_e in ref_embeddings)
                    if sim > best_sim:
                        best_sim = sim
                        best_bbox = pb.bbox
                        best_emb = arr

        if best_sim >= self.face_threshold and best_bbox is not None and best_emb is not None:
            return best_sim, best_bbox, [round(float(x), 4) for x in best_emb[:32]]
        return None

    # ------------------------------------------------------------------ Path C: Plates (ALPR + Levenshtein <= 1)
    async def _check_plates(
        self,
        camera_id: str,
        raw_frame: np.ndarray,
        annotated_frame: np.ndarray,
        edge: EdgeSnapshot,
        inv: ActiveInvestigationState | None,
        target_plate: str | None,
        now: float,
    ) -> None:
        ckey = f"plate:{camera_id}:{target_plate or 'all'}"
        if inv is not None and now < inv.cooldowns.get(ckey, 0.0):
            return

        if self.mock and inv is not None and target_plate and camera_id in ("cam2", "cam4"):
            inv.cooldowns[ckey] = now + 9.0
            vb = edge.vehicles[0]
            await self._emit_confirmed_match(
                inv=inv,
                camera_id=camera_id,
                kind="search_match",
                ev_type=f"plate:{target_plate}",
                severity="critical",
                confidence=0.93,
                description=f"ALPR plate match '{target_plate}' (edit distance 0) on {camera_id}.",
                model="alpr-webcam",
                raw_frame=raw_frame,
                annotated_frame=annotated_frame,
                bbox=vb.bbox,
                identity_id=f"plate_{target_plate}",
                identity_label=f"Plate {target_plate}",
                vlm_meta={"stage": 2, "model": "fast-alpr-onnx", "latency_ms": 22.0, "key_index": -1},
            )
            return

        if self.mock:
            return

        plates = await asyncio.get_running_loop().run_in_executor(
            self._executor, SharedModelHub.run_alpr, raw_frame
        )
        if not plates:
            return

        for p in plates:
            ocr_plate = normalize_plate_text(p["plate"])
            bbox = p.get("bbox") or (edge.vehicles[0].bbox if edge.vehicles else None)
            conf = float(p.get("confidence", 0.85))

            if target_plate:
                dist = levenshtein_distance(ocr_plate, target_plate)
                if dist <= 1 and inv is not None and inv.status == "active":
                    inv.cooldowns[ckey] = now + 8.0
                    await self._emit_confirmed_match(
                        inv=inv,
                        camera_id=camera_id,
                        kind="search_match",
                        ev_type=f"plate:{ocr_plate}",
                        severity="critical",
                        confidence=conf,
                        description=(
                            f"ALPR matched plate '{ocr_plate}' against BOLO '{target_plate}' "
                            f"(Levenshtein edit distance {dist})."
                        ),
                        model="alpr-webcam",
                        raw_frame=raw_frame,
                        annotated_frame=annotated_frame,
                        bbox=bbox,
                        identity_id=f"plate_{target_plate}",
                        identity_label=f"Vehicle Plate {target_plate}",
                        vlm_meta={"stage": 2, "model": "fast-alpr-onnx", "latency_ms": 26.0, "key_index": -1},
                    )
                    return

    # ------------------------------------------------------------------ Unified Evidence + Identity + Event Emitter
    async def _emit_confirmed_match(
        self,
        inv: ActiveInvestigationState,
        camera_id: str,
        kind: str,
        ev_type: str,
        severity: str,
        confidence: float,
        description: str,
        model: str,
        raw_frame: np.ndarray,
        annotated_frame: np.ndarray,
        bbox: tuple[float, float, float, float] | None,
        identity_id: str,
        identity_label: str,
        embedding: list[float] | None = None,
        vlm_meta: dict[str, Any] | None = None,
    ) -> None:
        if self._active is None or self._active.id != inv.id or inv.status != "active":
            return

        ev_frame = annotated_frame.copy()
        if bbox is not None:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            cv2.rectangle(ev_frame, (x1, y1), (x2, y2), (245, 200, 30), 2)
            cv2.putText(
                ev_frame,
                f"MATCH: {ev_type} ({confidence:.2f})",
                (max(6, x1), max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (245, 200, 30),
                2,
                cv2.LINE_AA,
            )

        evidence_paths = await asyncio.to_thread(
            save_evidence_jpegs,
            self.event_bus.evidence_dir,
            camera_id,
            f"match_{ev_type}",
            ev_frame,
            raw_frame,
            bbox,
        )

        ts_now = iso_now()
        await asyncio.to_thread(
            self.event_bus.store.upsert_identity_sighting,
            identity_id,
            identity_label,
            camera_id,
            ts_now,
            confidence,
            evidence_paths,
            embedding,
            inv.id,
        )

        inv.match_count += 1
        await self.event_bus.publish(
            {
                "ts": ts_now,
                "camera_id": camera_id,
                "kind": kind,
                "type": ev_type,
                "severity": severity,
                "confidence": confidence,
                "description": description,
                "model": model,
                "evidence": evidence_paths,
                "bbox": list(bbox) if bbox else None,
                "investigation_id": inv.id,
                "track_id": identity_id,
                "vlm": vlm_meta
                or {"stage": 2, "model": self.vlm.active_vision_model, "latency_ms": 0.0, "key_index": -1},
            }
        )
