"""Aggregator node — classify threat level from all model outputs."""
import logging
from typing import Any, Dict, List

from argus import config

logger = logging.getLogger(__name__)

# Severity ordering
SEVERITY_ORDER = {"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
SEVERITY_NAMES = {v: k for k, v in SEVERITY_ORDER.items()}

# VLM keyword threat groups
HIGH_KEYWORDS = {"weapon", "gun", "knife", "fight", "fire", "smoke", "assault", "explosion"}
MEDIUM_KEYWORDS = {"suspicious", "running", "crowd", "break", "theft", "blood", "panic"}


def max_severity(a: str, b: str) -> str:
    """Return the higher of two severity strings."""
    a_val = SEVERITY_ORDER.get(a, 0)
    b_val = SEVERITY_ORDER.get(b, 0)
    return a if a_val >= b_val else b


async def run(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Aggregator node: classify threat level based on all detection results.

    Priority rules (in order):
    1. Watchlist plate hit → CRITICAL
    2. Violence score > threshold → HIGH
    3. Crowd count >= mob threshold → HIGH
    4. Faces in restricted area (VLM mentions "restricted") → MEDIUM
    5. VLM high-threat keywords → MEDIUM
    6. VLM medium-threat keywords → LOW
    7. Otherwise → NONE

    Reads: plates_detected, violence_score, crowd_count, vlm_description, vlm_keywords, faces_detected
    Writes: threat_level, threat_reasons, events_to_log
    """
    threat_level = "none"
    threat_reasons: List[str] = []
    events_to_log: List[dict] = []

    cam_id = state["cam_id"]
    frame_no = state["frame_no"]

    # ─── Rule 1: Watchlist plate ─────────────────────────────────────────
    for plate in state.get("plates_detected", []):
        if plate.get("watchlist_hit"):
            plate_text = plate.get("text", "UNKNOWN")
            reason = f"WATCHLIST PLATE: {plate_text}"
            threat_reasons.append(reason)
            threat_level = max_severity(threat_level, "critical")
            events_to_log.append({
                "event_type": "watchlist_plate",
                "severity": "critical",
                "description": reason,
                "plate_text": plate_text,
            })

    # ─── Rule 2: Violence score ──────────────────────────────────────────
    violence_score = state.get("violence_score", 0.0)
    if violence_score > config.VIOLENCE_THRESHOLD:
        reason = f"Violence score {violence_score:.2f}"
        threat_reasons.append(reason)
        threat_level = max_severity(threat_level, "high")
        events_to_log.append({
            "event_type": "violence",
            "severity": "high",
            "description": reason,
            "violence_score": violence_score,
        })

    # ─── Rule 3: Mob/crowd threshold ─────────────────────────────────────
    crowd_count = state.get("crowd_count", 0)
    if crowd_count >= config.MOB_THRESHOLD:
        reason = f"Crowd: {crowd_count} persons"
        threat_reasons.append(reason)
        threat_level = max_severity(threat_level, "high")
        events_to_log.append({
            "event_type": "mob",
            "severity": "high",
            "description": reason,
            "crowd_count": crowd_count,
        })

    # ─── Rule 4: Faces in restricted area ────────────────────────────────
    vlm_desc = state.get("vlm_description", "").lower()
    faces = state.get("faces_detected", [])
    if "restricted" in vlm_desc and len(faces) > 0:
        reason = f"Unauthorized faces ({len(faces)}) in restricted area"
        threat_reasons.append(reason)
        threat_level = max_severity(threat_level, "medium")
        events_to_log.append({
            "event_type": "restricted_area",
            "severity": "medium",
            "description": reason,
            "face_count": len(faces),
        })

    # ─── Rule 5: VLM high-threat keywords ────────────────────────────────
    vlm_kws = set(state.get("vlm_keywords", []))
    high_hits = vlm_kws & HIGH_KEYWORDS
    if high_hits and threat_level not in ("high", "critical"):
        reason = f"VLM: {', '.join(sorted(high_hits))}"
        threat_reasons.append(reason)
        threat_level = max_severity(threat_level, "medium")
        events_to_log.append({
            "event_type": "vlm_threat",
            "severity": "medium",
            "description": reason,
        })

    # ─── Rule 6: VLM medium-threat keywords ──────────────────────────────
    medium_hits = vlm_kws & MEDIUM_KEYWORDS
    if medium_hits and threat_level == "none":
        reason = f"VLM: {', '.join(sorted(medium_hits))}"
        threat_reasons.append(reason)
        threat_level = max_severity(threat_level, "low")
        events_to_log.append({
            "event_type": "vlm_activity",
            "severity": "low",
            "description": reason,
        })

    # ─── Rule 7: Normal scene ────────────────────────────────────────────
    if not events_to_log:
        events_to_log.append({
            "event_type": "scene_normal",
            "severity": "none",
            "description": state.get("vlm_description", "Normal scene")[:200],
        })

    # Add common fields to all events
    for evt in events_to_log:
        evt["cam_id"] = cam_id
        evt["frame_no"] = frame_no
        evt["models_skipped"] = state.get("models_skipped", [])
        evt["vlm_raw"] = state.get("vlm_description", "")

    state["threat_level"] = threat_level
    state["threat_reasons"] = threat_reasons
    state["events_to_log"] = events_to_log

    logger.info(
        f"Aggregator [{cam_id}] frame={frame_no}: threat={threat_level} "
        f"reasons={threat_reasons}"
    )

    return state
