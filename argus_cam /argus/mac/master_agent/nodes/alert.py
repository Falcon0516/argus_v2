"""Alert dispatch node — save events, evidence, and send WhatsApp alerts."""
import asyncio
import logging
from typing import Any, Dict

from argus import config
from argus.shared.evidence import save_frame_as_evidence
from argus.mac.event_tracker.tracker import get_tracker

logger = logging.getLogger(__name__)

_whatsapp_sender = None


def _get_whatsapp_sender():
    global _whatsapp_sender
    if _whatsapp_sender is None:
        try:
            from argus.mac.api.whatsapp import TwilioMediaSender
            _whatsapp_sender = TwilioMediaSender()
        except Exception as e:
            logger.warning(f"WhatsApp sender unavailable: {e}")
    return _whatsapp_sender


async def run(state: Dict[str, Any]) -> Dict[str, Any]:
    """Alert node: save events, store evidence, dispatch WhatsApp for HIGH/CRITICAL."""
    tracker = get_tracker()
    cam_id = state["cam_id"]
    frame_no = state["frame_no"]

    for event in state.get("events_to_log", []):
        severity = event.get("severity", "none")
        try:
            await tracker.record(
                cam_id=event.get("cam_id", cam_id),
                frame_no=event.get("frame_no", frame_no),
                severity=severity,
                event_type=event.get("event_type", "unknown"),
                description=event.get("description", ""),
                plate_text=event.get("plate_text"),
                face_count=event.get("face_count", 0),
                violence_score=event.get("violence_score", 0.0),
                crowd_count=event.get("crowd_count", 0),
                models_skipped=event.get("models_skipped", []),
                vlm_raw=event.get("vlm_raw", ""),
            )
        except Exception as e:
            logger.error(f"Failed to record event: {e}")

        if severity in ("high", "critical") and state.get("frame_b64"):
            evidence_path = None
            try:
                evidence_path, _ = save_frame_as_evidence(
                    state["frame_b64"], cam_id, frame_no, tag=severity
                )
            except Exception as e:
                logger.error(f"Failed to save evidence: {e}")

            sender = _get_whatsapp_sender()
            if sender and config.OFFICER_WHATSAPP_NUMBERS:
                location = "Unknown"
                for cam in config.CAMERAS:
                    if cam["cam_id"] == cam_id:
                        location = cam.get("location", "Unknown")
                        break
                try:
                    asyncio.create_task(
                        sender.send_alert_with_evidence(
                            to_list=config.OFFICER_WHATSAPP_NUMBERS,
                            severity=severity, cam_id=cam_id, location=location,
                            reasons=state.get("threat_reasons", []),
                            vlm_description=state.get("vlm_description", ""),
                            evidence_image_path=evidence_path or "",
                        )
                    )
                except Exception as e:
                    logger.warning(f"WhatsApp alert failed: {e}")

    if state.get("investigation_active") and state.get("investigation_brief"):
        await _check_investigation(state)
    return state


async def _check_investigation(state: Dict[str, Any]) -> None:
    brief = state.get("investigation_brief", {})
    cam_id = state["cam_id"]
    matches = []
    if brief.get("plate_number"):
        for plate in state.get("plates_detected", []):
            if plate.get("text", "").upper() == brief["plate_number"].upper():
                matches.append(f"Plate: {brief['plate_number']}")
    vlm_desc = state.get("vlm_description", "").lower()
    if brief.get("vehicle_color") and brief["vehicle_color"].lower() in vlm_desc:
        if brief.get("vehicle_type") and brief["vehicle_type"].lower() in vlm_desc:
            matches.append(f"Vehicle: {brief['vehicle_color']} {brief['vehicle_type']}")
    if matches:
        sender = _get_whatsapp_sender()
        if sender and config.OFFICER_WHATSAPP_NUMBERS:
            try:
                ev_path = None
                if state.get("frame_b64"):
                    ev_path, _ = save_frame_as_evidence(
                        state["frame_b64"], cam_id, state["frame_no"], "investigation_hit")
                from argus.shared.schemas import InvestigationBrief
                asyncio.create_task(sender.send_investigation_hit(
                    config.OFFICER_WHATSAPP_NUMBERS, InvestigationBrief(**brief),
                    cam_id, ", ".join(matches), ev_path or ""))
            except Exception as e:
                logger.warning(f"Investigation hit notify failed: {e}")


async def run_log_only(state: Dict[str, Any]) -> Dict[str, Any]:
    """Log-only node: record low/none events without alerting."""
    tracker = get_tracker()
    for event in state.get("events_to_log", []):
        try:
            await tracker.record(
                cam_id=event.get("cam_id", state["cam_id"]),
                frame_no=event.get("frame_no", state["frame_no"]),
                severity=event.get("severity", "none"),
                event_type=event.get("event_type", "scene_normal"),
                description=event.get("description", ""),
                models_skipped=event.get("models_skipped", []),
                vlm_raw=event.get("vlm_raw", ""),
            )
        except Exception as e:
            logger.debug(f"Log-only record failed: {e}")
    return state
