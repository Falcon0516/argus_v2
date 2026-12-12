"""Parallel models node — fan-out to all 3 Windows inference servers."""
import asyncio
import logging
from typing import Any, Dict

import httpx

from argus import config

logger = logging.getLogger(__name__)


async def _call_worker(client: httpx.AsyncClient, url: str,
                       payload: dict, label: str) -> dict:
    """Call a single worker endpoint with timeout. Returns parsed JSON or empty dict."""
    try:
        resp = await client.post(url, json=payload, timeout=config.INFERENCE_TIMEOUT_S)
        if resp.status_code == 200:
            return resp.json()
        else:
            logger.warning(f"{label} returned status {resp.status_code}")
            return {}
    except httpx.TimeoutException:
        logger.debug(f"{label} timed out ({config.INFERENCE_TIMEOUT_S}s)")
        return {}
    except Exception as e:
        logger.debug(f"{label} error: {e}")
        return {}


async def run(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Parallel models node: fan-out to Win1 (YOLO+LPR), Win2 (Face), Win3 (Violence+Mob).

    Reads: frame_b64, cam_id, frame_no
    Writes: yolo_detections, plates_detected, faces_detected, violence_score, mob_score, crowd_count, models_skipped
    """
    payload = {
        "frame_b64": state["frame_b64"],
        "cam_id": state["cam_id"],
        "frame_no": state["frame_no"],
    }

    models_skipped = list(state.get("models_skipped", []))

    if config.LOCAL_INFERENCE:
        from argus.inference import roboflow_detector, plate_recognizer, deepface_detector, gemini_threat
        
        # Fan-out to cloud/local APIs
        results = await asyncio.gather(
            roboflow_detector.detect(state["frame_b64"], state["cam_id"]),
            plate_recognizer.detect(state["frame_b64"], state["cam_id"]),
            deepface_detector.detect(state["frame_b64"], state["cam_id"]),
            gemini_threat.analyze(state["frame_b64"], state["cam_id"]),
            return_exceptions=True,
        )
        
        yolo_result = results[0]
        plate_result = results[1]
        face_result = results[2]
        
        # Gemini handles both violence and mob
        threat_result = results[3]
        violence_result = threat_result
        mob_result = threat_result

    else:
        async with httpx.AsyncClient() as client:
            # Fan-out to all workers concurrently
            results = await asyncio.gather(
                _call_worker(client, f"{config.WIN1_URL}/detect/objects", payload, "Win1/YOLO"),
                _call_worker(client, f"{config.WIN1_URL}/detect/plates", payload, "Win1/LPR"),
                _call_worker(client, f"{config.WIN2_URL}/detect/faces", payload, "Win2/Face"),
                _call_worker(client, f"{config.WIN3_URL}/detect/violence", payload, "Win3/Violence"),
                _call_worker(client, f"{config.WIN3_URL}/detect/mob", payload, "Win3/Mob"),
                return_exceptions=True,
            )

        yolo_result, plate_result, face_result, violence_result, mob_result = results

    # Process YOLO detections
    if isinstance(yolo_result, dict) and "detections" in yolo_result:
        state["yolo_detections"] = yolo_result["detections"]
    else:
        state["yolo_detections"] = []
        models_skipped.append("yolo")

    # Process plate detections
    plates = []
    if isinstance(plate_result, dict) and "plates" in plate_result:
        for p in plate_result["plates"]:
            plate_text = p.get("text", "").upper().strip()
            p["watchlist_hit"] = plate_text in config.WATCHLIST_PLATES
            plates.append(p)
    else:
        models_skipped.append("lpr")
    state["plates_detected"] = plates

    # ─── Auto-capture plate evidence ────────────────────────────────────
    if plates:
        try:
            from argus.shared.plate_evidence import save_plate_evidence
            from argus.mac.event_tracker.tracker import get_tracker

            for plate in plates:
                plate_text = plate.get("text", "")
                plate_bbox = plate.get("bbox", [])
                plate_conf = plate.get("confidence", 0.0)

                if plate_text and plate_bbox and len(plate_bbox) == 4:
                    meta = await save_plate_evidence(
                        frame_b64=state["frame_b64"],
                        cam_id=state["cam_id"],
                        plate_text=plate_text,
                        plate_bbox=plate_bbox,
                        confidence=plate_conf,
                        frame_no=state["frame_no"],
                        vlm_service=state.get("vlm_service"),
                    )
                    if meta:
                        # Save to DB asynchronously
                        try:
                            tracker = get_tracker()
                            if hasattr(tracker.storage, 'plate_storage'):
                                await tracker.storage.plate_storage.save_plate_record(meta)
                        except Exception as db_err:
                            logger.debug(f"Plate DB save failed (non-critical): {db_err}")

                        # Attach plate evidence to state for downstream use
                        if "plate_evidence" not in state:
                            state["plate_evidence"] = []
                        state["plate_evidence"].append(meta)
        except Exception as e:
            logger.warning(f"Plate evidence capture failed (non-critical): {e}")

    # Process face detections
    if isinstance(face_result, dict) and "faces" in face_result:
        faces = face_result["faces"]
        state["faces_detected"] = faces
        
        # Auto-capture face evidence
        if faces:
            try:
                from argus.shared.face_evidence import save_face_evidence
                from argus.mac.event_tracker.tracker import get_tracker

                for face in faces:
                    face_name = face.get("name", "Unknown")
                    face_bbox = face.get("bbox", [])
                    face_conf = face.get("confidence", 0.0)

                    if face_name and face_bbox and len(face_bbox) == 4:
                        meta = await save_face_evidence(
                            frame_b64=state["frame_b64"],
                            cam_id=state["cam_id"],
                            face_name=face_name,
                            face_bbox=face_bbox,
                            confidence=face_conf,
                            frame_no=state["frame_no"],
                            vlm_service=state.get("vlm_service"),
                        )
                        if meta:
                            try:
                                tracker = get_tracker()
                                if hasattr(tracker.storage, 'face_storage'):
                                    await tracker.storage.face_storage.save_face_record(meta)
                            except Exception as db_err:
                                logger.debug(f"Face DB save failed: {db_err}")

                            if "face_evidence" not in state:
                                state["face_evidence"] = []
                            state["face_evidence"].append(meta)
            except Exception as e:
                logger.warning(f"Face evidence capture failed: {e}")
                
    else:
        state["faces_detected"] = []
        models_skipped.append("face")

    # Process violence score
    if isinstance(violence_result, dict) and "violence_score" in violence_result:
        state["violence_score"] = float(violence_result["violence_score"])
    else:
        state["violence_score"] = 0.0
        models_skipped.append("violence")

    # Process mob/crowd detection
    if isinstance(mob_result, dict):
        state["mob_score"] = float(mob_result.get("mob_score", 0.0))
        state["crowd_count"] = int(mob_result.get("crowd_count", 0))
    else:
        state["mob_score"] = 0.0
        state["crowd_count"] = 0
        models_skipped.append("mob")

    state["models_skipped"] = models_skipped

    logger.debug(
        f"Parallel models [{state['cam_id']}]: "
        f"yolo={len(state['yolo_detections'])}, plates={len(plates)}, "
        f"faces={len(state['faces_detected'])}, violence={state['violence_score']:.2f}, "
        f"crowd={state['crowd_count']}, skipped={models_skipped}"
    )

    return state
