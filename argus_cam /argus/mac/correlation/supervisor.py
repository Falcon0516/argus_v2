"""Cross-camera supervisor — detects multi-camera plate/face trails."""
import asyncio
import json
import logging
import time
from typing import List

from argus import config
from argus.mac.correlation.redis_store import CorrelationStore
from argus.mac.event_tracker.tracker import get_tracker

logger = logging.getLogger(__name__)


async def run_supervisor():
    """
    Background task: every 15s, scan Redis for plate/face sightings
    across multiple cameras and generate cross-camera trail alerts.
    """
    store = CorrelationStore()
    try:
        await store.connect()
    except Exception as e:
        logger.warning(f"Supervisor: Redis unavailable, exiting: {e}")
        return

    logger.info("Cross-camera supervisor started")

    while True:
        try:
            await _check_plate_trails(store)
            await _check_face_trails(store)
        except Exception as e:
            logger.error(f"Supervisor cycle error: {e}")

        await asyncio.sleep(15)


async def _check_plate_trails(store: CorrelationStore) -> None:
    """Check for plates seen on multiple cameras."""
    keys = await store.get_all_plate_keys()

    for key in keys:
        plate_text = key.replace("argus:plate:", "")
        trail = await store.get_plate_trail(plate_text)

        if len(trail) < 2:
            continue

        # Check unique cameras
        cam_ids = list(dict.fromkeys(e["cam_id"] for e in trail))  # Ordered unique
        if len(cam_ids) < 2:
            continue

        # Check if we already alerted (dedup via Redis key)
        dedup_key = f"argus:cross_cam_alert:plate:{plate_text}"
        try:
            import redis.asyncio as aioredis
            r = aioredis.Redis(host=config.REDIS_HOST, port=config.REDIS_PORT,
                               decode_responses=True)
            if await r.exists(dedup_key):
                await r.close()
                continue
            await r.setex(dedup_key, 300, "1")  # 5-min cooldown
            await r.close()
        except Exception:
            pass

        # Calculate time span
        timestamps = [e["timestamp"] for e in trail]
        time_span = max(timestamps) - min(timestamps)
        time_span_str = f"{time_span:.0f}s" if time_span < 60 else f"{time_span/60:.1f}min"

        # Log event
        tracker = get_tracker()
        desc = f"Vehicle {plate_text} seen on: {', '.join(cam_ids)} ({time_span_str})"
        await tracker.record(
            cam_id=cam_ids[0], frame_no=0,
            severity="medium", event_type="cross_cam_plate_trail",
            description=desc, plate_text=plate_text,
        )

        # WhatsApp alert
        if config.OFFICER_WHATSAPP_NUMBERS:
            try:
                from argus.mac.api.whatsapp import TwilioMediaSender
                sender = TwilioMediaSender()
                text = (
                    f"\U0001f697 Cross-camera trail: {plate_text}\n"
                    f"Cameras: {', '.join(cam_ids)}\n"
                    f"Time span: {time_span_str}"
                )
                for officer in config.OFFICER_WHATSAPP_NUMBERS:
                    if officer:
                        asyncio.create_task(sender.send_text(officer, text))
            except Exception as e:
                logger.warning(f"Cross-cam plate alert failed: {e}")

        logger.info(f"Cross-camera plate trail: {plate_text} on {cam_ids}")


async def _check_face_trails(store: CorrelationStore) -> None:
    """Check for faces seen on multiple cameras within 10 minutes."""
    keys = await store.get_all_face_keys()

    for key in keys:
        face_hash = key.replace("argus:face:", "")
        trail = await store.get_face_trail(face_hash)

        if len(trail) < 2:
            continue

        cam_ids = list(dict.fromkeys(e["cam_id"] for e in trail))
        if len(cam_ids) < 2:
            continue

        # Check time window (10 minutes)
        timestamps = [e["timestamp"] for e in trail]
        time_span = max(timestamps) - min(timestamps)
        if time_span > 600:  # More than 10 minutes
            continue

        # Dedup
        dedup_key = f"argus:cross_cam_alert:face:{face_hash}"
        try:
            import redis.asyncio as aioredis
            r = aioredis.Redis(host=config.REDIS_HOST, port=config.REDIS_PORT,
                               decode_responses=True)
            if await r.exists(dedup_key):
                await r.close()
                continue
            await r.setex(dedup_key, 300, "1")
            await r.close()
        except Exception:
            pass

        time_span_str = f"{time_span:.0f}s" if time_span < 60 else f"{time_span/60:.1f}min"

        # Log event
        tracker = get_tracker()
        desc = f"Same face on: {', '.join(cam_ids)} ({time_span_str})"
        await tracker.record(
            cam_id=cam_ids[0], frame_no=0,
            severity="low", event_type="cross_cam_face_trail",
            description=desc,
        )

        # WhatsApp alert
        if config.OFFICER_WHATSAPP_NUMBERS:
            try:
                from argus.mac.api.whatsapp import TwilioMediaSender
                sender = TwilioMediaSender()
                text = (
                    f"\U0001f9d1 Cross-camera face trail\n"
                    f"Cameras: {', '.join(cam_ids)}\n"
                    f"Time span: {time_span_str}"
                )
                for officer in config.OFFICER_WHATSAPP_NUMBERS:
                    if officer:
                        asyncio.create_task(sender.send_text(officer, text))
            except Exception as e:
                logger.warning(f"Cross-cam face alert failed: {e}")

        logger.info(f"Cross-camera face trail: {face_hash[:8]} on {cam_ids}")
