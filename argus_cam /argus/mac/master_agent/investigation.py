"""LLM-powered investigation parser — parses officer descriptions into structured briefs."""
import asyncio
import json
import logging
import time
from typing import Optional

from argus import config
from argus.shared.schemas import InvestigationBrief, SeverityLevel

logger = logging.getLogger(__name__)


async def start_investigation(message: str, sender_whatsapp: str) -> InvestigationBrief:
    """
    Parse an officer's investigation request using Groq LLM
    and activate cross-camera surveillance.

    Args:
        message: Raw officer description (Hindi, English, or Hinglish)
        sender_whatsapp: Officer's WhatsApp number (e.g. 'whatsapp:+91...')

    Returns:
        Parsed InvestigationBrief
    """
    logger.info(f"Starting investigation from {sender_whatsapp}: {message[:100]}")

    # Parse with LLM
    brief = await _parse_with_llm(message)

    # If plate found, add to watchlist
    if brief.plate_number:
        plate = brief.plate_number.upper().strip()
        config.WATCHLIST_PLATES.add(plate)
        try:
            from argus.mac.event_tracker.tracker import get_tracker
            tracker = get_tracker()
            await tracker.add_watchlist_plate(plate, sender_whatsapp)
            logger.info(f"Plate {plate} added to watchlist from investigation")
        except Exception as e:
            logger.warning(f"Failed to save plate to DB: {e}")

    # Publish to Redis as active investigation
    try:
        import redis.asyncio as aioredis
        r = aioredis.Redis(
            host=config.REDIS_HOST, port=config.REDIS_PORT,
            decode_responses=True,
        )
        payload = {
            **brief.model_dump(mode="json"),
            "sender": sender_whatsapp,
            "started_at": time.time(),
        }
        await r.set("argus:investigation:active", json.dumps(payload))
        await r.close()
        logger.info("Investigation published to Redis")
    except Exception as e:
        logger.warning(f"Redis publish failed: {e}")

    # Send WhatsApp acknowledgement
    try:
        from argus.mac.api.whatsapp import TwilioMediaSender
        sender = TwilioMediaSender()
        await sender.send_investigation_ack(sender_whatsapp, brief)
    except Exception as e:
        logger.warning(f"WhatsApp ack failed: {e}")

    return brief


async def _parse_with_llm(message: str) -> InvestigationBrief:
    """Parse the officer's message with Groq LLM into structured data."""
    system_prompt = (
        "You are an investigation parser for an Indian police surveillance system.\n"
        "Extract structured data from an officer's description in Hindi, English, or Hinglish.\n"
        "Return ONLY valid JSON with fields: subject_type, description, vehicle_color, "
        "vehicle_type, clothing, location_last_seen, time_last_seen, plate_number, priority.\n"
        "Priority values: low/medium/high/critical.\n"
        "If a field is unknown, use null. Always include description."
    )

    try:
        from groq import AsyncGroq
        client = AsyncGroq(api_key=config.GROQ_API_KEY)

        completion = await client.chat.completions.create(
            model=config.GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": message},
            ],
            temperature=0.1,
            max_tokens=500,
            response_format={"type": "json_object"},
        )

        raw_json = completion.choices[0].message.content
        data = json.loads(raw_json)
        logger.info(f"LLM parsed investigation: {data}")

        return InvestigationBrief(
            subject_type=data.get("subject_type", "unknown"),
            description=data.get("description", message),
            vehicle_color=data.get("vehicle_color"),
            vehicle_type=data.get("vehicle_type"),
            clothing=data.get("clothing"),
            location_last_seen=data.get("location_last_seen", "unknown"),
            time_last_seen=data.get("time_last_seen"),
            plate_number=data.get("plate_number"),
            priority=SeverityLevel(data.get("priority", "medium")),
        )

    except Exception as e:
        logger.error(f"LLM parsing failed: {e}")
        # Fallback: create brief from raw text with basic extraction
        return _fallback_parse(message)


def _fallback_parse(message: str) -> InvestigationBrief:
    """Fallback parser when LLM is unavailable — basic regex extraction."""
    import re

    # Try to extract plate number (Indian format)
    plate_match = re.search(
        r'[A-Z]{2}\s?\d{1,2}\s?[A-Z]{1,3}\s?\d{4}', message.upper()
    )
    plate = plate_match.group(0).replace(" ", "") if plate_match else None

    # Try to extract colors
    colors = ["red", "blue", "white", "black", "silver", "grey", "gray",
              "green", "yellow", "maroon", "brown", "orange"]
    vehicle_color = None
    for c in colors:
        if c in message.lower():
            vehicle_color = c
            break

    # Try to extract vehicle types
    vehicles = ["alto", "swift", "innova", "scorpio", "fortuner", "bike",
                "motorcycle", "truck", "auto", "rickshaw", "bus", "car", "suv"]
    vehicle_type = None
    for v in vehicles:
        if v in message.lower():
            vehicle_type = v
            break

    return InvestigationBrief(
        subject_type="vehicle" if plate or vehicle_type else "person",
        description=message[:500],
        vehicle_color=vehicle_color,
        vehicle_type=vehicle_type,
        plate_number=plate,
        priority=SeverityLevel.MEDIUM,
    )
