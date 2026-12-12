"""Twilio WhatsApp integration — outbound alerts + inbound webhook handler."""
import asyncio
import logging
import os
import time
from typing import List, Optional

import httpx

from argus import config
from argus.shared.evidence import save_media_as_evidence

logger = logging.getLogger(__name__)

# Lazy-init Twilio client
_twilio_client = None


def _get_twilio_client():
    global _twilio_client
    if _twilio_client is None:
        if not config.TWILIO_ACCOUNT_SID or not config.TWILIO_AUTH_TOKEN:
            logger.warning("Twilio credentials not configured. WhatsApp disabled.")
            return None
        try:
            from twilio.rest import Client
            _twilio_client = Client(config.TWILIO_ACCOUNT_SID, config.TWILIO_AUTH_TOKEN)
            logger.info("Twilio client initialized")
        except Exception as e:
            logger.error(f"Twilio client init failed: {e}")
    return _twilio_client


class TwilioMediaSender:
    """Handles all outbound WhatsApp communication via Twilio."""

    async def send_text(self, to: str, body: str) -> None:
        client = _get_twilio_client()
        if not client:
            logger.warning(f"WhatsApp send_text skipped (no client): {body[:80]}...")
            return
        loop = asyncio.get_event_loop()
        try:
            await loop.run_in_executor(None, lambda: client.messages.create(
                from_=config.TWILIO_WHATSAPP_FROM, body=body, to=to
            ))
            logger.info(f"WhatsApp text sent to {to}: {body[:60]}...")
            # Log to Redis for dashboard
            await self._log_message(to, body)
        except Exception as e:
            logger.warning(f"WhatsApp send_text failed: {e}")

    async def send_image(self, to: str, image_path: str, caption: str = "") -> None:
        client = _get_twilio_client()
        if not client or not image_path:
            return
        public_url = f"{config.ARGUS_PUBLIC_URL}/evidence/{os.path.basename(image_path)}"
        loop = asyncio.get_event_loop()
        try:
            await loop.run_in_executor(None, lambda: client.messages.create(
                from_=config.TWILIO_WHATSAPP_FROM, body=caption,
                media_url=[public_url], to=to
            ))
            logger.info(f"WhatsApp image sent to {to}: {public_url}")
        except Exception as e:
            logger.warning(f"WhatsApp send_image failed: {e}")

    async def send_video(self, to: str, video_path: str, caption: str = "") -> None:
        client = _get_twilio_client()
        if not client or not video_path:
            return
        public_url = f"{config.ARGUS_PUBLIC_URL}/evidence/{os.path.basename(video_path)}"
        loop = asyncio.get_event_loop()
        try:
            await loop.run_in_executor(None, lambda: client.messages.create(
                from_=config.TWILIO_WHATSAPP_FROM, body=caption,
                media_url=[public_url], to=to
            ))
            logger.info(f"WhatsApp video sent to {to}")
        except Exception as e:
            logger.warning(f"WhatsApp send_video failed: {e}")

    async def send_alert_with_evidence(self, to_list: List[str], severity: str,
                                       cam_id: str, location: str,
                                       reasons: List[str], vlm_description: str,
                                       evidence_image_path: str) -> None:
        text_body = (
            f"\U0001f6a8 [{severity.upper()}] {cam_id} — {location}\n"
            f"{chr(10).join(reasons)}\n"
            f"Scene: {vlm_description[:300]}"
        )
        for officer in to_list:
            if not officer:
                continue
            await self.send_text(officer, text_body)
            if evidence_image_path:
                await self.send_image(
                    officer, evidence_image_path,
                    caption=f"\U0001f4f8 Evidence — {cam_id}"
                )

    async def send_investigation_ack(self, to: str, brief) -> None:
        msg = (
            f"\U0001f50d Investigation started\n"
            f"Subject: {brief.description}\n"
            f"Last seen: {brief.location_last_seen}\n"
            f"Priority: {brief.priority.value.upper()}\n"
            f"Scanning all {len(config.CAMERAS)} cameras..."
        )
        await self.send_text(to, msg)

    async def send_investigation_hit(self, to_list: List[str], brief,
                                     cam_id: str, match_type: str,
                                     evidence_image_path: str) -> None:
        text = (
            f"\U0001f3af INVESTIGATION HIT [{match_type.upper()}]\n"
            f"Subject: {brief.description}\n"
            f"Camera: {cam_id}\n"
            f"Time: {time.strftime('%H:%M:%S')}"
        )
        for officer in to_list:
            if not officer:
                continue
            await self.send_text(officer, text)
            if evidence_image_path:
                await self.send_image(officer, evidence_image_path,
                                      caption=f"Hit on {cam_id}")

    async def _log_message(self, to: str, body: str) -> None:
        """Log sent messages to Redis for dashboard display."""
        try:
            import redis.asyncio as aioredis
            r = aioredis.Redis(host=config.REDIS_HOST, port=config.REDIS_PORT,
                               decode_responses=True)
            import json
            entry = json.dumps({
                "to": to, "body": body[:200],
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
            await r.lpush("argus:whatsapp:log", entry)
            await r.ltrim("argus:whatsapp:log", 0, 99)  # Keep last 100
            await r.close()
        except Exception:
            pass  # Redis optional


# ─── FastAPI Webhook Router ──────────────────────────────────────────────────

from fastapi import APIRouter, Request, Response, Form
from typing import Optional as Opt

whatsapp_router = APIRouter(tags=["whatsapp"])


@whatsapp_router.get("/webhook/whatsapp")
async def whatsapp_verify(request: Request):
    """Twilio webhook verification (optional for sandbox)."""
    token = request.query_params.get("hub.verify_token", "")
    challenge = request.query_params.get("hub.challenge", "ok")
    if token == config.WHATSAPP_VERIFY_TOKEN:
        return Response(content=challenge, media_type="text/plain")
    return Response(content="Invalid token", status_code=403)


@whatsapp_router.post("/webhook/whatsapp")
async def whatsapp_inbound(request: Request):
    """Handle inbound WhatsApp messages from Twilio."""
    try:
        form = await request.form()
        sender = form.get("From", "")
        body_text = form.get("Body", "")
        num_media = int(form.get("NumMedia", "0"))
        media_url = form.get("MediaUrl0", "")
        media_type = form.get("MediaContentType0", "")

        logger.info(f"WhatsApp from {sender}: text='{body_text}' media={num_media}")
        reply = ""
        sender_wa = TwilioMediaSender()

        if num_media > 0 and media_url:
            reply = await _handle_media(sender, body_text, media_url, media_type)
        else:
            reply = await _handle_text_command(sender, body_text)

        # Log inbound to Redis
        try:
            import redis.asyncio as aioredis, json
            r = aioredis.Redis(host=config.REDIS_HOST, port=config.REDIS_PORT,
                               decode_responses=True)
            entry = json.dumps({
                "from": sender, "body": body_text[:200],
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "direction": "inbound"
            })
            await r.lpush("argus:whatsapp:log", entry)
            await r.ltrim("argus:whatsapp:log", 0, 99)
            await r.close()
        except Exception:
            pass

    except Exception as e:
        logger.error(f"WhatsApp webhook error: {e}", exc_info=True)

    # Return TwiML response (Twilio requires this)
    from twilio.twiml.messaging_response import MessagingResponse
    resp = MessagingResponse()
    if reply:
        resp.message(reply)
    return Response(content=str(resp), media_type="application/xml")


async def _handle_media(sender: str, body_text: str, media_url: str,
                        media_type: str) -> str:
    """Handle inbound media (image, audio, video)."""
    # Download media from Twilio
    try:
        async with httpx.AsyncClient() as client:
            r = await client.get(media_url, auth=(
                config.TWILIO_ACCOUNT_SID, config.TWILIO_AUTH_TOKEN
            ))
            media_bytes = r.content
    except Exception as e:
        logger.error(f"Failed to download media: {e}")
        return "\u274c Failed to download media"

    if media_type.startswith("image/"):
        ext = media_type.split("/")[1].split(";")[0]
        path, _ = save_media_as_evidence(media_bytes, "officer", ext, "officer_submitted")
        if body_text.strip():
            # Start investigation with the description
            try:
                from argus.mac.master_agent.investigation import start_investigation
                asyncio.create_task(start_investigation(body_text, sender))
                return f"\U0001f4e5 Image received. Starting investigation: {body_text[:100]}"
            except Exception as e:
                logger.error(f"Investigation start failed: {e}")
                return f"\U0001f4e5 Image saved. Investigation start failed: {e}"
        return "\U0001f4e5 Image received and saved to evidence."

    elif media_type.startswith("audio/"):
        ext = "ogg" if "ogg" in media_type else "mp3"
        path, _ = save_media_as_evidence(media_bytes, "officer", ext, "voice_note")
        # Transcribe with Groq Whisper
        transcribed = ""
        try:
            import groq
            groq_client = groq.Client(api_key=config.GROQ_API_KEY)
            with open(path, "rb") as f:
                transcription = groq_client.audio.transcriptions.create(
                    model=config.GROQ_WHISPER_MODEL, file=f)
            transcribed = transcription.text
            logger.info(f"Transcribed voice note: {transcribed[:100]}")
        except Exception as e:
            logger.error(f"Whisper transcription failed: {e}")
            return f"\U0001f3a4 Voice note saved but transcription failed: {e}"

        # Start investigation with transcribed text
        try:
            from argus.mac.master_agent.investigation import start_investigation
            asyncio.create_task(start_investigation(transcribed, sender))
            return f"\U0001f3a4 Voice note: '{transcribed[:200]}'\nInvestigation started."
        except Exception as e:
            return f"\U0001f3a4 Transcribed: '{transcribed[:200]}'\nInvestigation failed: {e}"

    elif media_type.startswith("video/"):
        ext = media_type.split("/")[1].split(";")[0]
        path, _ = save_media_as_evidence(media_bytes, "officer", ext, "officer_video")
        return "\U0001f4f9 Video clip saved. Send a text description to start investigation."

    return "\U0001f4e5 Media received and saved."


async def _handle_text_command(sender: str, body_text: str) -> str:
    """Handle text-only commands from officers."""
    text = body_text.strip().lower()

    if text.startswith("/status"):
        try:
            from argus.mac.event_tracker.tracker import get_tracker
            tracker = get_tracker()
            data = await tracker.get_dashboard_data()
            stats = data["stats"]
            return (
                f"\U0001f4ca Argus Status\n"
                f"Cameras: {len(config.CAMERAS)} active\n"
                f"Events (1h): {stats.get('total', 0)}\n"
                f"  Critical: {stats.get('critical', 0)}\n"
                f"  High: {stats.get('high', 0)}\n"
                f"  Medium: {stats.get('medium', 0)}\n"
                f"  Low: {stats.get('low', 0)}\n"
                f"Watchlist plates: {len(config.WATCHLIST_PLATES)}"
            )
        except Exception as e:
            return f"Status error: {e}"

    elif text.startswith("/plates"):
        plates = config.WATCHLIST_PLATES
        if plates:
            return "\U0001f697 Watchlist plates:\n" + "\n".join(sorted(plates))
        return "\U0001f697 No plates on watchlist."

    elif text.startswith("/addplate "):
        plate = text.split("/addplate ")[1].strip().upper()
        config.WATCHLIST_PLATES.add(plate)
        try:
            from argus.mac.event_tracker.tracker import get_tracker
            tracker = get_tracker()
            await tracker.add_watchlist_plate(plate, sender)
        except Exception:
            pass
        return f"\u2705 Plate {plate} added to watchlist."

    elif text.startswith("/stop"):
        try:
            import redis.asyncio as aioredis
            r = aioredis.Redis(host=config.REDIS_HOST, port=config.REDIS_PORT)
            await r.delete("argus:investigation:active")
            await r.close()
        except Exception:
            pass
        return "\U0001f6d1 Investigation stopped."

    elif text.startswith("/help") or not text:
        return (
            "\U0001f6e1\ufe0f Argus Commands:\n"
            "/status — system status\n"
            "/plates — watchlist\n"
            "/addplate MH12AB1234 — add plate\n"
            "/stop — stop investigation\n"
            "Or send any text/voice/image to start investigation"
        )

    else:
        # Treat as investigation request
        try:
            from argus.mac.master_agent.investigation import start_investigation
            asyncio.create_task(start_investigation(body_text, sender))
            return f"\U0001f50d Investigation starting: {body_text[:100]}"
        except Exception as e:
            return f"Investigation error: {e}"
