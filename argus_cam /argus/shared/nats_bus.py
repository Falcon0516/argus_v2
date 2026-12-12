"""NATS pub/sub bus for distributed event messaging."""
import asyncio
import json
import logging
from typing import Callable, Optional

import nats
from nats.aio.client import Client as NATSClient

from argus import config

logger = logging.getLogger(__name__)

_client: Optional[NATSClient] = None
_lock = asyncio.Lock()


async def get_client() -> NATSClient:
    """Get or create a singleton NATS client."""
    global _client
    async with _lock:
        if _client is None or _client.is_closed:
            try:
                _client = await nats.connect(config.NATS_URL)
                logger.info(f"Connected to NATS at {config.NATS_URL}")
            except Exception as e:
                logger.warning(f"NATS connection failed: {e}. Events will only use Redis.")
                raise
    return _client


async def publish(subject: str, data: dict) -> None:
    """Publish a JSON message to a NATS subject. Silently fails if NATS is down."""
    try:
        nc = await get_client()
        payload = json.dumps(data, default=str).encode()
        await nc.publish(subject, payload)
    except Exception as e:
        logger.debug(f"NATS publish to {subject} failed: {e}")


async def subscribe(subject: str, callback: Callable) -> None:
    """Subscribe to a NATS subject with an async callback."""
    try:
        nc = await get_client()

        async def _handler(msg):
            try:
                data = json.loads(msg.data.decode())
                await callback(data)
            except Exception as e:
                logger.error(f"NATS handler error on {subject}: {e}")

        await nc.subscribe(subject, cb=_handler)
        logger.info(f"Subscribed to NATS subject: {subject}")
    except Exception as e:
        logger.warning(f"NATS subscribe to {subject} failed: {e}")


async def close() -> None:
    """Close the NATS connection."""
    global _client
    if _client and not _client.is_closed:
        await _client.close()
        _client = None
        logger.info("NATS connection closed")
