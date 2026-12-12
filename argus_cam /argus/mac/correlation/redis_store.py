"""Async Redis state manager for cross-camera tracking."""
import hashlib
import json
import logging
import time
from typing import List, Optional

import redis.asyncio as aioredis

from argus import config

logger = logging.getLogger(__name__)


class CorrelationStore:
    """Redis-backed cross-camera state management."""

    def __init__(self):
        self._redis: Optional[aioredis.Redis] = None

    async def connect(self) -> None:
        self._redis = aioredis.Redis(
            host=config.REDIS_HOST, port=config.REDIS_PORT,
            decode_responses=True,
        )
        await self._redis.ping()
        logger.info("CorrelationStore connected to Redis")

    async def _ensure_connected(self) -> None:
        if self._redis is None:
            await self.connect()

    async def record_plate_sighting(self, plate_text: str, cam_id: str,
                                    frame_no: int, ts: float) -> None:
        await self._ensure_connected()
        key = f"argus:plate:{plate_text}"
        entry = json.dumps({
            "cam_id": cam_id, "frame_no": frame_no,
            "timestamp": ts, "time_str": time.strftime("%H:%M:%S", time.localtime(ts)),
        })
        await self._redis.lpush(key, entry)
        await self._redis.ltrim(key, 0, 99)
        await self._redis.expire(key, 3600)

    async def get_plate_trail(self, plate_text: str) -> List[dict]:
        await self._ensure_connected()
        key = f"argus:plate:{plate_text}"
        entries = await self._redis.lrange(key, 0, -1)
        return [json.loads(e) for e in entries]

    async def record_face_sighting(self, embedding_hash: str, cam_id: str,
                                   frame_no: int, ts: float) -> None:
        await self._ensure_connected()
        key = f"argus:face:{embedding_hash}"
        entry = json.dumps({
            "cam_id": cam_id, "frame_no": frame_no,
            "timestamp": ts, "time_str": time.strftime("%H:%M:%S", time.localtime(ts)),
        })
        await self._redis.lpush(key, entry)
        await self._redis.ltrim(key, 0, 99)
        await self._redis.expire(key, 3600)

    async def get_face_trail(self, embedding_hash: str) -> List[dict]:
        await self._ensure_connected()
        key = f"argus:face:{embedding_hash}"
        entries = await self._redis.lrange(key, 0, -1)
        return [json.loads(e) for e in entries]

    @staticmethod
    def hash_embedding(embedding: List[float]) -> str:
        """Hash first 8 floats of embedding for dedup/tracking."""
        truncated = [round(v, 2) for v in embedding[:8]]
        raw = str(truncated).encode()
        return hashlib.sha256(raw).hexdigest()[:16]

    async def get_all_plate_keys(self) -> List[str]:
        await self._ensure_connected()
        keys = []
        async for key in self._redis.scan_iter(match="argus:plate:*"):
            keys.append(key)
        return keys

    async def get_all_face_keys(self) -> List[str]:
        await self._ensure_connected()
        keys = []
        async for key in self._redis.scan_iter(match="argus:face:*"):
            keys.append(key)
        return keys

    async def close(self) -> None:
        if self._redis:
            await self._redis.close()
            self._redis = None
