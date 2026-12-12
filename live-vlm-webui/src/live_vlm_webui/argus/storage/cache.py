"""Redis caching and Pub/Sub manager with seamless in-memory fallback."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

log = logging.getLogger("argus.storage.cache")


class CacheManager:
    """Provides high-throughput key-value caching and event publishing.

    Uses Redis if available; automatically falls back to an in-memory dictionary.
    """

    def __init__(self, redis_url: str | None = None):
        if redis_url is None:
            redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

        self.redis_client = None
        self._memory_cache: dict[str, tuple[Any, float]] = {}

        try:
            import redis

            client = redis.from_url(redis_url, socket_timeout=1.0)
            client.ping()
            self.redis_client = client
            log.info(f"Connected to Redis cache at {redis_url}")
        except Exception as e:
            log.info(f"Redis not available ({e}); using internal in-memory cache")

    def get(self, key: str) -> Any | None:
        """Retrieve value from cache."""
        if self.redis_client is not None:
            try:
                val = self.redis_client.get(key)
                return json.loads(val) if val else None
            except Exception as e:
                log.debug(f"Redis get failed: {e}")

        # Fallback to in-memory cache with expiration check
        if key in self._memory_cache:
            val, expire_at = self._memory_cache[key]
            if expire_at == 0 or expire_at > time.time():
                return val
            del self._memory_cache[key]
        return None

    def set(self, key: str, value: Any, ttl_s: int = 300) -> bool:
        """Store value with expiration in seconds."""
        payload = json.dumps(value)
        if self.redis_client is not None:
            try:
                self.redis_client.set(key, payload, ex=ttl_s if ttl_s > 0 else None)
                return True
            except Exception as e:
                log.debug(f"Redis set failed: {e}")

        expire_at = (time.time() + ttl_s) if ttl_s > 0 else 0
        self._memory_cache[key] = (value, expire_at)
        return True

    def publish(self, channel: str, message: Any) -> bool:
        """Publish a real-time event message."""
        payload = json.dumps(message) if not isinstance(message, str) else message
        if self.redis_client is not None:
            try:
                self.redis_client.publish(channel, payload)
                return True
            except Exception as e:
                log.debug(f"Redis publish failed: {e}")
        return False
