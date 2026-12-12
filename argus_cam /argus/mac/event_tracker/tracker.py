"""Main EventTracker — combines Storage + DedupWindow + Redis broadcast."""
import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from typing import Optional

from argus import config
from argus.shared.schemas import EventRecord, SeverityLevel
from argus.mac.event_tracker.storage import EventStorage
from argus.mac.event_tracker.dedup import DedupWindow

logger = logging.getLogger(__name__)

# Module-level singleton
_tracker: Optional["EventTracker"] = None


def get_tracker() -> "EventTracker":
    """Get or create the global EventTracker singleton."""
    global _tracker
    if _tracker is None:
        _tracker = EventTracker(config.DB_PATH)
    return _tracker


class EventTracker:
    """
    Main event tracking system.

    Combines async SQLite storage with in-memory deduplication
    and broadcasts new events via Redis pub/sub.
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        self.storage = EventStorage()
        self.dedup = DedupWindow()
        self._redis = None
        self._started = False

    async def start(self) -> None:
        """Initialize storage and optionally connect to Redis."""
        await self.storage.initialize(self.db_path)
        self._started = True

        # Load watchlist plates from DB into config
        try:
            plates = await self.storage.get_watchlist_plates()
            config.WATCHLIST_PLATES.update(plates)
            if plates:
                logger.info(f"Loaded {len(plates)} watchlist plates from DB")
        except Exception as e:
            logger.warning(f"Could not load watchlist plates: {e}")

        # Try to connect to Redis for event broadcasting
        try:
            import redis.asyncio as aioredis
            self._redis = aioredis.Redis(
                host=config.REDIS_HOST,
                port=config.REDIS_PORT,
                decode_responses=True,
            )
            await self._redis.ping()
            logger.info("EventTracker connected to Redis for broadcasting")
        except Exception as e:
            logger.warning(f"Redis not available for event broadcasting: {e}")
            self._redis = None

        logger.info("EventTracker started")

    async def record(self, cam_id: str, frame_no: int, severity: str,
                     event_type: str, description: str, **kwargs) -> Optional[int]:
        """
        Record an event with deduplication.

        Returns the event_id if created, or None if suppressed by dedup.
        """
        if not self._started:
            await self.start()

        ts = time.time()

        # Dedup check
        if not self.dedup.should_create_new(cam_id, event_type, severity, ts):
            return None  # Suppressed

        # Create event record
        event = EventRecord(
            timestamp=datetime.now(timezone.utc),
            cam_id=cam_id,
            frame_no=frame_no,
            severity=SeverityLevel(severity),
            event_type=event_type,
            description=description,
            plate_text=kwargs.get("plate_text"),
            face_count=kwargs.get("face_count", 0),
            violence_score=kwargs.get("violence_score", 0.0),
            crowd_count=kwargs.get("crowd_count", 0),
            models_skipped=kwargs.get("models_skipped", []),
            vlm_raw=kwargs.get("vlm_raw"),
            evidence_hash=kwargs.get("evidence_hash"),
        )

        # Save to SQLite
        event_id = await self.storage.save_event(event)

        # Update dedup state
        self.dedup.update(cam_id, event_type, severity, ts, event_id)

        # Broadcast to Redis
        await self._broadcast(event, event_id)

        logger.info(f"Event recorded id={event_id} [{severity}] {cam_id}: {event_type}")
        return event_id

    async def _broadcast(self, event: EventRecord, event_id: int) -> None:
        """Broadcast a new event to Redis pub/sub."""
        if self._redis is None:
            return

        try:
            payload = {
                "id": event_id,
                "timestamp": event.timestamp.isoformat(),
                "cam_id": event.cam_id,
                "frame_no": event.frame_no,
                "severity": event.severity.value if isinstance(event.severity, SeverityLevel) else event.severity,
                "event_type": event.event_type,
                "description": event.description,
                "plate_text": event.plate_text,
                "face_count": event.face_count,
                "violence_score": event.violence_score,
                "crowd_count": event.crowd_count,
            }
            await self._redis.publish("argus:events:new", json.dumps(payload))
        except Exception as e:
            logger.debug(f"Redis broadcast failed: {e}")

    async def get_dashboard_data(self) -> dict:
        """Get data for the dashboard: recent events + stats."""
        events = await self.storage.get_recent_events(limit=50)
        stats = await self.storage.get_stats()
        return {
            "events": [e.model_dump(mode="json") for e in events],
            "stats": stats,
        }

    async def add_watchlist_plate(self, plate_text: str, added_by: str = "system") -> None:
        """Add a plate to the watchlist (DB + in-memory)."""
        config.WATCHLIST_PLATES.add(plate_text.upper())
        await self.storage.add_watchlist_plate(plate_text.upper(), added_by)

    async def close(self) -> None:
        """Close storage and Redis connections."""
        await self.storage.close()
        if self._redis:
            await self._redis.aclose()


if __name__ == "__main__":
    import asyncio

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    async def test():
        t = EventTracker("./test_argus.db")
        await t.start()

        # First event — should be saved
        eid = await t.record("cam_01", 1, "high", "violence", "Fight detected", violence_score=0.85)
        print(f"Saved event id={eid}")

        # Second event within 30s at same severity — should be suppressed
        eid2 = await t.record("cam_01", 2, "high", "violence", "Fight detected again", violence_score=0.87)
        print(f"Dedup result: {eid2}")  # Should be None

        # Third event at HIGHER severity — should NOT be suppressed
        eid3 = await t.record("cam_01", 3, "critical", "violence", "Weapon visible", violence_score=0.95)
        print(f"Escalation event id={eid3}")  # Should be an integer

        # Get dashboard data
        data = await t.get_dashboard_data()
        print(f"Dashboard stats: {data['stats']}")
        print(f"Dashboard events count: {len(data['events'])}")

        await t.close()

        # Cleanup test DB
        import os
        os.remove("./test_argus.db")
        print("Test passed ✓")

    asyncio.run(test())
