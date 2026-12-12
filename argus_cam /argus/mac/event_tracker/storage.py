"""Async SQLite event storage module using aiosqlite."""
import json
import logging
from datetime import datetime, timedelta
from typing import List, Optional

import aiosqlite

from argus.shared.schemas import EventRecord, SeverityLevel

logger = logging.getLogger(__name__)

CREATE_EVENTS_TABLE = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    cam_id TEXT NOT NULL,
    frame_no INTEGER,
    severity TEXT,
    event_type TEXT,
    description TEXT,
    plate_text TEXT,
    face_count INTEGER DEFAULT 0,
    violence_score REAL DEFAULT 0.0,
    crowd_count INTEGER DEFAULT 0,
    models_skipped TEXT,
    vlm_raw TEXT,
    evidence_hash TEXT,
    locked INTEGER DEFAULT 0,
    created_at TEXT DEFAULT (datetime('now'))
);
"""

CREATE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_events_cam_ts ON events(cam_id, timestamp);",
    "CREATE INDEX IF NOT EXISTS idx_events_severity ON events(severity);",
    "CREATE INDEX IF NOT EXISTS idx_events_plate ON events(plate_text);",
    "CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);",
]

CREATE_WATCHLIST_TABLE = """
CREATE TABLE IF NOT EXISTS watchlist_plates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plate_text TEXT NOT NULL UNIQUE,
    added_by TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);
"""

CREATE_SUSPECTS_TABLE = """
CREATE TABLE IF NOT EXISTS suspects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    evidence_type TEXT NOT NULL,
    evidence_id INTEGER NOT NULL,
    identifier TEXT NOT NULL,
    reason TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);
"""


class EventStorage:
    """Async SQLite storage for Argus events."""

    def __init__(self):
        self._db: Optional[aiosqlite.Connection] = None
        self._db_path: Optional[str] = None

    async def initialize(self, db_path: str) -> None:
        """Create tables and indexes."""
        self._db_path = db_path
        self._db = await aiosqlite.connect(db_path)
        self._db.row_factory = aiosqlite.Row

        # Enable WAL mode for better concurrent read performance
        await self._db.execute("PRAGMA journal_mode=WAL;")

        await self._db.execute(CREATE_EVENTS_TABLE)
        for idx_sql in CREATE_INDEXES:
            await self._db.execute(idx_sql)
        await self._db.execute(CREATE_WATCHLIST_TABLE)
        await self._db.execute(CREATE_SUSPECTS_TABLE)

        # Initialize plate evidence storage (shares same DB connection)
        from argus.mac.event_tracker.plate_storage import PlateEvidenceStorage
        self.plate_storage = PlateEvidenceStorage()
        await self.plate_storage.initialize(self._db)

        # Initialize face evidence storage
        from argus.mac.event_tracker.face_storage import FaceEvidenceStorage
        self.face_storage = FaceEvidenceStorage()
        await self.face_storage.initialize(self._db)

        await self._db.commit()
        logger.info(f"EventStorage initialized: {db_path}")

    async def save_event(self, event: EventRecord) -> int:
        """Save an event record and return the row id."""
        if self._db is None:
            raise RuntimeError("EventStorage not initialized. Call initialize() first.")

        models_skipped_json = json.dumps(event.models_skipped)

        cursor = await self._db.execute(
            """INSERT INTO events
               (timestamp, cam_id, frame_no, severity, event_type, description,
                plate_text, face_count, violence_score, crowd_count,
                models_skipped, vlm_raw, evidence_hash, locked)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.timestamp.isoformat(),
                event.cam_id,
                event.frame_no,
                event.severity.value if isinstance(event.severity, SeverityLevel) else event.severity,
                event.event_type,
                event.description,
                event.plate_text,
                event.face_count,
                event.violence_score,
                event.crowd_count,
                models_skipped_json,
                event.vlm_raw,
                event.evidence_hash,
                1 if event.locked else 0,
            ),
        )
        await self._db.commit()
        event_id = cursor.lastrowid
        logger.debug(f"Event saved id={event_id} type={event.event_type} sev={event.severity}")
        return event_id

    async def get_recent_events(self, limit: int = 50,
                                severity_filter: Optional[str] = None) -> List[EventRecord]:
        """Get recent events, optionally filtered by severity."""
        if self._db is None:
            return []

        if severity_filter:
            cursor = await self._db.execute(
                "SELECT * FROM events WHERE severity = ? ORDER BY id DESC LIMIT ?",
                (severity_filter, limit),
            )
        else:
            cursor = await self._db.execute(
                "SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)
            )

        rows = await cursor.fetchall()
        return [self._row_to_event(row) for row in rows]

    async def get_events_by_plate(self, plate_text: str, hours: int = 24) -> List[EventRecord]:
        """Get events matching a plate number within the last N hours."""
        if self._db is None:
            return []

        cutoff = (datetime.utcnow() - timedelta(hours=hours)).isoformat()
        cursor = await self._db.execute(
            "SELECT * FROM events WHERE plate_text = ? AND timestamp >= ? ORDER BY id DESC",
            (plate_text, cutoff),
        )
        rows = await cursor.fetchall()
        return [self._row_to_event(row) for row in rows]

    async def lock_event(self, event_id: int) -> None:
        """Lock an event (mark as evidence, prevent deletion)."""
        if self._db is None:
            return
        await self._db.execute("UPDATE events SET locked = 1 WHERE id = ?", (event_id,))
        await self._db.commit()
        logger.info(f"Event {event_id} locked as evidence")

    async def get_stats(self) -> dict:
        """Get event count by severity in the last hour."""
        if self._db is None:
            return {"total": 0}

        cutoff = (datetime.utcnow() - timedelta(hours=1)).isoformat()
        cursor = await self._db.execute(
            "SELECT severity, COUNT(*) as cnt FROM events WHERE timestamp >= ? GROUP BY severity",
            (cutoff,),
        )
        rows = await cursor.fetchall()
        stats = {row["severity"]: row["cnt"] for row in rows}
        stats["total"] = sum(stats.values())
        return stats

    async def add_watchlist_plate(self, plate_text: str, added_by: str = "system") -> None:
        """Add a plate to the watchlist table."""
        if self._db is None:
            return
        try:
            await self._db.execute(
                "INSERT OR IGNORE INTO watchlist_plates (plate_text, added_by) VALUES (?, ?)",
                (plate_text, added_by),
            )
            await self._db.commit()
            logger.info(f"Watchlist plate added: {plate_text} by {added_by}")
        except Exception as e:
            logger.error(f"Failed to add watchlist plate: {e}")

    async def get_watchlist_plates(self) -> List[str]:
        """Get all watchlist plates."""
        if self._db is None:
            return []
        cursor = await self._db.execute("SELECT plate_text FROM watchlist_plates")
        rows = await cursor.fetchall()
        return [row["plate_text"] for row in rows]

    async def close(self) -> None:
        """Close the database connection."""
        if self._db:
            await self._db.close()
            self._db = None
            logger.info("EventStorage closed")

    @staticmethod
    def _row_to_event(row) -> EventRecord:
        """Convert a database row to an EventRecord."""
        models_skipped = []
        if row["models_skipped"]:
            try:
                models_skipped = json.loads(row["models_skipped"])
            except (json.JSONDecodeError, TypeError):
                models_skipped = []

        return EventRecord(
            id=row["id"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
            cam_id=row["cam_id"],
            frame_no=row["frame_no"] or 0,
            severity=SeverityLevel(row["severity"]) if row["severity"] else SeverityLevel.NONE,
            event_type=row["event_type"] or "",
            description=row["description"] or "",
            plate_text=row["plate_text"],
            face_count=row["face_count"] or 0,
            violence_score=row["violence_score"] or 0.0,
            crowd_count=row["crowd_count"] or 0,
            models_skipped=models_skipped,
            vlm_raw=row["vlm_raw"],
            evidence_hash=row["evidence_hash"],
            locked=bool(row["locked"]),
        )
