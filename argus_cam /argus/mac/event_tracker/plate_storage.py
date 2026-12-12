"""Async SQLite storage for license plate evidence records."""
import json
import logging
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any

import aiosqlite

logger = logging.getLogger(__name__)

CREATE_PLATE_EVIDENCE_TABLE = """
CREATE TABLE IF NOT EXISTS plate_evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    cam_id TEXT NOT NULL,
    plate_text TEXT NOT NULL,
    confidence REAL DEFAULT 0.0,
    frame_no INTEGER DEFAULT 0,
    vehicle_color TEXT,
    vehicle_color_hex TEXT,
    vehicle_color_rgb TEXT,
    color_confidence REAL DEFAULT 0.0,
    vehicle_size TEXT,
    vehicle_description TEXT,
    full_frame_path TEXT,
    vehicle_crop_path TEXT,
    plate_crop_path TEXT,
    bbox TEXT,
    frame_dimensions TEXT,
    evidence_hash TEXT,
    count INTEGER DEFAULT 1,
    created_at TEXT DEFAULT (datetime('now'))
);
"""

CREATE_PLATE_EVIDENCE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_plate_ev_text ON plate_evidence(plate_text);",
    "CREATE INDEX IF NOT EXISTS idx_plate_ev_cam ON plate_evidence(cam_id);",
    "CREATE INDEX IF NOT EXISTS idx_plate_ev_ts ON plate_evidence(timestamp);",
]


class PlateEvidenceStorage:
    """Storage class for plate evidence records."""

    def __init__(self):
        self._db: Optional[aiosqlite.Connection] = None

    async def initialize(self, db: aiosqlite.Connection) -> None:
        """Initialize using an existing DB connection (shared with EventStorage)."""
        self._db = db
        await self._db.execute(CREATE_PLATE_EVIDENCE_TABLE)
        for idx_sql in CREATE_PLATE_EVIDENCE_INDEXES:
            await self._db.execute(idx_sql)
        
        # Migrations
        try:
            await self._db.execute("ALTER TABLE plate_evidence ADD COLUMN count INTEGER DEFAULT 1;")
        except Exception:
            pass
        try:
            await self._db.execute("ALTER TABLE plate_evidence ADD COLUMN vehicle_description TEXT;")
        except Exception:
            pass
            
        await self._db.commit()
        logger.info("PlateEvidenceStorage initialized")

    async def save_plate_record(self, metadata: Dict[str, Any]) -> int:
        """Save a plate evidence record. Returns the row id."""
        if self._db is None:
            raise RuntimeError("PlateEvidenceStorage not initialized")

        plate_text = metadata.get("plate_text", "")
        
        # Check for existing plate for deduplication
        cursor = await self._db.execute("SELECT id, count FROM plate_evidence WHERE plate_text = ?", (plate_text,))
        row = await cursor.fetchone()
        
        if row and plate_text:
            record_id, current_count = row
            new_count = current_count + 1
            await self._db.execute(
                """UPDATE plate_evidence SET 
                   timestamp=?, cam_id=?, confidence=?, frame_no=?,
                   vehicle_color=?, vehicle_color_hex=?, vehicle_color_rgb=?,
                   color_confidence=?, vehicle_size=?, vehicle_description=?,
                   full_frame_path=?, vehicle_crop_path=?, plate_crop_path=?,
                   bbox=?, frame_dimensions=?, evidence_hash=?, count=?
                   WHERE id=?""",
                (
                    metadata.get("timestamp", datetime.utcnow().isoformat()),
                    metadata.get("cam_id", ""),
                    metadata.get("confidence", 0.0),
                    metadata.get("frame_no", 0),
                    metadata.get("vehicle_color", "unknown"),
                    metadata.get("vehicle_color_hex", "#808080"),
                    json.dumps(metadata.get("vehicle_color_rgb", [128, 128, 128])),
                    metadata.get("color_confidence", 0.0),
                    metadata.get("vehicle_size", "unknown"),
                    metadata.get("vehicle_description", ""),
                    metadata.get("full_frame_path", ""),
                    metadata.get("vehicle_crop_path", ""),
                    metadata.get("plate_crop_path", ""),
                    json.dumps(metadata.get("bbox", [])),
                    json.dumps(metadata.get("frame_dimensions", [])),
                    metadata.get("evidence_hash", ""),
                    new_count,
                    record_id
                )
            )
            await self._db.commit()
            logger.debug(f"Plate evidence updated id={record_id} plate={plate_text} count={new_count}")
            return record_id
        else:
            cursor = await self._db.execute(
                """INSERT INTO plate_evidence
                   (timestamp, cam_id, plate_text, confidence, frame_no,
                    vehicle_color, vehicle_color_hex, vehicle_color_rgb,
                    color_confidence, vehicle_size, vehicle_description,
                    full_frame_path, vehicle_crop_path, plate_crop_path,
                    bbox, frame_dimensions, evidence_hash, count)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    metadata.get("timestamp", datetime.utcnow().isoformat()),
                    metadata.get("cam_id", ""),
                    plate_text,
                    metadata.get("confidence", 0.0),
                    metadata.get("frame_no", 0),
                    metadata.get("vehicle_color", "unknown"),
                    metadata.get("vehicle_color_hex", "#808080"),
                    json.dumps(metadata.get("vehicle_color_rgb", [128, 128, 128])),
                    metadata.get("color_confidence", 0.0),
                    metadata.get("vehicle_size", "unknown"),
                    metadata.get("vehicle_description", ""),
                    metadata.get("full_frame_path", ""),
                    metadata.get("vehicle_crop_path", ""),
                    metadata.get("plate_crop_path", ""),
                    json.dumps(metadata.get("bbox", [])),
                    json.dumps(metadata.get("frame_dimensions", [])),
                    metadata.get("evidence_hash", ""),
                    1
                ),
            )
            await self._db.commit()
            record_id = cursor.lastrowid
            logger.debug(f"Plate evidence saved id={record_id} plate={plate_text}")
            return record_id

    async def get_recent_plates(
        self, limit: int = 50, offset: int = 0,
        cam_filter: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Get recent plate evidence records with optional filters."""
        if self._db is None:
            return []

        conditions = []
        params = []

        if cam_filter:
            conditions.append("cam_id = ?")
            params.append(cam_filter)
        if date_from:
            conditions.append("timestamp >= ?")
            params.append(date_from)
        if date_to:
            conditions.append("timestamp <= ?")
            params.append(date_to)

        where_clause = ""
        if conditions:
            where_clause = "WHERE " + " AND ".join(conditions)

        query = f"SELECT * FROM plate_evidence {where_clause} ORDER BY id DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        cursor = await self._db.execute(query, params)
        rows = await cursor.fetchall()
        return [self._row_to_dict(row) for row in rows]

    async def search_plates(self, query: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Search plate evidence by plate text (partial match)."""
        if self._db is None:
            return []

        cursor = await self._db.execute(
            "SELECT * FROM plate_evidence WHERE plate_text LIKE ? ORDER BY id DESC LIMIT ?",
            (f"%{query.upper()}%", limit),
        )
        rows = await cursor.fetchall()
        return [self._row_to_dict(row) for row in rows]

    async def get_plate_by_id(self, plate_id: int) -> Optional[Dict[str, Any]]:
        """Get a single plate evidence record by ID."""
        if self._db is None:
            return None

        cursor = await self._db.execute(
            "SELECT * FROM plate_evidence WHERE id = ?", (plate_id,)
        )
        row = await cursor.fetchone()
        return self._row_to_dict(row) if row else None

    async def get_plate_stats(self) -> Dict[str, Any]:
        """Get plate detection statistics."""
        if self._db is None:
            return {"total": 0}

        # Total count
        cursor = await self._db.execute("SELECT COUNT(*) as cnt FROM plate_evidence")
        row = await cursor.fetchone()
        total = row[0] if row else 0

        # Today's count (sum of counts)
        today = datetime.utcnow().strftime("%Y-%m-%d")
        cursor = await self._db.execute(
            "SELECT SUM(count) as cnt FROM plate_evidence WHERE timestamp >= ?",
            (today,),
        )
        row = await cursor.fetchone()
        today_count = row[0] if row and row[0] else 0

        # Unique plates
        cursor = await self._db.execute(
            "SELECT COUNT(DISTINCT plate_text) as cnt FROM plate_evidence"
        )
        row = await cursor.fetchone()
        unique_plates = row[0] if row else 0

        # Most frequent plate
        cursor = await self._db.execute(
            "SELECT plate_text, count FROM plate_evidence "
            "ORDER BY count DESC LIMIT 1"
        )
        row = await cursor.fetchone()
        most_frequent = {"plate": row[0], "count": row[1]} if row else None

        # By camera
        cursor = await self._db.execute(
            "SELECT cam_id, COUNT(*) as cnt FROM plate_evidence GROUP BY cam_id ORDER BY cnt DESC"
        )
        rows = await cursor.fetchall()
        by_camera = {row[0]: row[1] for row in rows}

        # Hourly distribution (last 24h)
        cutoff = (datetime.utcnow() - timedelta(hours=24)).isoformat()
        cursor = await self._db.execute(
            "SELECT strftime('%H', timestamp) as hour, COUNT(*) as cnt "
            "FROM plate_evidence WHERE timestamp >= ? GROUP BY hour ORDER BY hour",
            (cutoff,),
        )
        rows = await cursor.fetchall()
        hourly = {row[0]: row[1] for row in rows}

        # Recent unique plates (last 10)
        cursor = await self._db.execute(
            "SELECT plate_text, timestamp as last_seen, count "
            "FROM plate_evidence ORDER BY last_seen DESC LIMIT 10"
        )
        rows = await cursor.fetchall()
        recent_unique = [
            {"plate": row[0], "last_seen": row[1], "count": row[2]}
            for row in rows
        ]

        return {
            "total": total,
            "today": today_count,
            "unique_plates": unique_plates,
            "most_frequent": most_frequent,
            "by_camera": by_camera,
            "hourly_distribution": hourly,
            "recent_unique": recent_unique,
        }

    @staticmethod
    def _row_to_dict(row) -> Dict[str, Any]:
        """Convert a database row to a dict."""
        d = dict(row)
        # Parse JSON fields
        for field in ("bbox", "frame_dimensions", "vehicle_color_rgb"):
            if d.get(field) and isinstance(d[field], str):
                try:
                    d[field] = json.loads(d[field])
                except (json.JSONDecodeError, TypeError):
                    pass
        return d
