"""Async SQLite storage for face evidence records."""
import json
import logging
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any

import aiosqlite

logger = logging.getLogger(__name__)

CREATE_FACE_EVIDENCE_TABLE = """
CREATE TABLE IF NOT EXISTS face_evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    cam_id TEXT NOT NULL,
    face_name TEXT NOT NULL,
    confidence REAL DEFAULT 0.0,
    frame_no INTEGER DEFAULT 0,
    face_size TEXT,
    face_description TEXT,
    full_frame_path TEXT,
    face_crop_path TEXT,
    bbox TEXT,
    frame_dimensions TEXT,
    evidence_hash TEXT,
    count INTEGER DEFAULT 1,
    created_at TEXT DEFAULT (datetime('now'))
);
"""

CREATE_FACE_EVIDENCE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_face_ev_name ON face_evidence(face_name);",
    "CREATE INDEX IF NOT EXISTS idx_face_ev_cam ON face_evidence(cam_id);",
    "CREATE INDEX IF NOT EXISTS idx_face_ev_ts ON face_evidence(timestamp);",
]


class FaceEvidenceStorage:
    """Storage class for face evidence records."""

    def __init__(self):
        self._db: Optional[aiosqlite.Connection] = None

    async def initialize(self, db: aiosqlite.Connection) -> None:
        """Initialize using an existing DB connection (shared with EventStorage)."""
        self._db = db
        await self._db.execute(CREATE_FACE_EVIDENCE_TABLE)
        for idx_sql in CREATE_FACE_EVIDENCE_INDEXES:
            await self._db.execute(idx_sql)

        # Migrations
        try:
            await self._db.execute("ALTER TABLE face_evidence ADD COLUMN count INTEGER DEFAULT 1;")
        except Exception:
            pass
        try:
            await self._db.execute("ALTER TABLE face_evidence ADD COLUMN face_description TEXT;")
        except Exception:
            pass

        await self._db.commit()
        logger.info("FaceEvidenceStorage initialized")

    async def save_face_record(self, metadata: Dict[str, Any]) -> int:
        """Save a face evidence record. Returns the row id."""
        if self._db is None:
            raise RuntimeError("FaceEvidenceStorage not initialized")

        face_name = metadata.get("face_name", "Unknown")
        
        # Only deduplicate if it's a known face
        if face_name != "Unknown":
            cursor = await self._db.execute("SELECT id, count FROM face_evidence WHERE face_name = ?", (face_name,))
            row = await cursor.fetchone()
            
            if row:
                record_id, current_count = row
                new_count = current_count + 1
                await self._db.execute(
                    """UPDATE face_evidence SET 
                       timestamp=?, cam_id=?, confidence=?, frame_no=?,
                       face_size=?, face_description=?, full_frame_path=?, face_crop_path=?,
                       bbox=?, frame_dimensions=?, evidence_hash=?, count=?
                       WHERE id=?""",
                    (
                        metadata.get("timestamp", datetime.utcnow().isoformat()),
                        metadata.get("cam_id", ""),
                        metadata.get("confidence", 0.0),
                        metadata.get("frame_no", 0),
                        metadata.get("face_size", "unknown"),
                        metadata.get("face_description", ""),
                        metadata.get("full_frame_path", ""),
                        metadata.get("face_crop_path", ""),
                        json.dumps(metadata.get("bbox", [])),
                        json.dumps(metadata.get("frame_dimensions", [])),
                        metadata.get("evidence_hash", ""),
                        new_count,
                        record_id
                    )
                )
                await self._db.commit()
                logger.debug(f"Face evidence updated id={record_id} name={face_name} count={new_count}")
                return record_id

        # Insert new record (either Unknown, or known face not seen before)
        cursor = await self._db.execute(
            """INSERT INTO face_evidence
               (timestamp, cam_id, face_name, confidence, frame_no,
                face_size, face_description, full_frame_path, face_crop_path,
                bbox, frame_dimensions, evidence_hash, count)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                metadata.get("timestamp", datetime.utcnow().isoformat()),
                metadata.get("cam_id", ""),
                face_name,
                metadata.get("confidence", 0.0),
                metadata.get("frame_no", 0),
                metadata.get("face_size", "unknown"),
                metadata.get("face_description", ""),
                metadata.get("full_frame_path", ""),
                metadata.get("face_crop_path", ""),
                json.dumps(metadata.get("bbox", [])),
                json.dumps(metadata.get("frame_dimensions", [])),
                metadata.get("evidence_hash", ""),
                1
            ),
        )
        await self._db.commit()
        record_id = cursor.lastrowid
        logger.debug(f"Face evidence saved id={record_id} name={face_name}")
        return record_id

    async def get_recent_faces(
        self, limit: int = 50, offset: int = 0,
        cam_filter: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Get recent face evidence records with optional filters."""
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

        query = f"SELECT * FROM face_evidence {where_clause} ORDER BY id DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        cursor = await self._db.execute(query, params)
        rows = await cursor.fetchall()
        return [self._row_to_dict(row) for row in rows]

    async def search_faces(self, query: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Search face evidence by face name (partial match)."""
        if self._db is None:
            return []

        cursor = await self._db.execute(
            "SELECT * FROM face_evidence WHERE face_name LIKE ? ORDER BY id DESC LIMIT ?",
            (f"%{query.upper()}%", limit),
        )
        rows = await cursor.fetchall()
        return [self._row_to_dict(row) for row in rows]

    async def get_face_by_id(self, face_id: int) -> Optional[Dict[str, Any]]:
        """Get a single face evidence record by ID."""
        if self._db is None:
            return None

        cursor = await self._db.execute(
            "SELECT * FROM face_evidence WHERE id = ?", (face_id,)
        )
        row = await cursor.fetchone()
        return self._row_to_dict(row) if row else None

    async def get_face_stats(self) -> Dict[str, Any]:
        """Get face detection statistics."""
        if self._db is None:
            return {"total": 0}

        # Total count
        cursor = await self._db.execute("SELECT COUNT(*) as cnt FROM face_evidence")
        row = await cursor.fetchone()
        total = row[0] if row else 0

        # Today's count (sum of counts)
        today = datetime.utcnow().strftime("%Y-%m-%d")
        cursor = await self._db.execute(
            "SELECT SUM(count) as cnt FROM face_evidence WHERE timestamp >= ?",
            (today,),
        )
        row = await cursor.fetchone()
        today_count = row[0] if row and row[0] else 0

        # Unique faces
        cursor = await self._db.execute(
            "SELECT COUNT(DISTINCT face_name) as cnt FROM face_evidence"
        )
        row = await cursor.fetchone()
        unique_faces = row[0] if row else 0

        # Most frequent face (sum by count)
        cursor = await self._db.execute(
            "SELECT face_name, SUM(count) as cnt FROM face_evidence "
            "GROUP BY face_name ORDER BY cnt DESC LIMIT 1"
        )
        row = await cursor.fetchone()
        most_frequent = {"face": row[0], "count": row[1]} if row else None

        # By camera
        cursor = await self._db.execute(
            "SELECT cam_id, COUNT(*) as cnt FROM face_evidence GROUP BY cam_id ORDER BY cnt DESC"
        )
        rows = await cursor.fetchall()
        by_camera = {row[0]: row[1] for row in rows}

        # Hourly distribution (last 24h)
        cutoff = (datetime.utcnow() - timedelta(hours=24)).isoformat()
        cursor = await self._db.execute(
            "SELECT strftime('%H', timestamp) as hour, COUNT(*) as cnt "
            "FROM face_evidence WHERE timestamp >= ? GROUP BY hour ORDER BY hour",
            (cutoff,),
        )
        rows = await cursor.fetchall()
        hourly = {row[0]: row[1] for row in rows}

        return {
            "total": total,
            "today": today_count,
            "unique_faces": unique_faces,
            "most_frequent": most_frequent,
            "by_camera": by_camera,
            "hourly_distribution": hourly,
        }

    @staticmethod
    def _row_to_dict(row) -> Dict[str, Any]:
        """Convert a database row to a dict."""
        d = dict(row)
        for field in ("bbox", "frame_dimensions"):
            if d.get(field) and isinstance(d[field], str):
                try:
                    d[field] = json.loads(d[field])
                except (json.JSONDecodeError, TypeError):
                    pass
        return d
