"""Surveillance database manager using SQLite with FTS5 full-text indexing."""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

log = logging.getLogger("argus.storage.db")


class SurveillanceDB:
    """Thread-safe SQLite database for structured surveillance logs, entities, and sightings."""

    def __init__(self, db_path: str | Path | None = None):
        if db_path is None:
            db_path = os.environ.get("ARGUS_DB_PATH", "data/argus_surveillance.db")
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._init_schema()
        log.info(f"SurveillanceDB initialized at {self.db_path}")

    def _get_connection(self) -> sqlite3.Connection:
        """Get or create a thread-local SQLite connection."""
        if not hasattr(self._local, "conn") or self._local.conn is None:
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=20.0,
                check_same_thread=False,
                isolation_level=None,  # Autocommit mode
            )
            conn.row_factory = sqlite3.Row
            # Enable WAL mode for high concurrency
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            self._local.conn = conn
        return self._local.conn

    def _init_schema(self):
        """Create tables and FTS5 search index."""
        conn = self._get_connection()
        cur = conn.cursor()

        # 1. Events Table
        cur.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                model TEXT NOT NULL,
                label TEXT NOT NULL,
                severity TEXT NOT NULL,
                confidence REAL NOT NULL,
                scene_description TEXT,
                nlp_summary TEXT,
                attributes_json TEXT
            );
        """)

        # 2. Events FTS5 Virtual Table for full-text searches
        cur.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
                event_id UNINDEXED,
                camera_id,
                model,
                label,
                severity,
                scene_description,
                nlp_summary,
                attributes_text
            );
        """)

        # 3. Detections Table
        cur.execute("""
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id INTEGER,
                timestamp TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                model TEXT NOT NULL,
                label TEXT NOT NULL,
                confidence REAL NOT NULL,
                bbox_json TEXT,
                crop_path TEXT,
                attributes_json TEXT,
                FOREIGN KEY (event_id) REFERENCES events(id) ON DELETE SET NULL
            );
        """)

        # 4. Global Entities Table (Cross-camera tracked persons, vehicles, faces, suspects)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS entities (
                entity_id TEXT PRIMARY KEY,
                entity_type TEXT NOT NULL,
                is_suspect INTEGER DEFAULT 0,
                label TEXT NOT NULL,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                last_camera_id TEXT NOT NULL,
                feature_vector_json TEXT,
                attributes_json TEXT
            );
        """)

        # 5. Entity Sightings Table (Historical sightings across cameras)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS entity_sightings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                entity_id TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                confidence REAL NOT NULL,
                bbox_json TEXT,
                crop_path TEXT,
                detection_id INTEGER,
                FOREIGN KEY (entity_id) REFERENCES entities(entity_id) ON DELETE CASCADE,
                FOREIGN KEY (detection_id) REFERENCES detections(id) ON DELETE SET NULL
            );
        """)

        # Indexes for fast lookup
        cur.execute("CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_events_camera ON events(camera_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_detections_timestamp ON detections(timestamp);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_entities_suspect ON entities(is_suspect);")
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_sightings_entity ON entity_sightings(entity_id);"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_sightings_timestamp ON entity_sightings(timestamp);"
        )

    # -------------------------------------------------------------------------
    # Event Logging Operations
    # -------------------------------------------------------------------------
    def insert_event(
        self,
        camera_id: str,
        model: str,
        label: str,
        severity: str,
        confidence: float,
        scene_description: str = "",
        nlp_summary: str = "",
        attributes: dict[str, Any] | None = None,
        timestamp: str | None = None,
    ) -> int:
        """Insert a security event and update FTS5 search index."""
        ts = timestamp or datetime.now().isoformat()
        attrs = attributes or {}
        attrs_json = json.dumps(attrs)
        attrs_text = " ".join(f"{k}:{v}" for k, v in attrs.items())

        conn = self._get_connection()
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO events (timestamp, camera_id, model, label, severity, confidence, scene_description, nlp_summary, attributes_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                ts,
                camera_id,
                model,
                label,
                severity,
                confidence,
                scene_description,
                nlp_summary,
                attrs_json,
            ),
        )
        event_id = cur.lastrowid

        # Insert into FTS5
        cur.execute(
            """
            INSERT INTO events_fts (event_id, camera_id, model, label, severity, scene_description, nlp_summary, attributes_text)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                event_id,
                camera_id,
                model,
                label,
                severity,
                scene_description,
                nlp_summary,
                attrs_text,
            ),
        )
        return event_id

    def insert_detection(
        self,
        camera_id: str,
        model: str,
        label: str,
        confidence: float,
        bbox: tuple[float, float, float, float] | list[float] | None = None,
        crop_path: str | None = None,
        attributes: dict[str, Any] | None = None,
        event_id: int | None = None,
        timestamp: str | None = None,
    ) -> int:
        """Insert a raw object detection record."""
        ts = timestamp or datetime.now().isoformat()
        attrs_json = json.dumps(attributes or {})
        bbox_json = json.dumps(bbox) if bbox else None

        conn = self._get_connection()
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO detections (event_id, timestamp, camera_id, model, label, confidence, bbox_json, crop_path, attributes_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (event_id, ts, camera_id, model, label, confidence, bbox_json, crop_path, attrs_json),
        )
        return cur.lastrowid

    # -------------------------------------------------------------------------
    # Entity & Cross-Camera Operations
    # -------------------------------------------------------------------------
    def upsert_entity(
        self,
        entity_id: str,
        entity_type: str,
        label: str,
        camera_id: str,
        is_suspect: bool = False,
        feature_vector: list[float] | None = None,
        attributes: dict[str, Any] | None = None,
        timestamp: str | None = None,
    ) -> str:
        """Create or update a global tracked entity."""
        ts = timestamp or datetime.now().isoformat()
        vec_json = json.dumps(feature_vector) if feature_vector else None
        attrs_json = json.dumps(attributes or {})

        conn = self._get_connection()
        cur = conn.cursor()
        cur.execute(
            "SELECT first_seen, is_suspect FROM entities WHERE entity_id = ?;", (entity_id,)
        )
        row = cur.fetchone()

        if row:
            # Preserve existing first_seen and suspect status unless explicitly flagged
            suspect_val = 1 if (is_suspect or row["is_suspect"]) else 0
            cur.execute(
                """
                UPDATE entities
                SET last_seen = ?, last_camera_id = ?, label = ?, is_suspect = ?,
                    feature_vector_json = COALESCE(?, feature_vector_json),
                    attributes_json = ?
                WHERE entity_id = ?;
                """,
                (ts, camera_id, label, suspect_val, vec_json, attrs_json, entity_id),
            )
        else:
            cur.execute(
                """
                INSERT INTO entities (entity_id, entity_type, is_suspect, label, first_seen, last_seen, last_camera_id, feature_vector_json, attributes_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    entity_id,
                    entity_type,
                    1 if is_suspect else 0,
                    label,
                    ts,
                    ts,
                    camera_id,
                    vec_json,
                    attrs_json,
                ),
            )
        return entity_id

    def insert_sighting(
        self,
        entity_id: str,
        camera_id: str,
        confidence: float,
        bbox: tuple[float, float, float, float] | list[float] | None = None,
        crop_path: str | None = None,
        detection_id: int | None = None,
        timestamp: str | None = None,
    ) -> int:
        """Record an entity sighting at a specific camera and timestamp."""
        ts = timestamp or datetime.now().isoformat()
        bbox_json = json.dumps(bbox) if bbox else None

        conn = self._get_connection()
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO entity_sightings (entity_id, camera_id, timestamp, confidence, bbox_json, crop_path, detection_id)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (entity_id, camera_id, ts, confidence, bbox_json, crop_path, detection_id),
        )
        return cur.lastrowid

    def flag_suspect(self, entity_id: str, is_suspect: bool = True) -> bool:
        """Mark or unmark an entity as a suspect."""
        conn = self._get_connection()
        cur = conn.cursor()
        cur.execute(
            "UPDATE entities SET is_suspect = ? WHERE entity_id = ?;",
            (1 if is_suspect else 0, entity_id),
        )
        return cur.rowcount > 0

    def get_entity(self, entity_id: str) -> dict[str, Any] | None:
        """Retrieve entity details by ID."""
        conn = self._get_connection()
        cur = conn.cursor()
        cur.execute("SELECT * FROM entities WHERE entity_id = ?;", (entity_id,))
        row = cur.fetchone()
        if not row:
            return None
        res = dict(row)
        res["feature_vector"] = (
            json.loads(res["feature_vector_json"]) if res["feature_vector_json"] else None
        )
        res["attributes"] = json.loads(res["attributes_json"]) if res["attributes_json"] else {}
        return res

    def list_entities(
        self,
        entity_type: str | None = None,
        only_suspects: bool = False,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List tracked entities."""
        conn = self._get_connection()
        cur = conn.cursor()
        clauses = []
        params = []
        if entity_type:
            clauses.append("entity_type = ?")
            params.append(entity_type)
        if only_suspects:
            clauses.append("is_suspect = 1")
        where_str = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT * FROM entities {where_str} ORDER BY last_seen DESC LIMIT ?;"
        params.append(limit)
        cur.execute(query, params)
        rows = cur.fetchall()
        entities = []
        for r in rows:
            d = dict(r)
            d["attributes"] = json.loads(d["attributes_json"]) if d["attributes_json"] else {}
            entities.append(d)
        return entities

    def get_entity_sightings(self, entity_id: str) -> list[dict[str, Any]]:
        """Retrieve all sightings for an entity in chronological order."""
        conn = self._get_connection()
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM entity_sightings WHERE entity_id = ? ORDER BY timestamp ASC;",
            (entity_id,),
        )
        sightings = []
        for r in cur.fetchall():
            s = dict(r)
            s["bbox"] = json.loads(s["bbox_json"]) if s["bbox_json"] else None
            sightings.append(s)
        return sightings

    def find_matching_entities(
        self,
        query_vector: list[float],
        entity_type: str | None = None,
        threshold: float = 0.70,
        limit: int = 10,
    ) -> list[tuple[dict[str, Any], float]]:
        """Search entities by cosine similarity of feature vectors."""
        conn = self._get_connection()
        cur = conn.cursor()
        query = "SELECT * FROM entities WHERE feature_vector_json IS NOT NULL"
        params = []
        if entity_type:
            query += " AND entity_type = ?"
            params.append(entity_type)
        cur.execute(query, params)

        def cosine_sim(a: list[float], b: list[float]) -> float:
            if not a or not b or len(a) != len(b):
                return 0.0
            dot = sum(x * y for x, y in zip(a, b))
            norm_a = math.sqrt(sum(x * x for x in a))
            norm_b = math.sqrt(sum(y * y for y in b))
            if norm_a == 0.0 or norm_b == 0.0:
                return 0.0
            return dot / (norm_a * norm_b)

        matches = []
        for r in cur.fetchall():
            d = dict(r)
            vec = json.loads(d["feature_vector_json"])
            sim = cosine_sim(query_vector, vec)
            if sim >= threshold:
                d["attributes"] = json.loads(d["attributes_json"]) if d["attributes_json"] else {}
                matches.append((d, sim))

        matches.sort(key=lambda x: x[1], reverse=True)
        return matches[:limit]

    # -------------------------------------------------------------------------
    # Full-Text Search & Temporal Query Operations
    # -------------------------------------------------------------------------
    def search_events(
        self,
        query_text: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        camera_id: str | None = None,
        severity: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Query events using FTS5 full-text search combined with temporal and metadata filters."""
        conn = self._get_connection()
        cur = conn.cursor()

        if query_text and query_text.strip():
            # Use FTS5 virtual table
            fts_query = query_text.replace("'", "''").strip()
            sql = """
                SELECT e.* FROM events e
                JOIN events_fts fts ON e.id = fts.event_id
                WHERE events_fts MATCH ?
            """
            params: list[Any] = [fts_query]
            if start_time:
                sql += " AND e.timestamp >= ?"
                params.append(start_time)
            if end_time:
                sql += " AND e.timestamp <= ?"
                params.append(end_time)
            if camera_id:
                sql += " AND e.camera_id = ?"
                params.append(camera_id)
            if severity:
                sql += " AND e.severity = ?"
                params.append(severity)
            sql += " ORDER BY e.timestamp DESC LIMIT ?;"
            params.append(limit)
        else:
            sql = "SELECT * FROM events WHERE 1=1"
            params = []
            if start_time:
                sql += " AND timestamp >= ?"
                params.append(start_time)
            if end_time:
                sql += " AND timestamp <= ?"
                params.append(end_time)
            if camera_id:
                sql += " AND camera_id = ?"
                params.append(camera_id)
            if severity:
                sql += " AND severity = ?"
                params.append(severity)
            sql += " ORDER BY timestamp DESC LIMIT ?;"
            params.append(limit)

        cur.execute(sql, params)
        events = []
        for r in cur.fetchall():
            ev = dict(r)
            ev["attributes"] = json.loads(ev["attributes_json"]) if ev["attributes_json"] else {}
            events.append(ev)
        return events

    def get_statistics(self) -> dict[str, Any]:
        """Return system overview statistics."""
        conn = self._get_connection()
        cur = conn.cursor()
        total_events = cur.execute("SELECT COUNT(*) FROM events;").fetchone()[0]
        total_detections = cur.execute("SELECT COUNT(*) FROM detections;").fetchone()[0]
        total_entities = cur.execute("SELECT COUNT(*) FROM entities;").fetchone()[0]
        total_suspects = cur.execute(
            "SELECT COUNT(*) FROM entities WHERE is_suspect = 1;"
        ).fetchone()[0]
        total_sightings = cur.execute("SELECT COUNT(*) FROM entity_sightings;").fetchone()[0]
        return {
            "total_events": total_events,
            "total_detections": total_detections,
            "total_entities": total_entities,
            "total_suspects": total_suspects,
            "total_sightings": total_sightings,
        }
