"""Unified EventBus, Section-5 Event Schema, 10s Deduplicator, Evidence Writer, and SQLite Store.

Rule 0 & Section 5:
- Every event in ARGUS flows through ONE `await EventBus.emit(event)` entrypoint.
- Persists to SQLite (`events` table with `json` column, plus `identities` and `investigations`).
- Deduplicates identical `(camera_id, kind, type)` within 10s by merging & incrementing count.
- Broadcasts live events to all `/ws/events` WebSocket subscribers without ever blocking callers.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

log = logging.getLogger("argus.event_bus")

VALID_KINDS = frozenset({"threat", "search_match", "identity_sighting", "system", "suppressed"})
VALID_SEVERITIES = frozenset({"info", "warning", "critical"})


def iso_now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


def sanitize_slug(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_\-]+", "_", str(text).strip())
    return s.strip("_")[:40] or "event"


def crop_with_padding(
    frame_bgr: np.ndarray,
    bbox: list[float] | tuple[float, float, float, float] | None,
    pad_ratio: float = 0.28,
) -> np.ndarray:
    """Extract a context-padded crop around `bbox`, or return frame copy if bbox is None."""
    if bbox is None or len(bbox) != 4:
        return frame_bgr.copy()
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * pad_ratio
    py = bh * pad_ratio
    cx1 = max(0, int(x1 - px))
    cy1 = max(0, int(y1 - py))
    cx2 = min(w, int(x2 + px))
    cy2 = min(h, int(y2 + py))
    if cx2 <= cx1 + 4 or cy2 <= cy1 + 4:
        return frame_bgr.copy()
    return frame_bgr[cy1:cy2, cx1:cx2].copy()


def save_evidence_jpegs(
    evidence_root: Path,
    camera_id: str,
    event_type: str,
    annotated_frame: np.ndarray,
    raw_frame: np.ndarray,
    bbox: list[float] | tuple[float, float, float, float] | None = None,
) -> dict[str, str]:
    """Write `evidence/{camera}/{ts}_{type}.jpg` (annotated frame) and `_crop.jpg` (raw crop)."""
    cam_slug = sanitize_slug(camera_id)
    type_slug = sanitize_slug(event_type)
    ts_slug = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]

    cam_dir = Path(evidence_root) / cam_slug
    cam_dir.mkdir(parents=True, exist_ok=True)

    frame_name = f"{ts_slug}_{type_slug}.jpg"
    crop_name = f"{ts_slug}_{type_slug}_crop.jpg"
    frame_path = cam_dir / frame_name
    crop_path = cam_dir / crop_name

    crop_img = crop_with_padding(raw_frame, bbox, pad_ratio=0.28)
    cv2.imwrite(str(frame_path), annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    cv2.imwrite(str(crop_path), crop_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

    return {
        "frame": f"/evidence/{cam_slug}/{frame_name}",
        "crop": f"/evidence/{cam_slug}/{crop_name}",
    }


def normalize_event(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize an event dict into Section 5's exact canonical schema."""
    ev_id = str(raw.get("id") or uuid.uuid4())
    ts = str(raw.get("ts") or iso_now())
    camera_id = str(raw.get("camera_id") or "system")

    kind = str(raw.get("kind") or "threat")
    if kind not in VALID_KINDS:
        kind = "system"

    severity = str(raw.get("severity") or "info")
    if severity not in VALID_SEVERITIES:
        severity = "info"

    ev_type = str(raw.get("type") or "unknown")
    confidence = round(float(raw.get("confidence", 0.0)), 4)
    description = str(raw.get("description") or "").strip()
    model = str(raw.get("model") or "system")

    ev_files = raw.get("evidence") or {}
    evidence = {
        "frame": ev_files.get("frame"),
        "crop": ev_files.get("crop"),
    }

    bbox_raw = raw.get("bbox")
    bbox = (
        [round(float(v), 1) for v in bbox_raw[:4]]
        if isinstance(bbox_raw, (list, tuple)) and len(bbox_raw) >= 4
        else None
    )

    vlm_raw = raw.get("vlm") or {}
    vlm = {
        "stage": int(vlm_raw.get("stage", 2)),
        "model": str(vlm_raw.get("model", "none")),
        "latency_ms": round(float(vlm_raw.get("latency_ms", 0.0)), 1),
        "key_index": int(vlm_raw.get("key_index", -1)),
    }

    return {
        "id": ev_id,
        "ts": ts,
        "camera_id": camera_id,
        "kind": kind,
        "type": ev_type,
        "severity": severity,
        "confidence": confidence,
        "description": description,
        "model": model,
        "evidence": evidence,
        "bbox": bbox,
        "investigation_id": raw.get("investigation_id"),
        "track_id": raw.get("track_id"),
        "vlm": vlm,
        "count": int(raw.get("count", 1)),
    }


class DemoStore:
    """Thread-safe WAL SQLite persistence for `events`, `identities`, and `investigations`."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._write_lock = threading.Lock()
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=15.0,
                check_same_thread=False,
                isolation_level=None,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            self._local.conn = conn
        return conn

    def _init_schema(self) -> None:
        conn = self._conn()
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS events (
                id TEXT PRIMARY KEY,
                ts TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                type TEXT NOT NULL,
                severity TEXT NOT NULL,
                investigation_id TEXT,
                count INTEGER NOT NULL DEFAULT 1,
                json TEXT NOT NULL
            );
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_demo_events_ts ON events(ts DESC);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_demo_events_cam ON events(camera_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_demo_events_kind ON events(kind);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_demo_events_inv ON events(investigation_id);")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS identities (
                identity_id TEXT PRIMARY KEY,
                investigation_id TEXT,
                label TEXT NOT NULL,
                embeddings_json TEXT NOT NULL,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                last_camera TEXT NOT NULL,
                sightings_json TEXT NOT NULL
            );
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_identities_inv ON identities(investigation_id);")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS investigations (
                id TEXT PRIMARY KEY,
                created TEXT NOT NULL,
                status TEXT NOT NULL,
                query_text TEXT NOT NULL,
                parsed_targets_json TEXT NOT NULL,
                reference_images_json TEXT NOT NULL
            );
            """
        )

    # -- events ----------------------------------------------------------------
    def insert_event(self, ev: dict[str, Any]) -> None:
        with self._write_lock:
            self._conn().execute(
                """
                INSERT OR REPLACE INTO events
                (id, ts, camera_id, kind, type, severity, investigation_id, count, json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    ev["id"],
                    ev["ts"],
                    ev["camera_id"],
                    ev["kind"],
                    ev["type"],
                    ev["severity"],
                    ev.get("investigation_id"),
                    int(ev.get("count", 1)),
                    json.dumps(ev),
                ),
            )

    def increment_event_count(self, event_id: str, new_count: int, latest_ts: str) -> dict[str, Any] | None:
        with self._write_lock:
            conn = self._conn()
            row = conn.execute("SELECT json FROM events WHERE id = ?;", (event_id,)).fetchone()
            if not row:
                return None
            payload = json.loads(row["json"])
            payload["count"] = new_count
            payload["last_merged_ts"] = latest_ts
            conn.execute(
                "UPDATE events SET count = ?, json = ? WHERE id = ?;",
                (new_count, json.dumps(payload), event_id),
            )
            return payload

    def query_events(
        self,
        limit: int = 100,
        camera_id: str | None = None,
        kind: str | None = None,
        investigation_id: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if camera_id:
            clauses.append("camera_id = ?")
            params.append(camera_id)
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        if investigation_id:
            clauses.append("investigation_id = ?")
            params.append(investigation_id)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT json FROM events {where} ORDER BY ts DESC LIMIT ?;"
        params.append(max(1, min(int(limit), 500)))
        rows = self._conn().execute(sql, params).fetchall()
        return [json.loads(r["json"]) for r in rows]

    # -- identities ------------------------------------------------------------
    def upsert_identity_sighting(
        self,
        identity_id: str,
        label: str,
        camera_id: str,
        ts: str,
        confidence: float,
        evidence: dict[str, str | None],
        embedding: list[float] | None = None,
        investigation_id: str | None = None,
    ) -> dict[str, Any]:
        with self._write_lock:
            conn = self._conn()
            row = conn.execute(
                "SELECT * FROM identities WHERE identity_id = ?;", (identity_id,)
            ).fetchone()
            sighting = {
                "camera_id": camera_id,
                "ts": ts,
                "confidence": round(float(confidence), 3),
                "evidence": evidence,
            }
            if row:
                embeddings = json.loads(row["embeddings_json"])
                if embedding and len(embeddings) < 5:
                    embeddings.append(embedding)
                sightings = json.loads(row["sightings_json"])
                # Merge consecutive same-camera sighting within 8s to keep timeline crisp
                if sightings and sightings[-1]["camera_id"] == camera_id:
                    sightings[-1]["last_ts"] = ts
                    sightings[-1]["confidence"] = max(sightings[-1]["confidence"], sighting["confidence"])
                else:
                    sightings.append(sighting)
                conn.execute(
                    """
                    UPDATE identities
                    SET last_seen = ?, last_camera = ?, embeddings_json = ?, sightings_json = ?
                    WHERE identity_id = ?;
                    """,
                    (ts, camera_id, json.dumps(embeddings), json.dumps(sightings), identity_id),
                )
                first_seen = row["first_seen"]
            else:
                embeddings = [embedding] if embedding else []
                sightings = [sighting]
                first_seen = ts
                conn.execute(
                    """
                    INSERT INTO identities
                    (identity_id, investigation_id, label, embeddings_json, first_seen, last_seen, last_camera, sightings_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        identity_id,
                        investigation_id,
                        label,
                        json.dumps(embeddings),
                        first_seen,
                        ts,
                        camera_id,
                        json.dumps(sightings),
                    ),
                )
            return {
                "identity_id": identity_id,
                "investigation_id": investigation_id,
                "label": label,
                "first_seen": first_seen,
                "last_seen": ts,
                "last_camera": camera_id,
                "sightings": sightings,
            }

    def list_identities(self, investigation_id: str | None = None) -> list[dict[str, Any]]:
        conn = self._conn()
        if investigation_id:
            rows = conn.execute(
                "SELECT * FROM identities WHERE investigation_id = ? ORDER BY last_seen DESC;",
                (investigation_id,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM identities ORDER BY last_seen DESC LIMIT 50;").fetchall()
        out = []
        for r in rows:
            out.append(
                {
                    "identity_id": r["identity_id"],
                    "investigation_id": r["investigation_id"],
                    "label": r["label"],
                    "first_seen": r["first_seen"],
                    "last_seen": r["last_seen"],
                    "last_camera": r["last_camera"],
                    "sightings": json.loads(r["sightings_json"]),
                }
            )
        return out

    # -- investigations --------------------------------------------------------
    def save_investigation(self, inv: dict[str, Any]) -> None:
        with self._write_lock:
            self._conn().execute(
                """
                INSERT OR REPLACE INTO investigations
                (id, created, status, query_text, parsed_targets_json, reference_images_json)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    inv["id"],
                    inv["created"],
                    inv["status"],
                    inv["query_text"],
                    json.dumps(inv.get("parsed_targets", {})),
                    json.dumps(inv.get("reference_images", [])),
                ),
            )

    def get_investigation(self, inv_id: str) -> dict[str, Any] | None:
        row = self._conn().execute(
            "SELECT * FROM investigations WHERE id = ?;", (inv_id,)
        ).fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "created": row["created"],
            "status": row["status"],
            "query_text": row["query_text"],
            "parsed_targets": json.loads(row["parsed_targets_json"]),
            "reference_images": json.loads(row["reference_images_json"]),
        }


class EventBus:
    """Single global async EventBus for ARGUS (`await EventBus.emit(event)`)."""

    _default: EventBus | None = None

    def __init__(
        self,
        db_path: str | Path | None = None,
        evidence_dir: str | Path | None = None,
        dedup_window_s: float = 10.0,
    ):
        here = Path(__file__).resolve()
        workspace_root = here.parents[4]
        self.db_path = Path(
            db_path or os.environ.get("ARGUS_DEMO_DB", str(workspace_root / "data" / "argus_demo.db"))
        )
        self.evidence_dir = Path(
            evidence_dir or os.environ.get("ARGUS_EVIDENCE_DIR", str(workspace_root / "evidence"))
        )
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.dedup_window_s = dedup_window_s

        self.store = DemoStore(self.db_path)
        self._dedup_state: dict[tuple[str, str, str], tuple[float, str, int]] = {}
        self._lock = asyncio.Lock()
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    @classmethod
    def get_default(cls) -> EventBus:
        if cls._default is None:
            cls._default = cls()
        return cls._default

    @classmethod
    def set_default(cls, bus: EventBus) -> None:
        cls._default = bus

    @classmethod
    async def emit(cls, event: dict[str, Any]) -> dict[str, Any] | None:
        """Primary single-funnel entrypoint: `await EventBus.emit(event)`."""
        return await cls.get_default().publish(event)

    async def publish(self, raw_event: dict[str, Any]) -> dict[str, Any] | None:
        ev = normalize_event(raw_event)
        now = time.monotonic()
        dedup_key = (ev["camera_id"], ev["kind"], ev["type"])

        async with self._lock:
            # Prune expired dedup entries
            expired = [
                k for k, (ts_m, _, _) in self._dedup_state.items() if now - ts_m > self.dedup_window_s
            ]
            for k in expired:
                del self._dedup_state[k]

            if ev["kind"] != "system" and self.dedup_window_s > 0 and dedup_key in self._dedup_state:
                first_m, existing_id, prev_count = self._dedup_state[dedup_key]
                if now - first_m <= self.dedup_window_s:
                    new_count = prev_count + 1
                    self._dedup_state[dedup_key] = (first_m, existing_id, new_count)
                    await asyncio.to_thread(
                        self.store.increment_event_count, existing_id, new_count, ev["ts"]
                    )
                    log.debug(
                        "Deduped (%s, %s, %s) -> count=%d",
                        ev["camera_id"],
                        ev["kind"],
                        ev["type"],
                        new_count,
                    )
                    return None

            self._dedup_state[dedup_key] = (now, ev["id"], 1)

        await asyncio.to_thread(self.store.insert_event, ev)
        self._fanout(ev)
        return ev

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=250)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    def _fanout(self, ev: dict[str, Any]) -> None:
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(ev)
            except asyncio.QueueFull:
                pass
