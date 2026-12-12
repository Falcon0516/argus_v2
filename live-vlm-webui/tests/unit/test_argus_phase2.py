"""Unit tests for ARGUS Phase 2 Surveillance Intelligence Engine."""

import numpy as np

from live_vlm_webui.argus.investigation import InvestigationEngine
from live_vlm_webui.argus.memory_manager import MemoryManager
from live_vlm_webui.argus.nlp_logger import NLPLogger
from live_vlm_webui.argus.storage.cache import CacheManager
from live_vlm_webui.argus.storage.db import SurveillanceDB
from live_vlm_webui.argus.storage.media import MediaManager
from live_vlm_webui.argus.tracker_cross_cam import CrossCameraTracker


def test_surveillance_db_operations(tmp_path):
    """Test SQLite DB insertion, FTS5 full-text queries, entities, and sightings."""
    db_file = tmp_path / "test.db"
    db = SurveillanceDB(db_file)

    # 1. Insert Event
    ev_id = db.insert_event(
        camera_id="cam-gate",
        model="realtime-weapon-detection",
        label="pistol",
        severity="critical",
        confidence=0.96,
        scene_description="Subject holding firearm",
        nlp_summary="Pistol observed at front gate checkpoint.",
        attributes={"armed": True},
    )
    assert ev_id == 1

    # 2. Insert Detection
    det_id = db.insert_detection(
        camera_id="cam-gate",
        model="realtime-weapon-detection",
        label="pistol",
        confidence=0.96,
        bbox=[100, 120, 200, 250],
        event_id=ev_id,
    )
    assert det_id == 1

    # 3. Test FTS5 Search
    hits = db.search_events("checkpoint")
    assert len(hits) == 1
    assert hits[0]["label"] == "pistol"

    # 4. Upsert Entity
    db.upsert_entity(
        entity_id="suspect-007",
        entity_type="person",
        label="Suspect John",
        camera_id="cam-gate",
        is_suspect=False,
        feature_vector=[0.1, 0.2, 0.3],
    )
    ent = db.get_entity("suspect-007")
    assert ent is not None
    assert ent["is_suspect"] == 0

    # Flag as suspect
    db.flag_suspect("suspect-007", True)
    assert db.get_entity("suspect-007")["is_suspect"] == 1

    # Insert sighting
    db.insert_sighting(
        entity_id="suspect-007",
        camera_id="cam-hall",
        confidence=0.91,
        bbox=[50, 60, 150, 220],
    )
    sightings = db.get_entity_sightings("suspect-007")
    assert len(sightings) == 1
    assert sightings[0]["camera_id"] == "cam-hall"

    # System statistics
    stats = db.get_statistics()
    assert stats["total_events"] == 1
    assert stats["total_detections"] == 1
    assert stats["total_suspects"] == 1


def test_media_crop_manager(tmp_path):
    """Test saving detection crops and resolving paths."""
    mm = MediaManager(tmp_path)
    frame = np.full((300, 400, 3), 150, dtype=np.uint8)

    uri = mm.save_crop(frame, (20, 30, 100, 150), prefix="test_crop")
    assert uri is not None
    assert uri.startswith("/api/argus/media/crops/test_crop_")

    filename = uri.split("/")[-1]
    resolved = mm.get_file_path(filename)
    assert resolved is not None
    assert resolved.exists()


def test_cache_manager():
    """Test key-value cache operations and fallbacks."""
    cache = CacheManager()
    cache.set("argus_test_k", {"status": "active"}, ttl_s=60)
    val = cache.get("argus_test_k")
    assert val == {"status": "active"}


def test_memory_manager():
    """Test dynamic VRAM / memory telemetry and safe capacity limits."""
    mm = MemoryManager(safety_margin_mb=1000)
    info = mm.get_memory_info()
    assert "total_mb" in info
    assert "free_mb" in info
    assert info["pressure"] in ("normal", "moderate", "high", "critical")

    safe_max = mm.get_safe_max_loaded(default_max=3)
    assert 1 <= safe_max <= 3


def test_fire_intensity_assessment(tmp_path):
    """Test fire severity and frame coverage calculations."""
    logger = NLPLogger(
        db=SurveillanceDB(tmp_path / "fire.db"), media_manager=MediaManager(tmp_path)
    )
    # Frame 1000x1000 = 1,000,000 pixels
    # Bbox: 200x200 = 40,000 pixels = 4% coverage -> MODERATE
    metrics = logger.assess_fire_metrics((0, 0, 200, 200), (1000, 1000, 3), "fire", 0.88)
    assert metrics["fire_intensity"] == "MODERATE"
    assert metrics["frame_coverage_pct"] == 4.0

    # Bbox: 600x600 = 36% coverage -> CRITICAL_CATASTROPHIC
    metrics_crit = logger.assess_fire_metrics((0, 0, 600, 600), (1000, 1000, 3), "fire", 0.95)
    assert metrics_crit["fire_intensity"] == "CRITICAL_CATASTROPHIC"
    logger.shutdown()


def test_cross_camera_tracker_continuity(tmp_path):
    """Test cross-camera person tracking and suspect transition detection."""
    db = SurveillanceDB(tmp_path / "cross_cam.db")
    tracker = CrossCameraTracker(db=db, media_manager=MediaManager(tmp_path))

    # Frame 1: Person on Camera 1
    f1 = np.zeros((200, 100, 3), dtype=np.uint8)
    f1[20:100, :] = [200, 80, 20]
    res1 = tracker.process_detection("Cam-A", "person", "Person", 0.92, [10, 10, 90, 190], f1)
    ent_id = res1["entity_id"]
    assert res1["is_new"] is True

    # Mark as suspect
    db.flag_suspect(ent_id, True)

    # Frame 2: Same person on Camera B
    f2 = np.clip(f1.astype(np.int32) + 2, 0, 255).astype(np.uint8)
    res2 = tracker.process_detection("Cam-B", "person", "Person", 0.90, [10, 10, 90, 190], f2)

    assert res2["is_new"] is False
    assert res2["entity_id"] == ent_id
    assert res2["is_suspect"] is True
    assert res2["suspect_alert"] is not None
    assert res2["suspect_alert"]["previous_camera"] == "Cam-A"
    assert res2["suspect_alert"]["current_camera"] == "Cam-B"


def test_investigation_engine_queries(tmp_path):
    """Test natural language query matching and visual search."""
    db = SurveillanceDB(tmp_path / "inquire.db")
    db.insert_event(
        "cam-01",
        "vehicle",
        "car",
        "info",
        0.95,
        "Red sedan at main gate",
        "A red sedan was logged at 09:15 AM",
        attributes={"color": "red", "plate": "KA01AB1234"},
        timestamp="2026-10-28T09:15:00",
    )

    engine = InvestigationEngine(db=db, media_manager=MediaManager(tmp_path))
    res = engine.query_natural_language(
        "were there any red car available in the interval of 9am to 10 am"
    )
    assert res["total_matches"] >= 1
    assert "red" in res["answer"].lower() or "brief" in res["answer"].lower()
