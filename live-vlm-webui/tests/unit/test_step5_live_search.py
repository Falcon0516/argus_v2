"""Step 5 Verification Tests: Live Search, HSV + 4D VLM, Face/ReID, Fuzzy Plate, & Cross-Cam Timeline."""

from __future__ import annotations

import base64
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from live_vlm_webui.argus.api_server import ArgusRuntime, create_app
from live_vlm_webui.argus.live_search import (
    color_match_ratio,
    cosine_sim,
    extract_visual_signature_96d,
    levenshtein_distance,
)

HERE = Path(__file__).resolve()
WORKSPACE_ROOT = HERE.parents[3]
SAMPLE_PERSON_JPG = WORKSPACE_ROOT / "Argus" / "person-reid-search" / "target_person.jpg"


def test_step5_hsv_prefilter_fuzzy_plate_and_reid_primitives():
    # 1. HSV color pre-filter
    red_patch = np.full((80, 120, 3), (25, 25, 230), dtype=np.uint8)
    blue_patch = np.full((80, 120, 3), (220, 90, 25), dtype=np.uint8)

    assert color_match_ratio(red_patch, "red") > 0.85
    assert color_match_ratio(blue_patch, "red") < 0.05
    assert color_match_ratio(blue_patch, "blue") > 0.85

    # 2. Fuzzy ALPR plate distance (<= 1 char OCR error)
    assert levenshtein_distance("MH12AB1234", "MH12AB1234") == 0
    assert levenshtein_distance("MH12AB1234", "MH12AB1284") == 1
    assert levenshtein_distance("MH12AB1234", "DL09XY9999") > 3

    # 3. Real 96-d spatial HSV ReID signature on target_person.jpg
    assert SAMPLE_PERSON_JPG.is_file()
    img = cv2.imread(str(SAMPLE_PERSON_JPG))
    assert img is not None
    sig1 = extract_visual_signature_96d(img)
    sig2 = extract_visual_signature_96d(cv2.resize(img, (96, 192)))
    assert sig1 is not None and sig2 is not None
    assert sig1.shape == (96,)
    assert cosine_sim(sig1, sig2) > 0.96


def test_step5_end_to_end_red_car_and_3cam_suspect_timeline(tmp_path: Path):
    rt = ArgusRuntime(
        mock=True,
        db_path=tmp_path / "step5.db",
        evidence_dir=tmp_path / "evidence",
        auto_start_cameras=True,
    )
    app = create_app(rt)
    assert rt.search_engine is not None

    with TestClient(app) as client:
        # 1. Negative control: query a yellow truck (synthetic cams only have red cars) -> 0 matches
        neg_res = client.post("/api/investigations", json={"query_text": "yellow truck"})
        assert neg_res.status_code == 200
        neg_id = neg_res.json()["id"]
        time.sleep(0.9)
        neg_detail = client.get(f"/api/investigations/{neg_id}").json()
        assert neg_detail["match_count"] == 0
        client.post(f"/api/investigations/{neg_id}/stop")

        # 2. Vehicle query: "red sedan" -> must match on BOTH cam2 and cam4
        car_res = client.post("/api/investigations", json={"query_text": "red sedan"})
        assert car_res.status_code == 200
        car_inv_id = car_res.json()["id"]

        matched_cams: set[str] = set()
        deadline = time.time() + 4.5
        while time.time() < deadline:
            det = client.get(f"/api/investigations/{car_inv_id}").json()
            matched_cams = {m["camera_id"] for m in det["matches"]}
            if {"cam2", "cam4"}.issubset(matched_cams):
                break
            time.sleep(0.25)

        assert {"cam2", "cam4"}.issubset(matched_cams), f"Expected cam2 & cam4, got {matched_cams}"
        stop_car = client.post(f"/api/investigations/{car_inv_id}/stop")
        assert stop_car.status_code == 200
        assert stop_car.json()["status"] == "stopped"

        # 3. Suspect photo upload (`target_person.jpg` as base64 data URL) -> 3+ camera timeline (cam1 -> cam3 -> cam5)
        raw_jpg = SAMPLE_PERSON_JPG.read_bytes()
        data_url = "data:image/jpeg;base64," + base64.b64encode(raw_jpg).decode("ascii")

        susp_res = client.post(
            "/api/investigations",
            json={
                "query_text": "suspect in blue jacket near entrance",
                "images": [data_url],
            },
        )
        assert susp_res.status_code == 200
        susp_id = susp_res.json()["id"]
        assert len(susp_res.json()["reference_images"]) == 1

        timeline_cams: list[str] = []
        deadline = time.time() + 5.0
        while time.time() < deadline:
            det = client.get(f"/api/investigations/{susp_id}").json()
            identities = det.get("identities") or []
            if identities:
                timeline_cams = [s["camera_id"] for s in identities[0]["sightings"]]
                if len(set(timeline_cams)) >= 3:
                    break
            time.sleep(0.25)

        assert {"cam1", "cam3", "cam5"}.issubset(set(timeline_cams)), (
            f"Expected 3-camera chain cam1->cam3->cam5, got {timeline_cams}"
        )
        # Verify chronological ordering cam1 -> cam3 -> cam5
        assert timeline_cams[:3] == ["cam1", "cam3", "cam5"]

        client.post(f"/api/investigations/{susp_id}/stop")
