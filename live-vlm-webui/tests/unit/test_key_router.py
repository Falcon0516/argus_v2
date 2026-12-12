"""Unit tests for Step 1: Groq 20-key router, 2-pool split, retries, model fallback, and MOCK=1."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from live_vlm_webui.argus.demo_prompts import (
    build_candidate_confirm_prompt,
    build_police_query_prompt,
    build_stage1_router_prompt,
    get_stage2_verify_prompt,
)
from live_vlm_webui.argus.registry import ModelRegistry
from live_vlm_webui.argus.vlm.key_router import (
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_PRIMARY_MODEL,
    GroqVLMService,
    KeyRouter,
    NoHealthyKeysError,
    split_key_pools,
)


def _dummy_frame() -> np.ndarray:
    return np.zeros((240, 320, 3), dtype=np.uint8)


def test_20_key_pool_split():
    keys = [f"gsk_real_key_{i:02d}_abcdefghij" for i in range(20)]
    r_pool, v_pool = split_key_pools(keys)
    assert len(r_pool) == 8
    assert len(v_pool) == 12
    assert [idx for idx, _ in r_pool] == list(range(0, 8))
    assert [idx for idx, _ in v_pool] == list(range(8, 20))


@pytest.mark.asyncio
async def test_sticky_and_least_loaded_routing():
    now = [1000.0]
    router = KeyRouter(
        [(i, f"gsk_test_{i}") for i in range(4)],
        pool_name="router",
        clock=lambda: now[0],
    )

    # cam1 sticks to slot 0, cam2 sticks to slot 1
    k1 = await router.acquire("cam1")
    k2 = await router.acquire("cam2")
    assert k1.key_index == 0
    assert k2.key_index == 1

    # Put key 0 into 429 cooldown -> cam1 spills over to least-used healthy key (key 2 or 3 with 0 calls)
    router.report(k1, {"retry-after": "20"}, 429)
    spill = await router.acquire("cam1")
    assert spill.key_index in (2, 3)

    # Advance clock past cooldown -> cam1 regains sticky key 0
    now[0] += 21.0
    regained = await router.acquire("cam1")
    assert regained.key_index == 0


@pytest.mark.asyncio
async def test_401_dead_key_and_429_immediate_retry():
    calls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization", "")
        calls.append(auth)
        if "key_bad_401" in auth:
            return httpx.Response(401, json={"error": {"message": "invalid api key"}})
        if "key_rate_429" in auth:
            return httpx.Response(
                429,
                headers={"retry-after": "15"},
                json={"error": {"message": "rate limit"}},
            )
        return httpx.Response(
            200,
            headers={
                "x-ratelimit-remaining-requests": "1",
                "x-ratelimit-remaining-tokens": "400",
            },
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "description": "Empty street.",
                                    "people": 0,
                                    "vehicles": 0,
                                    "model_name": [],
                                    "verify": {},
                                }
                            )
                        }
                    }
                ],
                "usage": {"total_tokens": 120},
            },
        )

    transport = httpx.MockTransport(handler)
    # 6 keys -> router_pool gets 2 (key_bad_401, key_rate_429? Let's pass 8 keys so router gets 3: bad, 429, ok)
    keys = [
        "gsk_key_bad_401_0000",
        "gsk_key_rate_429_0000",
        "gsk_key_good_ok_0000",
        "gsk_v1_0000000000000",
        "gsk_v2_0000000000000",
        "gsk_v3_0000000000000",
        "gsk_v4_0000000000000",
    ]
    svc = GroqVLMService(keys=keys, mock=False, transport=transport)
    try:
        res = await svc.route_scene("cam1", _dummy_frame(), "Return JSON")
        assert res.ok, res.error
        assert res.data["description"] == "Empty street."
        assert len(calls) == 3  # 401 -> 429 -> 200 on 3rd key!

        st = svc.stats()
        r_keys = {k["key_index"]: k for k in st["router_pool"]["keys"]}
        assert r_keys[0]["dead"] is True
        assert r_keys[1]["status"] == "cooldown"
        # Key 2 had low remaining headers (1 req, 400 tok) -> preemptive short cooldown applied!
        assert r_keys[2]["status"] == "cooldown"
        assert r_keys[2]["tokens_today"] == 120
    finally:
        await svc.close()


@pytest.mark.asyncio
async def test_primary_to_fallback_model_switch():
    seen_models: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        seen_models.append(model)
        if model == DEFAULT_PRIMARY_MODEL:
            return httpx.Response(
                404,
                json={"error": {"code": "model_not_found", "message": "The model does not exist"}},
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": '{"confirmed": true, "reason": "Real flame visible"}'}}
                ],
                "usage": {"total_tokens": 64},
            },
        )

    transport = httpx.MockTransport(handler)
    keys = [f"gsk_live_test_{i:02d}_abcdefgh" for i in range(10)]
    svc = GroqVLMService(keys=keys, mock=False, transport=transport)
    try:
        res = await svc.verify_crop("cam5", _dummy_frame(), 'Is there fire? JSON {"confirmed":bool,"reason":str}')
        assert res.ok, res.error
        assert svc.fallback_active is True
        assert res.model == DEFAULT_FALLBACK_MODEL
        assert res.data["confirmed"] is True
        assert seen_models == [DEFAULT_PRIMARY_MODEL, DEFAULT_FALLBACK_MODEL]
    finally:
        await svc.close()


@pytest.mark.asyncio
async def test_mock_mode_and_prompts():
    models_yaml = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "live_vlm_webui"
        / "argus"
        / "config"
        / "models.yaml"
    )
    registry = ModelRegistry.from_yaml(models_yaml)
    p4a = build_stage1_router_prompt(registry)
    assert "realtime-weapon-detection" in p4a
    assert '"verify"' in p4a

    p4b_static = get_stage2_verify_prompt("realtime-weapon-detection")
    assert "Toys, phones and tools are NOT weapons" in p4b_static
    p4b_dyn = get_stage2_verify_prompt(
        "Crowd_Density_Estimator",
        dynamic_verify={"Crowd_Density_Estimator": "Are more than 15 people packed tightly?"},
    )
    assert "Are more than 15 people packed tightly?" in p4b_dyn

    svc = GroqVLMService(mock=True)
    try:
        st_init = svc.stats()
        assert len(st_init["keys"]) == 20
        assert st_init["router_pool"]["total_keys"] == 8
        assert st_init["verify_pool"]["total_keys"] == 12

        r1 = await svc.route_scene("cam6", _dummy_frame(), p4a, edge_people=2, edge_vehicles=0)
        assert r1.ok
        assert "realtime-weapon-detection" in r1.data["model_name"]

        q_res = await svc.parse_police_query(
            "Find a red sedan heading east", build_police_query_prompt("Find a red sedan heading east")
        )
        assert q_res.ok
        assert q_res.data["targets"][0]["kind"] == "vehicle"
        assert q_res.data["targets"][0]["color"] == "red"

        c_res = await svc.verify_crop("cam2", _dummy_frame(), build_candidate_confirm_prompt("red sedan"))
        assert c_res.ok
        assert "match" in c_res.data
    finally:
        await svc.close()
