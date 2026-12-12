"""Groq 20-key sticky/least-loaded router with 2-pool split, auto-retry, and model fallback.

Implements Section 1:
- Loads keys from `GROQ_KEYS` (comma-separated) or `keys.json` (plus `.env` fallback).
- Two pools using the same `KeyRouter` class: `router_pool` (Stage 1, e.g. 8 keys) and
  `verify_pool` (Stage 2 + Live Search, e.g. 12 keys) so verification never starves routing.
- Sticky `acquire(camera_id)` with least-calls-in-60s spillover and <=3s async cooldown wait.
- `report(key, resp_headers, status)` handling 429 Retry-After, 401/403 dead-key quarantine,
  and preemptive short cooldowns on low `x-ratelimit-remaining-requests` / `-tokens`.
- Primary model (`qwen/qwen3.8-27b`) -> automatic fallback (`meta-llama/llama-4-scout-17b-16e-instruct`)
  on model not found, decommissioned, or 3x 5xx errors.
- Full `MOCK=1` deterministic simulation mode with realistic per-key telemetry.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import random
import re
import time
import zlib
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

from ..router import _extract_json_object

log = logging.getLogger("argus.vlm.key_router")

DEFAULT_PRIMARY_MODEL = "qwen/qwen3.8-27b"
DEFAULT_FALLBACK_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
DEFAULT_PARSER_MODEL = "llama-3.3-70b-versatile"
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"

_PLACEHOLDER_PATTERNS = ("REPLACE_ME", "PLACEHOLDER", "YOUR_KEY", "XXXX", "TODO")


class NoHealthyKeysError(RuntimeError):
    """Raised when every key in a pool is marked dead (401/403) or no keys are configured."""


def _is_placeholder(k: str) -> bool:
    up = k.strip().upper()
    if not up:
        return True
    return any(pat in up for pat in _PLACEHOLDER_PATTERNS)


def _mask_key(k: str) -> str:
    k = k.strip()
    if len(k) <= 10:
        return "***"
    return f"{k[:6]}...{k[-4:]}"


def _parse_duration_header(val: str | None, default: float) -> float:
    """Parse Retry-After or Groq reset duration strings like '20', '2.5s', '1m3.2s', '450ms'."""
    if not val:
        return default
    s = str(val).strip().lower()
    try:
        return max(0.2, float(s))
    except ValueError:
        pass
    total = 0.0
    matched = False
    for num, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)", s):
        matched = True
        v = float(num)
        if unit == "ms":
            total += v / 1000.0
        elif unit == "s":
            total += v
        elif unit == "m":
            total += v * 60.0
        elif unit == "h":
            total += v * 3600.0
    return max(0.2, total) if matched else default


def load_groq_keys(
    keys_env: str | None = None,
    keys_file: str | Path | None = None,
    mock: bool | None = None,
) -> tuple[list[str], int]:
    """Load Groq keys from GROQ_KEYS, keys.json, or fallback .env vars.

    Returns `(usable_keys, placeholder_count)`. In MOCK=1 mode with no real keys,
    synthesizes 20 mock keys so the 20-square key health grid works identically.
    """
    is_mock = (
        mock if mock is not None else os.environ.get("MOCK", "0").strip().lower() in ("1", "true")
    )
    raw_keys: list[str] = []

    env_val = keys_env if keys_env is not None else os.environ.get("GROQ_KEYS", "")
    if env_val.strip():
        raw_keys.extend(k.strip() for k in env_val.split(",") if k.strip())

    if not raw_keys:
        candidates: list[Path] = []
        if keys_file:
            candidates.append(Path(keys_file))
        elif os.environ.get("GROQ_KEYS_FILE"):
            candidates.append(Path(os.environ["GROQ_KEYS_FILE"]))
        else:
            cwd = Path.cwd()
            here = Path(__file__).resolve()
            candidates.extend(
                [
                    cwd / "keys.json",
                    cwd.parent / "keys.json",
                    # Workspace root relative to live-vlm-webui/src/live_vlm_webui/argus/vlm/key_router.py
                    here.parents[5] / "keys.json",
                    here.parents[4] / "keys.json",
                ]
            )
        for p in candidates:
            if p.is_file():
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(data, list):
                        raw_keys.extend(str(x).strip() for x in data if str(x).strip())
                    elif isinstance(data, dict):
                        if "router_keys" in data or "verify_keys" in data:
                            raw_keys.extend(
                                str(x).strip() for x in data.get("router_keys", []) if str(x).strip()
                            )
                            raw_keys.extend(
                                str(x).strip() for x in data.get("verify_keys", []) if str(x).strip()
                            )
                        elif "keys" in data and isinstance(data["keys"], list):
                            raw_keys.extend(str(x).strip() for x in data["keys"] if str(x).strip())
                    break
                except Exception as e:
                    log.warning("Failed reading keys file %s: %s", p, e)

    placeholders = sum(1 for k in raw_keys if _is_placeholder(k))
    usable = [k for k in raw_keys if not _is_placeholder(k)]

    # Deduplicate while preserving order
    deduped: list[str] = []
    seen: set[str] = set()
    for k in usable:
        if k not in seen:
            seen.add(k)
            deduped.append(k)

    # Fallback to single keys from .env if keys.json still has only placeholders
    if not deduped:
        for env_name in (
            "GROQ_API_KEY_ROUTER",
            "GROQ_API_KEY_INVESTIGATOR",
            "GROQ_API_KEY",
            "VLM_API_KEY",
            "CAM01_GROQ_KEY",
            "CAM02_GROQ_KEY",
        ):
            val = os.environ.get(env_name, "").strip()
            if val and not _is_placeholder(val) and val not in seen:
                seen.add(val)
                deduped.append(val)

    if is_mock and len(deduped) < 20:
        # Pad up to 20 synthetic keys in MOCK mode so the 20-key dashboard grid exercises all slots
        for i in range(len(deduped), 20):
            deduped.append(f"gsk_mock_demo_key_{i:02d}_0000000000")

    return deduped, placeholders


def split_key_pools(
    keys: list[str], router_ratio: float = 0.4
) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """Split keys into (router_pool_entries, verify_pool_entries) preserving global key_index.

    For 20 keys with ratio 0.4 -> indices 0..7 (8 keys) for Stage 1, 8..19 (12 keys) for Stage 2.
    For 1 key -> shared across both pools at index 0 so single-key dev setups never starve.
    """
    if not keys:
        return [], []
    if len(keys) == 1:
        return [(0, keys[0])], [(0, keys[0])]
    n_router = max(1, min(len(keys) - 1, round(len(keys) * router_ratio)))
    indexed = list(enumerate(keys))
    return indexed[:n_router], indexed[n_router:]


@dataclass
class KeyState:
    key: str
    key_index: int
    pool_name: str = "default"
    cooldown_until: float = 0.0
    calls_1m: deque[float] = field(default_factory=deque)
    tokens_today: int = 0
    fails: int = 0
    last_ok: float | None = None
    dead: bool = False
    dead_reason: str | None = None
    remaining_requests: int | None = None
    remaining_tokens: int | None = None

    def prune(self, now: float) -> None:
        cutoff = now - 60.0
        while self.calls_1m and self.calls_1m[0] < cutoff:
            self.calls_1m.popleft()

    def is_healthy(self, now: float) -> bool:
        return (not self.dead) and (now >= self.cooldown_until)

    def status_label(self, now: float) -> str:
        if self.dead:
            return "dead"
        if now < self.cooldown_until:
            return "cooldown"
        return "healthy"


@dataclass
class VLMCallResult:
    data: dict[str, Any]
    raw_text: str
    model: str
    stage: int
    key_index: int
    latency_ms: float
    tokens_used: int = 0
    fallback_used: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class KeyRouter:
    """Sticky + least-loaded async key router for a single stage pool."""

    def __init__(
        self,
        keys: list[str] | list[tuple[int, str]],
        pool_name: str = "router",
        max_wait_s: float = 3.0,
        low_req_threshold: int = 1,
        low_tok_threshold: int = 600,
        clock=time.monotonic,
    ):
        self.pool_name = pool_name
        self.max_wait_s = max_wait_s
        self.low_req_threshold = low_req_threshold
        self.low_tok_threshold = low_tok_threshold
        self._clock = clock
        self._states: list[KeyState] = []
        self._by_key: dict[str, KeyState] = {}

        for idx, item in enumerate(keys):
            if isinstance(item, tuple):
                g_idx, raw_k = item
            else:
                g_idx, raw_k = idx, item
            st = KeyState(key=raw_k, key_index=g_idx, pool_name=pool_name)
            self._states.append(st)
            self._by_key[raw_k] = st

        self._lock = asyncio.Lock()
        self.total_calls: int = 0
        self.latencies_ms: deque[float] = deque(maxlen=300)

    @property
    def size(self) -> int:
        return len(self._states)

    def _sticky_slot(self, camera_id: str) -> int:
        if not camera_id:
            return 0
        # If camera_id ends with digits (e.g. cam1..cam6), map directly for predictable spread
        m = re.search(r"(\d+)$", camera_id)
        if m:
            return (max(1, int(m.group(1))) - 1) % len(self._states)
        return zlib.crc32(camera_id.encode("utf-8")) % len(self._states)

    async def acquire(self, camera_id: str = "default") -> KeyState:
        """Select sticky key if healthy, else least-used healthy key in 60s, else wait <= 3s."""
        if not self._states:
            raise NoHealthyKeysError(
                f"[{self.pool_name}] No Groq API keys configured. Populate keys.json or GROQ_KEYS, or run with MOCK=1."
            )

        for attempt in range(2):
            wait_s = 0.0
            async with self._lock:
                now = self._clock()
                alive = [s for s in self._states if not s.dead]
                if not alive:
                    raise NoHealthyKeysError(
                        f"[{self.pool_name}] All {len(self._states)} keys are marked dead (401/403)."
                    )
                for s in alive:
                    s.prune(now)

                # 1. Sticky key preference
                sticky = self._states[self._sticky_slot(camera_id)]
                if sticky.is_healthy(now):
                    sticky.calls_1m.append(now)
                    self.total_calls += 1
                    return sticky

                # 2. Healthy key with fewest calls in last 60s (tie-break: oldest last_ok)
                healthy = [s for s in alive if s.is_healthy(now)]
                if healthy:
                    chosen = min(
                        healthy,
                        key=lambda s: (len(s.calls_1m), s.last_ok or 0.0, s.key_index),
                    )
                    chosen.calls_1m.append(now)
                    self.total_calls += 1
                    return chosen

                # 3. None healthy -> wait for earliest cooldown_until (capped at max_wait_s = 3.0s)
                earliest = min(alive, key=lambda s: s.cooldown_until)
                if attempt == 1:
                    # Already waited up to max_wait_s; hand back earliest-recovering alive key
                    earliest.calls_1m.append(now)
                    self.total_calls += 1
                    return earliest
                wait_s = min(max(0.01, earliest.cooldown_until - now), self.max_wait_s)

            if wait_s > 0:
                await asyncio.sleep(wait_s)

        raise NoHealthyKeysError(f"[{self.pool_name}] Unable to acquire key")

    def report(
        self,
        key: KeyState | str,
        resp_headers: Mapping[str, str] | None,
        status: int,
        tokens_used: int = 0,
        latency_ms: float | None = None,
    ) -> None:
        """Update key health, rate-limit state, cooldowns, and dead flags after an HTTP response."""
        st = key if isinstance(key, KeyState) else self._by_key.get(key)
        if st is None:
            return

        now = self._clock()
        headers = {k.lower(): v for k, v in (resp_headers or {}).items()}

        if latency_ms is not None and latency_ms >= 0:
            self.latencies_ms.append(float(latency_ms))

        # Parse rate-limit headers whenever present
        rem_req_raw = headers.get("x-ratelimit-remaining-requests")
        rem_tok_raw = headers.get("x-ratelimit-remaining-tokens")
        if rem_req_raw is not None:
            try:
                st.remaining_requests = int(float(rem_req_raw))
            except ValueError:
                pass
        if rem_tok_raw is not None:
            try:
                st.remaining_tokens = int(float(rem_tok_raw))
            except ValueError:
                pass

        if status == 429:
            retry_after = _parse_duration_header(headers.get("retry-after"), default=20.0)
            st.cooldown_until = max(st.cooldown_until, now + retry_after)
            st.fails += 1
            log.warning(
                "[%s] Key #%d (%s) hit 429; cooling down %.1fs",
                self.pool_name,
                st.key_index,
                _mask_key(st.key),
                retry_after,
            )
            return

        if status in (401, 403):
            st.dead = True
            st.dead_reason = f"HTTP {status}"
            st.fails += 1
            log.error(
                "[%s] Key #%d (%s) returned %d -> marked DEAD for session",
                self.pool_name,
                st.key_index,
                _mask_key(st.key),
                status,
            )
            return

        if 200 <= status < 300:
            st.last_ok = now
            st.tokens_today += max(0, int(tokens_used))

            # Preemptive short cooldown when remaining requests or tokens are nearly exhausted
            if st.remaining_requests is not None and st.remaining_requests <= self.low_req_threshold:
                short_cd = min(
                    _parse_duration_header(headers.get("x-ratelimit-reset-requests"), 4.0),
                    10.0,
                )
                st.cooldown_until = max(st.cooldown_until, now + short_cd)
            if st.remaining_tokens is not None and st.remaining_tokens < self.low_tok_threshold:
                short_cd = min(
                    _parse_duration_header(headers.get("x-ratelimit-reset-tokens"), 4.0),
                    10.0,
                )
                st.cooldown_until = max(st.cooldown_until, now + short_cd)
            return

        if status >= 500:
            st.fails += 1

    def stats(self) -> dict[str, Any]:
        """Expose telemetry snapshot for /api/system and /ws/system."""
        now = self._clock()
        per_key: list[dict[str, Any]] = []
        calls_1m_total = 0
        cooldown_count = 0
        dead_count = 0

        for st in self._states:
            st.prune(now)
            c1m = len(st.calls_1m)
            calls_1m_total += c1m
            label = st.status_label(now)
            if label == "cooldown":
                cooldown_count += 1
            elif label == "dead":
                dead_count += 1
            per_key.append(
                {
                    "key_index": st.key_index,
                    "masked_key": _mask_key(st.key),
                    "pool": self.pool_name,
                    "status": label,
                    "calls_1m": c1m,
                    "cooldown_remaining_s": round(max(0.0, st.cooldown_until - now), 1),
                    "tokens_today": st.tokens_today,
                    "fails": st.fails,
                    "dead": st.dead,
                    "dead_reason": st.dead_reason,
                    "remaining_requests": st.remaining_requests,
                    "remaining_tokens": st.remaining_tokens,
                }
            )

        lats = sorted(self.latencies_ms)
        p50 = round(lats[int(len(lats) * 0.50)], 1) if lats else 0.0
        p95 = round(lats[min(len(lats) - 1, int(len(lats) * 0.95))], 1) if lats else 0.0

        healthy_n = len(self._states) - cooldown_count - dead_count
        return {
            "pool": self.pool_name,
            "size": len(self._states),
            "total_keys": len(self._states),
            "healthy": healthy_n,
            "healthy_keys": healthy_n,
            "cooldown": cooldown_count,
            "cooldown_keys": cooldown_count,
            "dead": dead_count,
            "dead_keys": dead_count,
            "calls_1m": calls_1m_total,
            "total_calls": self.total_calls,
            "p50_latency_ms": p50,
            "p95_latency_ms": p95,
            "keys": per_key,
        }


def encode_jpeg_b64(frame_bgr: np.ndarray, max_side: int = 768, quality: int = 78) -> str:
    """Resize BGR ndarray to `max_side` preserving aspect ratio and encode to base64 JPEG."""
    h, w = frame_bgr.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        frame_bgr = cv2.resize(
            frame_bgr,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("Failed encoding frame to JPEG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _is_model_level_error(status: int, body_text: str) -> bool:
    """Detect Groq model-not-found / decommissioned / unsupported vision model errors."""
    if status == 404:
        return True
    if status == 400:
        low = body_text.lower()
        triggers = (
            "model_not_found",
            "model_decommissioned",
            "decommissioned",
            "does not exist",
            "not found",
            "unknown model",
            "invalid model",
        )
        return any(t in low for t in triggers)
    return False


class GroqVLMService:
    """Two-pool async VLM & LLM client (`router_pool` + `verify_pool`) with automatic model fallback."""

    def __init__(
        self,
        keys: list[str] | None = None,
        primary_model: str | None = None,
        fallback_model: str | None = None,
        parser_model: str | None = None,
        base_url: str | None = None,
        mock: bool | None = None,
        timeout_s: float = 18.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.mock = (
            mock
            if mock is not None
            else os.environ.get("MOCK", "0").strip().lower() in ("1", "true")
        )
        if keys is None:
            loaded_keys, self.placeholder_count = load_groq_keys(mock=self.mock)
        else:
            loaded_keys, self.placeholder_count = list(keys), 0

        router_entries, verify_entries = split_key_pools(loaded_keys, router_ratio=0.4)
        self.router_pool = KeyRouter(router_entries, pool_name="router")
        self.verify_pool = KeyRouter(verify_entries, pool_name="verify")

        self.primary_model = primary_model or os.environ.get(
            "GROQ_PRIMARY_MODEL", DEFAULT_PRIMARY_MODEL
        )
        self.fallback_model = fallback_model or os.environ.get(
            "GROQ_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL
        )
        self.parser_model = parser_model or os.environ.get(
            "GROQ_PARSER_MODEL", DEFAULT_PARSER_MODEL
        )
        self.base_url = (
            base_url or os.environ.get("GROQ_API_BASE", DEFAULT_GROQ_BASE_URL)
        ).rstrip("/")

        self.fallback_active: bool = False
        self.fallback_reason: str | None = None
        self._consecutive_5xx: int = 0
        self._rejects_reasoning_effort: set[str] = set()
        self._rejects_json_mode: set[str] = set()
        self._mock_counter: int = 0

        self._client = httpx.AsyncClient(timeout=timeout_s, transport=transport)

    @property
    def active_vision_model(self) -> str:
        return self.fallback_model if self.fallback_active else self.primary_model

    async def close(self) -> None:
        await self._client.aclose()

    def _activate_fallback(self, reason: str) -> None:
        if not self.fallback_active:
            self.fallback_active = True
            self.fallback_reason = reason
            log.warning(
                "Switching VLM from primary '%s' to fallback '%s' (%s)",
                self.primary_model,
                self.fallback_model,
                reason,
            )

    # ------------------------------------------------------------------ public stage methods
    async def route_scene(
        self,
        camera_id: str,
        frame_bgr: np.ndarray,
        prompt: str,
        edge_people: int = 0,
        edge_vehicles: int = 0,
    ) -> VLMCallResult:
        """Stage 1 (router_pool): 768px JPEG + router prompt -> max_tokens=300, JSON out."""
        if self.mock:
            return await self._mock_stage1(camera_id, edge_people, edge_vehicles)
        b64 = await asyncio.to_thread(encode_jpeg_b64, frame_bgr, 768, 78)
        return await self._call_groq(
            pool=self.router_pool,
            stage=1,
            camera_id=camera_id,
            prompt=prompt,
            image_b64=b64,
            max_tokens=300,
            use_vision_model=True,
        )

    async def verify_crop(
        self,
        camera_id: str,
        crop_bgr: np.ndarray,
        prompt: str,
    ) -> VLMCallResult:
        """Stage 2 / 4D (verify_pool): crop JPEG + verify/confirm prompt -> max_tokens=150, JSON out."""
        if self.mock:
            return await self._mock_stage2(camera_id, prompt)
        b64 = await asyncio.to_thread(encode_jpeg_b64, crop_bgr, 512, 82)
        return await self._call_groq(
            pool=self.verify_pool,
            stage=2,
            camera_id=camera_id,
            prompt=prompt,
            image_b64=b64,
            max_tokens=150,
            use_vision_model=True,
        )

    async def parse_police_query(
        self, query_text: str, prompt: str | None = None
    ) -> VLMCallResult:
        """Section 4C (verify_pool): text-only LLM call using llama-3.3-70b-versatile -> JSON out."""
        if self.mock:
            return await self._mock_parse_query(query_text)
        if prompt is None:
            from ..demo_prompts import build_police_query_prompt

            prompt = build_police_query_prompt(query_text)
        return await self._call_groq(
            pool=self.verify_pool,
            stage=2,
            camera_id="investigator",
            prompt=prompt,
            image_b64=None,
            max_tokens=220,
            use_vision_model=False,
        )

    # ------------------------------------------------------------------ core HTTP execution
    async def _call_groq(
        self,
        pool: KeyRouter,
        stage: int,
        camera_id: str,
        prompt: str,
        image_b64: str | None,
        max_tokens: int,
        use_vision_model: bool,
    ) -> VLMCallResult:
        url = f"{self.base_url}/chat/completions"
        last_err = "unknown error"
        last_key_idx = -1

        # Up to 3 key attempts (+1 automatic retry if primary flips to fallback model mid-call)
        attempt = 0
        max_attempts = 3
        flipped_during_call = False

        while attempt < max_attempts:
            attempt += 1
            try:
                key_state = await pool.acquire(camera_id)
            except NoHealthyKeysError as e:
                return VLMCallResult(
                    data={},
                    raw_text="",
                    model=self.active_vision_model if use_vision_model else self.parser_model,
                    stage=stage,
                    key_index=-1,
                    latency_ms=0.0,
                    fallback_used=self.fallback_active,
                    error=str(e),
                )

            last_key_idx = key_state.key_index
            model = self.active_vision_model if use_vision_model else self.parser_model

            if image_b64 is not None:
                user_content: Any = [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                    },
                ]
            else:
                user_content = prompt

            payload: dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": user_content}],
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }
            if model not in self._rejects_json_mode:
                payload["response_format"] = {"type": "json_object"}
            if "qwen" in model.lower() and model not in self._rejects_reasoning_effort:
                payload["reasoning_effort"] = "none"

            headers = {
                "Authorization": f"Bearer {key_state.key}",
                "Content-Type": "application/json",
            }

            t0 = time.perf_counter()
            try:
                resp = await self._client.post(url, json=payload, headers=headers)
            except httpx.HTTPError as e:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                last_err = f"network error: {e}"
                pool.report(key_state, None, 599, latency_ms=latency_ms)
                continue

            latency_ms = (time.perf_counter() - t0) * 1000.0
            status = resp.status_code
            body_text = resp.text

            # Handle unsupported optional parameter (e.g. reasoning_effort or response_format) cleanly
            if status == 400 and not _is_model_level_error(status, body_text):
                low = body_text.lower()
                if "reasoning_effort" in low and model not in self._rejects_reasoning_effort:
                    self._rejects_reasoning_effort.add(model)
                    attempt -= 1  # free retry without penalizing key
                    continue
                if "response_format" in low and model not in self._rejects_json_mode:
                    self._rejects_json_mode.add(model)
                    attempt -= 1
                    continue

            # Check model-level failure (404 / decommissioned / 3x 5xx) -> switch to fallback
            if use_vision_model and not self.fallback_active:
                if _is_model_level_error(status, body_text):
                    self._activate_fallback(f"HTTP {status} on {model}")
                    if not flipped_during_call:
                        flipped_during_call = True
                        attempt -= 1
                    continue
                if status >= 500:
                    self._consecutive_5xx += 1
                    pool.report(key_state, resp.headers, status, latency_ms=latency_ms)
                    if self._consecutive_5xx >= 3:
                        self._activate_fallback(f"3x 5xx on {model}")
                        if not flipped_during_call:
                            flipped_during_call = True
                            attempt -= 1
                    last_err = f"HTTP {status}"
                    continue

            if not use_vision_model and _is_model_level_error(status, body_text):
                if self.parser_model != self.active_vision_model:
                    log.warning(
                        "Parser model '%s' unavailable (HTTP %d); switching 4C parser to '%s'",
                        self.parser_model,
                        status,
                        self.active_vision_model,
                    )
                    self.parser_model = self.active_vision_model
                    if not flipped_during_call:
                        flipped_during_call = True
                        attempt -= 1
                        continue

            if status == 429 or status in (401, 403) or status >= 500:
                pool.report(key_state, resp.headers, status, latency_ms=latency_ms)
                last_err = f"HTTP {status}: {body_text[:160]}"
                continue

            if status >= 400:
                pool.report(key_state, resp.headers, status, latency_ms=latency_ms)
                last_err = f"HTTP {status}: {body_text[:200]}"
                break

            # 2xx success
            self._consecutive_5xx = 0
            try:
                body = resp.json()
                raw_content = body["choices"][0]["message"]["content"] or "{}"
                tokens_used = int(body.get("usage", {}).get("total_tokens", 0))
            except Exception as e:
                pool.report(key_state, resp.headers, status, latency_ms=latency_ms)
                return VLMCallResult(
                    data={},
                    raw_text=body_text[:300],
                    model=model,
                    stage=stage,
                    key_index=key_state.key_index,
                    latency_ms=round(latency_ms, 1),
                    fallback_used=self.fallback_active,
                    error=f"malformed completion payload: {e}",
                )

            pool.report(
                key_state,
                resp.headers,
                status,
                tokens_used=tokens_used,
                latency_ms=latency_ms,
            )

            try:
                cleaned = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.DOTALL | re.I)
                parsed = _extract_json_object(cleaned)
            except Exception as e:
                return VLMCallResult(
                    data={},
                    raw_text=raw_content,
                    model=model,
                    stage=stage,
                    key_index=key_state.key_index,
                    latency_ms=round(latency_ms, 1),
                    tokens_used=tokens_used,
                    fallback_used=self.fallback_active,
                    error=f"invalid JSON from VLM: {e}",
                )

            return VLMCallResult(
                data=parsed,
                raw_text=raw_content,
                model=model,
                stage=stage,
                key_index=key_state.key_index,
                latency_ms=round(latency_ms, 1),
                tokens_used=tokens_used,
                fallback_used=self.fallback_active,
            )

        return VLMCallResult(
            data={},
            raw_text="",
            model=self.active_vision_model if use_vision_model else self.parser_model,
            stage=stage,
            key_index=last_key_idx,
            latency_ms=0.0,
            fallback_used=self.fallback_active,
            error=last_err,
        )

    # ------------------------------------------------------------------ MOCK=1 simulation
    async def _mock_stage1(
        self, camera_id: str, people: int, vehicles: int
    ) -> VLMCallResult:
        key_state = await self.router_pool.acquire(camera_id)
        sim_ms = round(random.uniform(190.0, 390.0), 1)
        await asyncio.sleep(sim_ms / 1000.0)
        self.router_pool.report(key_state, {}, 200, tokens_used=210, latency_ms=sim_ms)

        self._mock_counter += 1
        presets = {
            "cam1": (
                "Entrance corridor with pedestrians walking toward the lobby.",
                ["face-recognition-live", "person-reid-search"],
                {},
            ),
            "cam2": (
                "Street roadway with cars passing through an urban junction.",
                ["alpr-webcam", "Vehicle-Speed-Estimation-System"],
                {"Vehicle-Speed-Estimation-System": "Is a vehicle visibly speeding past traffic?"},
            ),
            "cam3": (
                "Concourse walkway with moderate foot traffic and carried bags.",
                ["person-reid-search", "Crowd_Density_Estimator"],
                {},
            ),
            "cam4": (
                "Two-lane avenue with motorcycles and passenger cars.",
                ["Smart-Traffic-Violation-Detection", "alpr-webcam"],
                {
                    "Smart-Traffic-Violation-Detection": "Is a motorcycle rider without a helmet or riding triple?"
                },
            ),
            "cam5": (
                "Industrial loading bay with storage pallets and electrical panels.",
                ["fire-and-smoke-detection", "person-reid-search"],
                {},
            ),
            "cam6": (
                "Perimeter gate checkpoint with close-range subject near barrier.",
                ["realtime-weapon-detection", "pose-anomaly-live"],
                {},
            ),
        }
        desc, models, verify = presets.get(
            camera_id,
            (
                f"Active monitoring feed on {camera_id} with {people} people and {vehicles} vehicles.",
                ["realtime-weapon-detection", "fire-and-smoke-detection"][: (1 + (self._mock_counter % 2))],
                {},
            ),
        )
        data = {
            "description": desc,
            "people": people,
            "vehicles": vehicles,
            "model_name": models,
            "verify": verify,
        }
        return VLMCallResult(
            data=data,
            raw_text=json.dumps(data),
            model=self.active_vision_model,
            stage=1,
            key_index=key_state.key_index,
            latency_ms=sim_ms,
            tokens_used=210,
            fallback_used=self.fallback_active,
        )

    async def _mock_stage2(self, camera_id: str, prompt: str) -> VLMCallResult:
        key_state = await self.verify_pool.acquire(camera_id)
        sim_ms = round(random.uniform(140.0, 290.0), 1)
        await asyncio.sleep(sim_ms / 1000.0)
        self.verify_pool.report(key_state, {}, 200, tokens_used=95, latency_ms=sim_ms)

        self._mock_counter += 1
        # 4D live search confirmation vs 4B threat verification
        if '"match":bool' in prompt or "Does this crop match:" in prompt:
            is_match = True
            data: dict[str, Any] = {
                "match": is_match,
                "confidence": 0.89 if is_match else 0.24,
                "reason": (
                    "Color profile and vehicle/subject silhouette closely match the BOLO target."
                    if is_match
                    else "Color tone matches partially, but object class differs from target."
                ),
            }
        else:
            # Every 3rd Stage-2 verification returns confirmed=False to showcase 'suppressed' false-positive filtering
            s2_idx = getattr(self, "_mock_s2_counter", 0) + 1
            self._mock_s2_counter = s2_idx
            confirmed = (s2_idx % 3) != 0
            low = prompt.lower()
            if "firearm" in low or "weapon" in low:
                reason = (
                    "Subject is holding a dark handgun-shaped object in right hand."
                    if confirmed
                    else "Object held in hand appears to be a smartphone, not a weapon."
                )
            elif "fire" in low or "smoke" in low:
                reason = (
                    "Visible orange flame and rising grey smoke plume near floor."
                    if confirmed
                    else "Bright reflection from an LED lamp, no real smoke or flame."
                )
            else:
                reason = (
                    "Visual inspection of close-up crop confirms active violation/anomaly."
                    if confirmed
                    else "Close-up inspection shows normal activity; detector false alarm filtered."
                )
            data = {"confirmed": confirmed, "reason": reason}

        return VLMCallResult(
            data=data,
            raw_text=json.dumps(data),
            model=self.active_vision_model,
            stage=2,
            key_index=key_state.key_index,
            latency_ms=sim_ms,
            tokens_used=95,
            fallback_used=self.fallback_active,
        )

    async def _mock_parse_query(self, query_text: str) -> VLMCallResult:
        key_state = await self.verify_pool.acquire("investigator")
        sim_ms = round(random.uniform(110.0, 210.0), 1)
        await asyncio.sleep(sim_ms / 1000.0)
        self.verify_pool.report(key_state, {}, 200, tokens_used=80, latency_ms=sim_ms)

        q = query_text.lower()
        colors = ("red", "blue", "black", "white", "silver", "grey", "gray", "yellow", "green")
        found_color = next((c for c in colors if re.search(rf"\b{c}\b", q)), None)

        veh_types = ("car", "sedan", "suv", "truck", "van", "motorcycle", "bike", "bus")
        found_veh = next((v for v in veh_types if re.search(rf"\b{v}\b", q)), None)

        obj_types = ("backpack", "bag", "suitcase", "helmet", "package")
        found_obj = next((o for o in obj_types if re.search(rf"\b{o}\b", q)), None)

        plate_match = re.search(r"\b([A-Z]{2}\s*\d{1,2}\s*[A-Z]{1,3}\s*\d{3,4}|[A-Z0-9]{6,10})\b", query_text.upper())
        plate = plate_match.group(1).replace(" ", "") if plate_match and any(c.isdigit() for c in plate_match.group(1)) else None

        if found_veh or plate:
            kind = "vehicle"
            t_type = found_veh or "vehicle"
        elif found_obj and "wearing" not in q and "person" not in q and "man" not in q and "woman" not in q:
            kind = "object"
            t_type = found_obj
        else:
            kind = "person"
            t_type = "person"

        needs_face = kind == "person"
        data = {
            "targets": [
                {
                    "kind": kind,
                    "color": found_color,
                    "type": t_type,
                    "clothing": query_text.strip() if kind == "person" else None,
                    "plate": plate,
                    "extra": query_text.strip(),
                }
            ],
            "needs_face_match": needs_face,
        }
        return VLMCallResult(
            data=data,
            raw_text=json.dumps(data),
            model=self.parser_model,
            stage=2,
            key_index=key_state.key_index,
            latency_ms=sim_ms,
            tokens_used=80,
            fallback_used=False,
        )

    # ------------------------------------------------------------------ combined stats
    def stats(self) -> dict[str, Any]:
        """Combined telemetry for both Stage-1 and Stage-2 pools + 20-key grid."""
        r_stats = self.router_pool.stats()
        v_stats = self.verify_pool.stats()

        # Merge keys ordered by key_index (deduplicating when 1 single key is shared)
        merged_keys_by_idx: dict[int, dict[str, Any]] = {}
        for k in r_stats["keys"]:
            merged_keys_by_idx[k["key_index"]] = dict(k)
        for k in v_stats["keys"]:
            idx = k["key_index"]
            if idx in merged_keys_by_idx:
                merged_keys_by_idx[idx]["pool"] = "shared"
                merged_keys_by_idx[idx]["calls_1m"] += k["calls_1m"]
                merged_keys_by_idx[idx]["tokens_today"] += k["tokens_today"]
                merged_keys_by_idx[idx]["fails"] += k["fails"]
            else:
                merged_keys_by_idx[idx] = dict(k)

        all_lats = sorted(list(self.router_pool.latencies_ms) + list(self.verify_pool.latencies_ms))
        p50 = round(all_lats[int(len(all_lats) * 0.50)], 1) if all_lats else 0.0
        p95 = round(all_lats[min(len(all_lats) - 1, int(len(all_lats) * 0.95))], 1) if all_lats else 0.0

        all_keys = [merged_keys_by_idx[i] for i in sorted(merged_keys_by_idx)]
        return {
            "mock": self.mock,
            "primary_model": self.primary_model,
            "fallback_model": self.fallback_model,
            "active_model": self.active_vision_model,
            "parser_model": self.parser_model,
            "fallback_active": self.fallback_active,
            "fallback_reason": self.fallback_reason,
            "placeholder_keys_remaining": self.placeholder_count,
            "calls_per_min": r_stats["calls_1m"] + v_stats["calls_1m"],
            "total_calls": r_stats["total_calls"] + v_stats["total_calls"],
            "p50_latency_ms": p50,
            "p95_latency_ms": p95,
            "router_pool": r_stats,
            "verify_pool": v_stats,
            "keys": all_keys,
        }
