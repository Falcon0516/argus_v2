#!/usr/bin/env python3
"""Pre-Demo Groq 20-Key Health & Model Readiness Checker (Section 9 Checklist #2).

Tests every key loaded from `./keys.json`, `GROQ_KEYS`, or `.env` once, reporting:
- Healthy keys + latency + remaining rate-limit quota
- Rate-limited keys (429)
- Dead / flagged keys (401 / 403) to remove before the live demo
- Primary model (`qwen/qwen3.8-27b`) vs Fallback (`meta-llama/llama-4-scout-17b-16e-instruct`) availability
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE_ROOT / "live-vlm-webui" / "src"))

import aiohttp  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from live_vlm_webui.argus.vlm.key_router import (  # noqa: E402
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_GROQ_BASE_URL,
    DEFAULT_PARSER_MODEL,
    DEFAULT_PRIMARY_MODEL,
    _is_placeholder,
    _mask_key,
    load_groq_keys,
)


async def probe_single_key(
    session: aiohttp.ClientSession,
    idx: int,
    pool_label: str,
    key: str,
    model: str,
    mock: bool = False,
) -> dict:
    if _is_placeholder(key):
        return {
            "idx": idx,
            "pool": pool_label,
            "masked": _mask_key(key),
            "status": "PLACEHOLDER",
            "code": 0,
            "ms": 0.0,
            "note": "Replace in keys.json",
        }

    if mock:
        await asyncio.sleep(0.02)
        return {
            "idx": idx,
            "pool": pool_label,
            "masked": _mask_key(key),
            "status": "HEALTHY (MOCK)",
            "code": 200,
            "ms": 20.0,
            "note": f"model={model}",
        }

    url = f"{DEFAULT_GROQ_BASE_URL}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": 'Reply ONLY JSON: {"ok":true}'}],
        "max_tokens": 16,
        "temperature": 0.0,
    }
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    t0 = time.perf_counter()
    try:
        async with session.post(url, json=payload, headers=headers) as resp:
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            rem_req = resp.headers.get("x-ratelimit-remaining-requests", "?")
            body_txt = await resp.text()
            if resp.status == 200:
                status = "HEALTHY"
                note = f"rem_req={rem_req}"
            elif resp.status == 429:
                status = "COOLDOWN_429"
                note = f"retry-after={resp.headers.get('retry-after', '20s')}"
            elif resp.status in (401, 403):
                status = "DEAD_AUTH"
                note = "REMOVE THIS KEY (401/403)"
            elif resp.status in (400, 404) and "model" in body_txt.lower():
                status = "MODEL_UNAVAIL"
                note = f"{model} unavailable -> will auto-flip to {DEFAULT_FALLBACK_MODEL}"
            else:
                status = f"HTTP_{resp.status}"
                note = body_txt[:60].replace("\n", " ")
            return {
                "idx": idx,
                "pool": pool_label,
                "masked": _mask_key(key),
                "status": status,
                "code": resp.status,
                "ms": ms,
                "note": note,
            }
    except Exception as e:
        return {
            "idx": idx,
            "pool": pool_label,
            "masked": _mask_key(key),
            "status": "NET_ERROR",
            "code": -1,
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "note": str(e)[:60],
        }


async def main_async(args: argparse.Namespace) -> int:
    load_dotenv(WORKSPACE_ROOT / "live-vlm-webui" / ".env")
    load_dotenv(WORKSPACE_ROOT / ".env")

    keys_file = Path(args.keys_file) if args.keys_file else (WORKSPACE_ROOT / "keys.json")
    real_keys, placeholder_count = load_groq_keys(keys_file=keys_file, mock=False)
    keys_to_show, _ = load_groq_keys(keys_file=keys_file, mock=args.mock)

    if not keys_to_show and keys_file.is_file():
        import json

        raw = json.loads(keys_file.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            keys_to_show = [str(x).strip() for x in raw if str(x).strip()]
        elif isinstance(raw, dict) and isinstance(raw.get("keys"), list):
            keys_to_show = [str(x).strip() for x in raw["keys"] if str(x).strip()]
    print("=" * 86)
    print(f"ARGUS Groq Key Pool Diagnostic  |  keys_file={keys_file}")
    print(
        f"Real keys found: {len(real_keys)}  |  Placeholders remaining: {placeholder_count}  |  "
        f"Primary: {args.model}  |  4C Parser: {DEFAULT_PARSER_MODEL}"
    )
    print("=" * 86)

    if not keys_to_show:
        print("No keys found in keys.json or GROQ_KEYS.")
        return 1

    split_idx = min(8, max(1, round(len(keys_to_show) * 0.4)))
    timeout = aiohttp.ClientTimeout(total=15.0)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        tasks = [
            probe_single_key(
                session=session,
                idx=i,
                pool_label="router" if i < split_idx else "verify",
                key=k,
                model=args.model,
                mock=args.mock,
            )
            for i, k in enumerate(keys_to_show)
        ]
        results = await asyncio.gather(*tasks)

        # If primary model returned MODEL_UNAVAIL on a real key, automatically test fallback model!
        if any(r["status"] == "MODEL_UNAVAIL" for r in results) and args.model == DEFAULT_PRIMARY_MODEL:
            print(
                f"\n[!] Primary model '{DEFAULT_PRIMARY_MODEL}' reported unavailable; "
                f"probing fallback '{DEFAULT_FALLBACK_MODEL}'..."
            )
            first_real = next((i for i, k in enumerate(keys_to_show) if not _is_placeholder(k)), None)
            if first_real is not None:
                fb_res = await probe_single_key(
                    session,
                    first_real,
                    "fallback",
                    keys_to_show[first_real],
                    DEFAULT_FALLBACK_MODEL,
                    mock=args.mock,
                )
                print(
                    f"    Fallback Probe -> {fb_res['status']} (HTTP {fb_res['code']}, {fb_res['ms']}ms) {fb_res['note']}\n"
                )

    print(f"{'IDX':<5} {'POOL':<8} {'KEY':<18} {'STATUS':<16} {'LATENCY':<9} {'NOTES'}")
    print("-" * 86)
    dead = 0
    healthy = 0
    for r in results:
        if r["status"].startswith("HEALTHY"):
            healthy += 1
        elif r["status"] == "DEAD_AUTH":
            dead += 1
        print(
            f"#{r['idx']:02d}   {r['pool']:<8} {r['masked']:<18} {r['status']:<16} "
            f"{r['ms']:>6.1f}ms  {r['note']}"
        )
    print("-" * 86)
    print(f"Summary: {healthy} healthy, {dead} dead, {placeholder_count} placeholders.")
    return 1 if dead > 0 else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Test all Groq keys in keys.json / GROQ_KEYS.")
    parser.add_argument("--keys-file", default=None, help="Path to keys.json")
    parser.add_argument("--model", default=DEFAULT_PRIMARY_MODEL, help="Vision model to probe")
    parser.add_argument("--mock", action="store_true", help="Dry-run without network requests")
    args = parser.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
