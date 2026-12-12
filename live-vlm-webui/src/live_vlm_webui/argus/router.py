"""Scene router: frame -> VLM -> validated RouterDecision.

The VLM is untrusted text-in/text-out. Everything it returns is parsed defensively and
checked against the registry, so a hallucinated model name can never reach the agent pool.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any

import numpy as np
import requests

from .config import VLMSettings
from .imaging import to_jpeg_b64
from .prompts import USER_PROMPT, build_system_prompt
from .registry import ModelRegistry
from .schemas import RouterDecision

log = logging.getLogger("argus.router")

# --------------------------------------------------------------------------- parsing
_THINK = re.compile(
    r"<think>.*?</think>", re.DOTALL | re.IGNORECASE
)  # reasoning models (e.g. Cosmos-Reason)
_ANSWER_TAGS = re.compile(r"</?answer>", re.IGNORECASE)
_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$", re.MULTILINE)


def _extract_json_object(text: str) -> dict[str, Any]:
    """Pull the first balanced {...} out of text (tolerates code fences / chatter around it)."""
    text = _FENCE.sub("", text.strip())
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object found")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError("unterminated JSON object")


def parse_decision(
    raw: str, registry: ModelRegistry, max_models: int = 3, latency_ms: float = 0.0
) -> RouterDecision:
    """Turn raw VLM text into a RouterDecision. Never raises: failures come back as .error."""
    cleaned = _ANSWER_TAGS.sub("", _THINK.sub("", raw))
    if "<think>" in cleaned.lower():  # reasoning was cut off by max_tokens: nothing usable after it
        return RouterDecision(
            "",
            (),
            raw=raw,
            latency_ms=latency_ms,
            error="VLM output truncated inside <think> block (raise vlm.max_tokens)",
        )
    try:
        obj = _extract_json_object(cleaned)
    except (ValueError, json.JSONDecodeError) as e:
        return RouterDecision(
            "", (), raw=raw, latency_ms=latency_ms, error=f"unparseable VLM output: {e}"
        )

    description = str(obj.get("description", "")).strip()
    names = obj.get("model_name", obj.get("models", []))
    if isinstance(names, str):
        names = [names]
    if not isinstance(names, list):
        return RouterDecision(
            description,
            (),
            raw=raw,
            latency_ms=latency_ms,
            error="'model_name' must be a list of strings",
        )

    chosen: list[str] = []
    invalid: list[str] = []
    saw_none = False
    for n in names:
        if not isinstance(n, str):
            invalid.append(repr(n))
            continue
        if n.strip().lower() == "none":
            saw_none = True
            continue
        canon = registry.canonicalize(n.strip())
        if canon is None:
            invalid.append(n)
        elif canon not in chosen:
            chosen.append(canon)

    if names and not chosen and not saw_none:
        # The VLM named only things that do not exist. That is a failed decision, not "nothing here".
        return RouterDecision(
            description,
            (),
            raw=raw,
            invalid=tuple(invalid),
            latency_ms=latency_ms,
            error=f"VLM returned only unknown models: {invalid}",
        )
    if not names:
        return RouterDecision(
            description, (), raw=raw, latency_ms=latency_ms, error="empty 'model_name'"
        )

    return RouterDecision(
        description,
        tuple(chosen[:max_models]),
        raw=raw,
        invalid=tuple(invalid),
        latency_ms=latency_ms,
    )


# --------------------------------------------------------------------------- VLM clients
class VLMClient(ABC):
    @abstractmethod
    def complete(self, frame: np.ndarray, system_prompt: str) -> str:
        """Return the raw text the VLM produced for this frame."""


class OpenAICompatVLM(VLMClient):
    """OpenAI-compatible /chat/completions client (vLLM, Ollama, NIM, ...)."""

    def __init__(self, cfg: VLMSettings):
        self.cfg = cfg
        self._session = requests.Session()

    def complete(self, frame: np.ndarray, system_prompt: str) -> str:
        cfg = self.cfg
        b64 = to_jpeg_b64(frame, cfg.image_max_side, cfg.jpeg_quality)
        payload = {
            "model": cfg.model,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": USER_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                    ],
                },
            ],
        }
        payload.update(cfg.extra_body)
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(cfg.api_key_env, "")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        url = cfg.base_url.rstrip("/") + "/chat/completions"

        last: Exception | None = None
        for attempt in range(cfg.retries + 1):
            try:
                r = self._session.post(url, json=payload, headers=headers, timeout=cfg.timeout_s)
                r.raise_for_status()
                choice = r.json()["choices"][0]
                if choice.get("finish_reason") == "length":
                    log.warning(
                        "VLM reply hit max_tokens (%d); JSON may be cut off - raise vlm.max_tokens",
                        cfg.max_tokens,
                    )
                return choice["message"]["content"] or ""
            except (requests.RequestException, KeyError, IndexError, ValueError) as e:
                last = e
                time.sleep(0.3 * (attempt + 1))
        raise RuntimeError(f"VLM call failed after {cfg.retries + 1} attempt(s): {last}")


class ScriptedVLM(VLMClient):
    """Deterministic stand-in for tests/demos: replays a list of decisions (dicts or raw strings)."""

    def __init__(self, script: Iterable[Any], loop: bool = True):
        self._script = list(script)
        self._i = 0
        self._loop = loop
        self.calls = 0

    def complete(self, frame: np.ndarray, system_prompt: str) -> str:
        self.calls += 1
        if not self._script:
            return json.dumps({"description": "empty script", "model_name": ["none"]})
        n = len(self._script)
        idx = self._i % n if self._loop else min(self._i, n - 1)
        self._i += 1
        item = self._script[idx]
        return item if isinstance(item, str) else json.dumps(item)


# --------------------------------------------------------------------------- router
class SceneRouter:
    def __init__(self, vlm: VLMClient, registry: ModelRegistry, max_models: int = 3):
        self.vlm = vlm
        self.registry = registry
        self.max_models = max_models
        self.system_prompt = build_system_prompt(registry, max_models)

    def route(self, frame: np.ndarray) -> RouterDecision:
        t0 = time.perf_counter()
        try:
            raw = self.vlm.complete(frame, self.system_prompt)
        except Exception as e:  # network down, timeout, bad frame ...
            return RouterDecision(
                "", (), latency_ms=(time.perf_counter() - t0) * 1000, error=str(e)
            )
        return parse_decision(
            raw, self.registry, self.max_models, (time.perf_counter() - t0) * 1000
        )
