"""Find / check the OpenAI-compatible VLM backend (the same ones live-vlm-webui talks to).

live-vlm-webui is only a web UI in front of an OpenAI-compatible server (Ollama :11434, vLLM :8000,
SGLang :30000, NVIDIA API Catalog, ...). ARGUS talks to that SAME backend directly - never to the
WebUI's own port (8090), which only serves a browser/WebRTC front end.
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Optional

import requests

from .config import VLMSettings

LOCAL_BACKENDS = (
    ("http://localhost:11434/v1", "Ollama"),
    ("http://localhost:8000/v1", "vLLM"),
    ("http://localhost:30000/v1", "SGLang"),
)
# first four mirror live-vlm-webui's auto-detection; the rest are extra common VLM names
VISION_KEYWORDS = (
    "vision",
    "llava",
    "llama-3.2",
    "gemini",
    "-vl",
    "cosmos",
    "pixtral",
    "minicpm-v",
    "gemma3",
)


class VLMBackendError(RuntimeError):
    pass


def list_models(base_url: str, api_key: Optional[str] = None, timeout: float = 3.0) -> list[str]:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    r = requests.get(base_url.rstrip("/") + "/models", headers=headers, timeout=timeout)
    r.raise_for_status()
    return [m.get("id", "") for m in r.json().get("data", []) if m.get("id")]


def pick_model(models: list[str]) -> Optional[str]:
    for m in models:
        if any(k in m.lower() for k in VISION_KEYWORDS):
            return m
    return models[0] if models else None


def autodetect(timeout: float = 2.0) -> Optional[tuple[str, str, str]]:
    """(base_url, model, backend_name) of the first local backend that answers, else None."""
    for base, name in LOCAL_BACKENDS:
        try:
            model = pick_model(list_models(base, timeout=timeout))
        except (requests.RequestException, ValueError):
            continue
        if model:
            return base, model, name
    return None


def resolve_vlm_settings(cfg: VLMSettings) -> VLMSettings:
    """Replace base_url/model == 'auto' with a detected local backend; otherwise return cfg unchanged."""
    base_auto, model_auto = cfg.base_url == "auto", cfg.model == "auto"
    if not (base_auto or model_auto):
        return cfg
    key = os.environ.get(cfg.api_key_env) or None
    if base_auto:
        found = autodetect()
        if not found:
            raise VLMBackendError(
                "vlm.base_url=auto but no backend found on :11434 (Ollama), :8000 (vLLM) or "
                ":30000 (SGLang). Start one or set vlm.base_url explicitly."
            )
        return replace(cfg, base_url=found[0], model=found[1] if model_auto else cfg.model)
    try:
        model = pick_model(list_models(cfg.base_url, key))
    except requests.RequestException as e:
        raise VLMBackendError(f"cannot list models at {cfg.base_url}: {e}") from e
    if not model:
        raise VLMBackendError(f"no models served at {cfg.base_url}")
    return replace(cfg, model=model)
