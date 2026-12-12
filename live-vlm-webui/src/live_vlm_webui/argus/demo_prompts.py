"""Prompts for ARGUS 2-stage VLM routing, verification, and live police search.

Implements Section 4A (Stage-1 Router), 4B (Static + Dynamic Stage-2 Verify),
4C (Police Query Parser), and 4D (Live Search Candidate Confirmation).
"""

from __future__ import annotations

from typing import Any

from .registry import ModelRegistry

# 4B. Static verify prompts keyed by canonical model name and short alias
STATIC_VERIFY_PROMPTS: dict[str, str] = {
    "realtime-weapon-detection": (
        'Is a real firearm or knife clearly visible and held or carried? '
        'Toys, phones and tools are NOT weapons. JSON {"confirmed":bool,"reason":str}'
    ),
    "weapon": (
        'Is a real firearm or knife clearly visible and held or carried? '
        'Toys, phones and tools are NOT weapons. JSON {"confirmed":bool,"reason":str}'
    ),
    "fire-and-smoke-detection": (
        'Is there real visible fire or smoke (not a screen, lamp or steam)? '
        'JSON {"confirmed":bool,"reason":str}'
    ),
    "fire": (
        'Is there real visible fire or smoke (not a screen, lamp or steam)? '
        'JSON {"confirmed":bool,"reason":str}'
    ),
    "accident-detection": (
        'Is there a vehicle collision or overturned vehicle? '
        'JSON {"confirmed":bool,"reason":str}'
    ),
    "accident": (
        'Is there a vehicle collision or overturned vehicle? '
        'JSON {"confirmed":bool,"reason":str}'
    ),
    "Unattended-Baggage-Detection": (
        'Is a bag left alone with no person close to it? '
        'JSON {"confirmed":bool,"reason":str}'
    ),
    "baggage": (
        'Is a bag left alone with no person close to it? '
        'JSON {"confirmed":bool,"reason":str}'
    ),
    "shoplifting-detection": (
        'Is a person hiding merchandise in clothing or bag? '
        'JSON {"confirmed":bool,"reason":str}'
    ),
    "shoplift": (
        'Is a person hiding merchandise in clothing or bag? '
        'JSON {"confirmed":bool,"reason":str}'
    ),
}


def build_stage1_router_prompt(registry: ModelRegistry) -> str:
    """4A. Auto-generate Stage-1 router prompt from models.yaml."""
    lines = "\n".join(f"- {s.name} - {s.router_hint}" for s in registry.specs())
    return (
        "You are the scene router of a surveillance system. Look at the image.\n"
        "Return ONLY JSON:\n"
        "{\n"
        ' "description": "<one sentence about the scene>",\n'
        ' "people": <int>, "vehicles": <int>,\n'
        ' "model_name": ["<up to 3 names from the list below>"],\n'
        ' "verify": {"<model_name>": "<one short yes/no question to confirm this specific threat in a close-up>"}\n'
        "}\n"
        "Choose only models relevant to what you SEE. If nothing needs a specialist, return an empty list.\n"
        "Available models:\n"
        f"{lines}"
    )


def get_stage2_verify_prompt(
    model_name: str,
    dynamic_verify: dict[str, str] | None = None,
    registry: ModelRegistry | None = None,
    detection_label: str = "",
) -> str:
    """4B. Return static verify prompt if defined, else wrap Stage-1 dynamic verify question."""
    if model_name in STATIC_VERIFY_PROMPTS:
        return STATIC_VERIFY_PROMPTS[model_name]

    question = ""
    if dynamic_verify:
        question = str(dynamic_verify.get(model_name, "")).strip()

    if not question and registry is not None and model_name in registry:
        hint = registry.get(model_name).router_hint
        label_part = f" ({detection_label})" if detection_label else ""
        question = f"Is the following event clearly occurring{label_part}: {hint}?"
    elif not question:
        label_part = detection_label or model_name
        question = f"Is '{label_part}' clearly visible and genuinely occurring in this image?"

    return f'{question} Return ONLY JSON {{"confirmed":bool,"reason":str}}'


def build_police_query_prompt(query: str) -> str:
    """4C. Police natural-language search request parser prompt."""
    return (
        "Convert this police request into JSON:\n"
        '{"targets":[{"kind":"vehicle|person|object","color":str|null,"type":str|null,'
        '"clothing":str|null,"plate":str|null,"extra":str|null}],\n'
        ' "needs_face_match":bool}\n'
        f'Request: "{query.strip()}"'
    )


def format_target_description(target: dict[str, Any]) -> str:
    """Turn a parsed target dict into a concise human description for Prompt 4D."""
    parts: list[str] = []
    if target.get("color"):
        parts.append(str(target["color"]))
    if target.get("type"):
        parts.append(str(target["type"]))
    elif target.get("kind"):
        parts.append(str(target["kind"]))
    if target.get("clothing"):
        parts.append(f"wearing {target['clothing']}")
    if target.get("plate"):
        parts.append(f"plate {target['plate']}")
    if target.get("extra"):
        parts.append(str(target["extra"]))
    return " ".join(parts).strip() or "suspect target"


def build_candidate_confirm_prompt(target_description: str) -> str:
    """4D. Live search candidate crop confirmation prompt."""
    return (
        f"Does this crop match: {target_description}? Be strict about color and type.\n"
        'JSON {"match":bool,"confidence":0-1,"reason":str}'
    )
