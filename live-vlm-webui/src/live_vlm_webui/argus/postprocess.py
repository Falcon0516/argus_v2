"""Optional per-model post-processing of raw detections (selected via `postprocess:` in models.yaml)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .registry import ModelSpec
from .schemas import Detection

PostFn = Callable[[list[Detection], np.ndarray, ModelSpec], list[Detection]]


def identity(dets, frame, spec):
    return dets


def crowd_grid(dets: list[Detection], frame: np.ndarray, spec: ModelSpec) -> list[Detection]:
    """Count people per grid cell and emit one crowd_<level> detection per busy cell.

    Levels come from spec.options: medium / high / critical (people per cell).
    Person boxes are kept as `person` detections (they never alert: see alert_labels).
    """
    gy, gx = spec.options.get("grid", [3, 3])
    med, high, crit = (
        spec.options.get(k, d) for k, d in (("medium", 5), ("high", 10), ("critical", 20))
    )
    h, w = frame.shape[:2]
    counts = np.zeros((gy, gx), dtype=int)
    for d in dets:
        if d.bbox is None:
            continue
        cx, cy = (d.bbox[0] + d.bbox[2]) / 2, (d.bbox[1] + d.bbox[3]) / 2
        counts[min(gy - 1, int(cy / h * gy)), min(gx - 1, int(cx / w * gx))] += 1

    out = list(dets)
    for r in range(gy):
        for c in range(gx):
            n = int(counts[r, c])
            level = (
                "crowd_critical"
                if n >= crit
                else "crowd_high" if n >= high else "crowd_medium" if n >= med else None
            )
            if level:
                box = (c * w / gx, r * h / gy, (c + 1) * w / gx, (r + 1) * h / gy)
                out.append(
                    Detection(
                        level,
                        1.0,
                        box,
                        {"count": n, "cell": [r, c], "total_people": int(counts.sum())},
                    )
                )
    return out


REGISTRY: dict[str, PostFn] = {"": identity, "identity": identity, "crowd_grid": crowd_grid}


def get(name: str) -> PostFn:
    try:
        return REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown postprocess '{name}' (available: {sorted(k for k in REGISTRY if k)})"
        ) from None
