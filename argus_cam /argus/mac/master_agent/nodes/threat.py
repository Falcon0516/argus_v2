"""Threat assessment utilities (used by aggregator). Reserved for ML-based scoring."""
from typing import List


def compute_composite_threat(violence_score: float, crowd_count: int,
                             vlm_keywords: List[str], face_count: int) -> float:
    """
    Compute a composite threat score [0.0 - 1.0] from all signals.

    This is a weighted sum intended for future ML calibration.
    """
    score = 0.0
    score += min(violence_score, 1.0) * 0.4
    score += min(crowd_count / 20.0, 1.0) * 0.2
    score += min(len(vlm_keywords) / 5.0, 1.0) * 0.2
    score += min(face_count / 10.0, 1.0) * 0.1
    # Reserved 0.1 weight for future cross-camera correlation signal
    return min(score, 1.0)
