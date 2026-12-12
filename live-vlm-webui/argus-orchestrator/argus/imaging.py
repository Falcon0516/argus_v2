"""Frame I/O helpers (OpenCV)."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Iterator, Union

import numpy as np


def _cv2():
    try:
        import cv2

        return cv2
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "OpenCV is required for image/video I/O: pip install opencv-python"
        ) from e


def to_jpeg_b64(frame: np.ndarray, max_side: int = 768, quality: int = 80) -> str:
    """Downscale (never upscale) a BGR frame and return base64 JPEG for the VLM."""
    cv2 = _cv2()
    h, w = frame.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        frame = cv2.resize(
            frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def read_image(path: Union[str, Path]) -> np.ndarray:
    img = _cv2().imread(str(path))
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return img


def iter_frames(
    source: Union[str, int], max_frames: int | None = None
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, BGR frame) from a webcam index, video file or RTSP/HTTP URL."""
    cv2 = _cv2()
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video source: {source!r}")
    try:
        i = 0
        while max_frames is None or i < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            yield i, frame
            i += 1
    finally:
        cap.release()
