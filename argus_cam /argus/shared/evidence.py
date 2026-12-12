"""Evidence file management — save, hash, and retrieve evidence artifacts."""
import base64
import hashlib
import os
import time
import logging
from typing import Optional

from argus import config

logger = logging.getLogger(__name__)


def ensure_evidence_dir() -> str:
    """Create and return the evidence directory path."""
    os.makedirs(config.EVIDENCE_DIR, exist_ok=True)
    return config.EVIDENCE_DIR


def save_frame_as_evidence(frame_b64: str, cam_id: str, frame_no: int,
                           tag: str = "alert") -> tuple[str, str]:
    """
    Save a base64-encoded JPEG frame to the evidence directory.

    Returns:
        (file_path, sha256_hash) tuple
    """
    ensure_evidence_dir()
    ts = int(time.time())
    filename = f"{cam_id}_{frame_no}_{ts}_{tag}.jpg"
    filepath = os.path.join(config.EVIDENCE_DIR, filename)

    raw = base64.b64decode(frame_b64)
    sha256 = hashlib.sha256(raw).hexdigest()

    with open(filepath, "wb") as f:
        f.write(raw)

    logger.info(f"Evidence saved: {filepath} ({len(raw)} bytes, sha256={sha256[:16]}...)")
    return filepath, sha256


def save_media_as_evidence(data: bytes, cam_id: str, extension: str,
                           tag: str = "officer_submitted") -> tuple[str, str]:
    """
    Save raw media bytes (image, audio, video) to evidence directory.

    Returns:
        (file_path, sha256_hash) tuple
    """
    ensure_evidence_dir()
    ts = int(time.time())
    filename = f"{cam_id}_{ts}_{tag}.{extension}"
    filepath = os.path.join(config.EVIDENCE_DIR, filename)

    sha256 = hashlib.sha256(data).hexdigest()

    with open(filepath, "wb") as f:
        f.write(data)

    logger.info(f"Media evidence saved: {filepath} ({len(data)} bytes)")
    return filepath, sha256


def compute_hash(data: bytes) -> str:
    """Compute SHA-256 hash of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def get_evidence_path(filename: str) -> Optional[str]:
    """Get full path for an evidence filename, or None if it doesn't exist."""
    path = os.path.join(config.EVIDENCE_DIR, filename)
    return path if os.path.exists(path) else None
