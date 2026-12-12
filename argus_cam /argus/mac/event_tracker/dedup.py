"""Deduplication window manager — suppress repeated events of the same type/camera."""
import time
import logging
from typing import Optional, Dict, Tuple

logger = logging.getLogger(__name__)

# Minimum seconds between duplicate events of the same (cam_id, event_type)
DEDUP_WINDOW_SECONDS = 30

# Severity ordering for comparison
SEVERITY_ORDER = {
    "none": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
    "critical": 4,
}


class DedupWindow:
    """
    In-memory deduplication window.

    Tracks recent events by (cam_id, event_type) and suppresses duplicates
    at the same or lower severity within a time window.
    """

    def __init__(self, window_seconds: int = DEDUP_WINDOW_SECONDS):
        self.window_seconds = window_seconds
        # {(cam_id, event_type): (last_severity, last_ts, event_id)}
        self._state: Dict[Tuple[str, str], Tuple[str, float, int]] = {}

    def should_create_new(self, cam_id: str, event_type: str,
                          severity: str, ts: float) -> bool:
        """
        Check if a new event should be created or suppressed.

        Returns True if a new event record should be created.
        Returns False if the event is a duplicate within the window.
        """
        key = (cam_id, event_type)
        sev_val = SEVERITY_ORDER.get(severity, 0)

        if key in self._state:
            last_sev, last_ts, last_id = self._state[key]
            last_sev_val = SEVERITY_ORDER.get(last_sev, 0)
            elapsed = ts - last_ts

            if elapsed < self.window_seconds and sev_val <= last_sev_val:
                # Same or lower severity within window → suppress
                logger.debug(
                    f"Dedup: suppressed {cam_id}/{event_type} "
                    f"(severity={severity} <= {last_sev}, elapsed={elapsed:.1f}s < {self.window_seconds}s)"
                )
                return False

        # New event or escalation or window expired
        return True

    def update(self, cam_id: str, event_type: str,
               severity: str, ts: float, event_id: int) -> None:
        """Update dedup state after a new event is created."""
        key = (cam_id, event_type)
        self._state[key] = (severity, ts, event_id)

    def update_existing(self, cam_id: str, event_type: str) -> Optional[int]:
        """
        Get the event_id of the existing suppressed event, if any.

        Returns the event_id if there's an active entry, or None.
        """
        key = (cam_id, event_type)
        if key in self._state:
            return self._state[key][2]  # event_id
        return None

    def clear_expired(self) -> int:
        """Remove entries older than the window. Returns count of removed entries."""
        now = time.time()
        expired = [
            k for k, (_, ts, _) in self._state.items()
            if now - ts > self.window_seconds * 2  # Keep for 2x window as buffer
        ]
        for k in expired:
            del self._state[k]
        return len(expired)
