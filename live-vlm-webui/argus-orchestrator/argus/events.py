"""Event sink: JSONL audit log + optional callbacks (NATS / Telegram / dashboard later)."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Callable, Iterable, Optional

from .schemas import Event

log = logging.getLogger("argus.events")


class EventSink:
    def __init__(
        self,
        path: Optional[Path] = None,
        cooldown_s: float = 10.0,
        callbacks: Iterable[Callable[[Event], None]] = (),
        echo: bool = True,
    ):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cooldown_s = cooldown_s
        self.callbacks = list(callbacks)
        self.echo = echo
        self._last: dict[tuple[str, str, str], float] = {}
        self._lock = threading.Lock()
        self.recent_events: list[Event] = []

    def emit(self, event: Event) -> bool:
        """Record the event unless an identical (camera, model, label) alert fired within the cooldown.

        Critical events use a 3x shorter cooldown so they are never hidden for long.
        """
        k = (event.camera_id, event.model, event.label)
        cool = self.cooldown_s / 3 if event.severity == "critical" else self.cooldown_s
        now = time.monotonic()
        with self._lock:
            if now - self._last.get(k, -1e9) < cool:
                return False
            self._last[k] = now
            self.recent_events.append(event)
            if len(self.recent_events) > 50:
                self.recent_events.pop(0)
            if self.path:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(event.to_dict()) + "\n")
        if self.echo:
            log.warning(
                "ALERT [%s] cam=%s model=%s label=%s conf=%.2f",
                event.severity.upper(),
                event.camera_id,
                event.model,
                event.label,
                event.confidence,
            )
        for cb in self.callbacks:
            try:
                cb(event)
            except Exception as e:
                log.error("event callback failed: %s", e)
        return True
