"""AgentPool: spawn detection agents lazily, keep at most N loaded, evict the least-recently-used.

Rules
  * An agent is only loaded when some camera's router decision asks for it (lazy spawn).
  * Stateless models are shared by all cameras (one instance); stateful models (temporal buffers,
    trackers) get one instance per camera so streams never contaminate each other.
  * An agent pinned by a camera is never evicted. If the pool is full of pinned agents the request is
    denied (acquire returns None) instead of crashing - the camera simply runs without that model.
  * A failed load is remembered for `fail_backoff_s` so a broken model is not reloaded every route.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

from .agents import BaseAgent, create_agent
from .memory_manager import MemoryManager
from .registry import ModelRegistry

log = logging.getLogger("argus.pool")


class _Entry:
    __slots__ = ("agent", "failed", "last_used", "pins", "ready")

    def __init__(self, agent: BaseAgent):
        self.agent = agent
        self.pins: set[str] = set()
        self.last_used = time.monotonic()
        self.ready = threading.Event()
        self.failed = False


class AgentPool:
    def __init__(
        self,
        registry: ModelRegistry,
        models_root: Path,
        max_loaded: int = 3,
        idle_ttl_s: float = 90.0,
        force_kind: str | None = None,
        fail_backoff_s: float = 30.0,
        factory: Callable[..., BaseAgent] = create_agent,
        memory_manager: MemoryManager | None = None,
    ):
        self.registry = registry
        self.models_root = Path(models_root)
        self.max_loaded = max_loaded
        self.idle_ttl_s = idle_ttl_s
        self.force_kind = force_kind
        self.fail_backoff_s = fail_backoff_s
        self._factory = factory
        self.memory_manager = memory_manager or MemoryManager()
        self._entries: OrderedDict[str, _Entry] = OrderedDict()  # LRU order: oldest first
        self._failed_until: dict[str, float] = {}
        self._lock = threading.RLock()
        self.spawn_count = 0
        self.evict_count = 0

    # -- keys ------------------------------------------------------------------------------
    def key(self, model: str, camera_id: str) -> str:
        return f"{model}@{camera_id}" if self.registry.get(model).stateful else model

    # -- public API ------------------------------------------------------------------------
    def acquire(self, model: str, camera_id: str) -> BaseAgent | None:
        """Return a loaded agent for (model, camera) and pin it to the camera, or None if unavailable."""
        key = self.key(model, camera_id)
        with self._lock:
            if self._failed_until.get(key, 0) > time.monotonic():
                return None
            entry = self._entries.get(key)
            if entry is None:
                if not self._make_room(key):
                    log.warning(
                        "pool full of pinned agents; cannot spawn %s for %s", model, camera_id
                    )
                    return None
                entry = _Entry(
                    self._factory(self.registry.get(model), self.models_root, self.force_kind)
                )
                self._entries[key] = entry
                loader = True
            else:
                loader = False
            first_pin = not entry.pins
            entry.pins.add(camera_id)
            entry.last_used = time.monotonic()
            self._entries.move_to_end(key)

        if loader:
            t0 = time.perf_counter()
            try:
                entry.agent.load()
                self.spawn_count += 1
                log.info(
                    "SPAWN %s (%.0f ms) loaded=%s",
                    key,
                    (time.perf_counter() - t0) * 1000,
                    self.loaded(),
                )
            except Exception as e:
                log.error("SPAWN FAILED %s: %s", key, e)
                with self._lock:
                    entry.failed = True
                    self._entries.pop(key, None)
                    self._failed_until[key] = time.monotonic() + self.fail_backoff_s
                entry.ready.set()
                return None
            entry.ready.set()
        else:
            entry.ready.wait(timeout=60)  # another camera is loading the same model
            if entry.failed or not entry.agent.loaded:
                return None
            if first_pin and self.registry.get(model).stateful:
                entry.agent.reset()  # stale temporal state from a previous activation
        return entry.agent

    def release(self, model: str, camera_id: str) -> None:
        """Unpin. The agent stays warm (cheap re-activation) until evicted or idle-reaped."""
        key = self.key(model, camera_id)
        with self._lock:
            entry = self._entries.get(key)
            if entry:
                entry.pins.discard(camera_id)
                entry.last_used = time.monotonic()

    def touch(self, model: str, camera_id: str) -> None:
        key = self.key(model, camera_id)
        with self._lock:
            entry = self._entries.get(key)
            if entry:
                entry.last_used = time.monotonic()
                self._entries.move_to_end(key)

    def reap_idle(self) -> list[str]:
        """Unload unpinned agents idle for longer than idle_ttl_s."""
        now = time.monotonic()
        with self._lock:
            stale = [
                k
                for k, e in self._entries.items()
                if not e.pins and e.ready.is_set() and now - e.last_used > self.idle_ttl_s
            ]
            victims = [(k, self._entries.pop(k)) for k in stale]
        for k, e in victims:
            self._unload(k, e, "idle")
        return [k for k, _ in victims]

    def loaded(self) -> list[str]:
        with self._lock:
            return list(self._entries)

    def status(self) -> dict:
        with self._lock:
            return {
                "max_loaded": self.max_loaded,
                "loaded": {k: sorted(e.pins) for k, e in self._entries.items()},
                "spawned_total": self.spawn_count,
                "evicted_total": self.evict_count,
            }

    def shutdown(self) -> None:
        with self._lock:
            victims = list(self._entries.items())
            self._entries.clear()
        for k, e in victims:
            self._unload(k, e, "shutdown")

    # -- internals -------------------------------------------------------------------------
    def _make_room(self, new_key: str) -> bool:
        """Caller holds the lock. Evict LRU unpinned entries until there is a free slot."""
        effective_max = self.max_loaded
        if self.memory_manager:
            effective_max = self.memory_manager.get_safe_max_loaded(self.max_loaded)
        while len(self._entries) >= effective_max:
            victim = next(
                (k for k, e in self._entries.items() if not e.pins and e.ready.is_set()), None
            )
            if victim is None:
                return False
            entry = self._entries.pop(victim)
            self.evict_count += 1
            # unload outside of long critical sections is nicer, but unload is fast and this keeps
            # the slot accounting exact (GPU memory is freed before the replacement loads).
            self._unload(victim, entry, f"evicted for {new_key}")
        return True

    def _unload(self, key: str, entry: _Entry, why: str) -> None:
        try:
            with entry.agent.lock:
                entry.agent.unload()
            log.info("UNLOAD %s (%s)", key, why)
            if self.memory_manager:
                self.memory_manager.clean_memory_caches()
        except Exception as e:  # unload must never take the pool down
            log.error("UNLOAD FAILED %s: %s", key, e)
