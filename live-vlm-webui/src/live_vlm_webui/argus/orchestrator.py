"""Orchestrator: the two-speed loop that ties router, pool and events together.

  slow loop  (every few seconds / on scene change):  frame -> VLM router -> which models should be active
  fast loop  (every Nth frame):                       frame -> active agents (parallel) -> events

The VLM never blocks the fast loop: routing runs in a background thread and its decision is applied
on the next step after it lands.

Supports passive mode (router=None) when driven by an external VLM loop (e.g. live-vlm-webui).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import OrchestratorSettings
from .events import EventSink
from .imaging import iter_frames
from .pool import AgentPool
from .registry import ModelRegistry
from .router import SceneRouter
from .scene import SceneChangeDetector
from .schemas import AgentResult, Detection, Event, FrameContext, FrameReport, RouterDecision

log = logging.getLogger("argus.orchestrator")


@dataclass
class CameraSession:
    camera_id: str
    scene: SceneChangeDetector
    fallback_models: list[str] = field(default_factory=list)
    active: list[str] = field(default_factory=list)  # priority order, all currently pinned
    misses: dict[str, int] = field(default_factory=dict)
    description: str = ""
    last_route_t: float | None = None
    route_future: Future | None = None
    had_good_decision: bool = False
    last_decision: RouterDecision | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


def merge_active(
    current: list[str], misses: dict[str, int], target: list[str], drop_after: int, cap: int
) -> list[str]:
    """Hysteresis. Router picks enter immediately (in router order); a model that is missing from the
    latest decision lingers until it has been missing `drop_after` decisions in a row. Router picks
    always win the `cap` slots, so a lingering model can never crowd out a fresh pick.
    """
    for m in target:
        misses[m] = 0
    for m in current:
        if m not in target:
            misses[m] = misses.get(m, 0) + 1
    lingering = [m for m in current if m not in target and misses[m] < drop_after]
    for m in list(misses):
        if m not in target and m not in lingering:
            del misses[m]
    return (list(target) + lingering)[:cap]


class Orchestrator:
    def __init__(
        self,
        registry: ModelRegistry,
        router: SceneRouter | None,
        pool: AgentPool,
        sink: EventSink,
        settings: OrchestratorSettings,
    ):
        self.registry = registry
        self.router = router
        self.pool = pool
        self.sink = sink
        self.cfg = settings
        self._route_exec = (
            ThreadPoolExecutor(max_workers=2, thread_name_prefix="argus-route")
            if router is not None
            else None
        )
        self._agent_exec = ThreadPoolExecutor(
            max_workers=max(2, settings.max_loaded_models), thread_name_prefix="argus-agent"
        )
        self._sessions: dict[str, CameraSession] = {}

    # ---------------------------------------------------------------- sessions
    def new_session(self, camera_id: str, fallback_models: Iterable[str] = ()) -> CameraSession:
        fb = [m for m in fallback_models if m in self.registry]
        s = CameraSession(camera_id, SceneChangeDetector(self.cfg.scene_change_threshold), fb)
        self._sessions[camera_id] = s
        return s

    def close_session(self, s: CameraSession) -> None:
        with s.lock:
            for m in list(s.active):
                self.pool.release(m, s.camera_id)
            s.active = []
        self._sessions.pop(s.camera_id, None)

    def close(self) -> None:
        if self._route_exec is not None:
            self._route_exec.shutdown(wait=False, cancel_futures=True)
        self._agent_exec.shutdown(wait=False, cancel_futures=True)
        self.pool.shutdown()

    # ---------------------------------------------------------------- one-shot (image) mode
    def process_image(self, camera_id: str, frame: np.ndarray) -> FrameReport:
        """Route synchronously, spawn what is needed, run each selected agent once."""
        if self.router is None:
            raise RuntimeError("process_image requires a router")
        s = self.new_session(camera_id)
        decision = self.router.route(frame)
        s.scene.mark_routed(frame)
        s.last_route_t = time.monotonic()
        self.apply_decision(s, decision)
        report = FrameReport(camera_id, 0, list(s.active), decision=decision)
        self._run_active(s, frame, 0, report)
        self.close_session(s)
        return report

    # ---------------------------------------------------------------- streaming mode
    def run_stream(
        self,
        camera_id: str,
        source,
        max_frames: int | None = None,
        fallback_models: Iterable[str] = (),
        on_report=None,
    ) -> None:
        s = self.new_session(camera_id, fallback_models)
        try:
            for idx, frame in iter_frames(source, max_frames):
                report = self.step(s, frame, idx)
                if on_report:
                    on_report(report)
        finally:
            self.close_session(s)

    def step(self, s: CameraSession, frame: np.ndarray, idx: int) -> FrameReport:
        if self.router is not None:
            decision = self._poll_route(s)
            if decision is not None:
                self.apply_decision(s, decision)
            self._maybe_start_route(s, frame)
        else:
            decision = s.last_decision

        with s.lock:
            active_snapshot = list(s.active)
        report = FrameReport(s.camera_id, idx, active_snapshot, decision=decision)
        if active_snapshot and idx % self.cfg.agent_stride == 0:
            self._run_active(s, frame, idx, report)
        return report

    # ---------------------------------------------------------------- passive & manual driving
    def apply_decision(self, s: CameraSession, d: RouterDecision) -> None:
        """Public method to apply a RouterDecision (e.g. from an external VLM) to a CameraSession."""
        self._apply_decision(s, d)

    def run_agents(self, s: CameraSession, frame: np.ndarray, idx: int = 0) -> FrameReport:
        """Public method to run active agents on the given frame without running the router."""
        with s.lock:
            active_snapshot = list(s.active)
        report = FrameReport(s.camera_id, idx, active_snapshot, decision=s.last_decision)
        if active_snapshot:
            self._run_active(s, frame, idx, report)
        return report

    # ---------------------------------------------------------------- routing
    def _maybe_start_route(self, s: CameraSession, frame: np.ndarray) -> None:
        if self._route_exec is None or self.router is None:
            return
        if s.route_future is not None:  # one in-flight route per camera
            return
        now = time.monotonic()
        due = s.last_route_t is None
        if not due:
            since = now - s.last_route_t
            due = since >= self.cfg.router_interval_s or (
                since >= self.cfg.min_route_gap_s and s.scene.changed(frame)
            )
        if not due:
            return
        s.last_route_t = now
        s.scene.mark_routed(frame)
        s.route_future = self._route_exec.submit(self.router.route, frame.copy())
        self.pool.reap_idle()

    def _poll_route(self, s: CameraSession) -> RouterDecision | None:
        f = s.route_future
        if f is None or not f.done():
            return None
        s.route_future = None
        try:
            return f.result()
        except Exception as e:  # router.route() should not raise, but never let it kill the stream
            return RouterDecision("", (), error=f"router crashed: {e}")

    def _apply_decision(self, s: CameraSession, d: RouterDecision) -> None:
        s.last_decision = d
        if not d.ok:
            log.warning(
                "[%s] routing failed (%s); keeping %s",
                s.camera_id,
                d.error,
                s.active or "no models",
            )
            if not s.had_good_decision and s.fallback_models and not s.active:
                log.info(
                    "[%s] VLM unavailable, using fallback models %s", s.camera_id, s.fallback_models
                )
                self._set_active(s, s.fallback_models[: self.cfg.max_models_per_frame])
            return
        s.had_good_decision = True
        s.description = d.description
        if d.invalid:
            log.warning("[%s] VLM named unknown models (ignored): %s", s.camera_id, list(d.invalid))
        target = merge_active(
            s.active,
            s.misses,
            list(d.models),
            self.cfg.drop_after_misses,
            self.cfg.max_models_per_frame,
        )
        log.info(
            "[%s] route %.0f ms -> %s | active=%s | %s",
            s.camera_id,
            d.latency_ms,
            list(d.models) or ["none"],
            target,
            d.description,
        )
        self._set_active(s, target)

    def _set_active(self, s: CameraSession, target: list[str]) -> None:
        with s.lock:
            for m in list(s.active):
                if m not in target:
                    self.pool.release(m, s.camera_id)
            new_active: list[str] = []
            for m in target:
                if m in s.active or self.pool.acquire(m, s.camera_id) is not None:
                    new_active.append(m)
            s.active = new_active

    # ---------------------------------------------------------------- inference
    def _run_active(
        self, s: CameraSession, frame: np.ndarray, idx: int, report: FrameReport
    ) -> None:
        with s.lock:
            active_models = list(s.active)
        ctx = FrameContext(s.camera_id, idx, time.time(), s.description)
        jobs: list[tuple[str, Future]] = []
        for m in active_models:
            agent = self.pool.acquire(
                m, s.camera_id
            )  # cheap when warm; re-spawns if it was evicted
            if agent is None:
                continue
            jobs.append((m, self._agent_exec.submit(self._timed_infer, agent, frame, ctx)))
        for m, fut in jobs:
            try:
                dets, ms = fut.result(timeout=self.cfg.agent_timeout_s)
                res = AgentResult(m, s.camera_id, idx, dets, ms)
            except FutureTimeout:
                res = AgentResult(
                    m,
                    s.camera_id,
                    idx,
                    [],
                    self.cfg.agent_timeout_s * 1000,
                    error=f"timeout after {self.cfg.agent_timeout_s}s",
                )
            except Exception as e:
                res = AgentResult(m, s.camera_id, idx, [], 0.0, error=str(e))
            if res.error:
                log.error("[%s] %s failed: %s", s.camera_id, m, res.error)
            self.pool.touch(m, s.camera_id)
            report.results.append(res)
            report.events.extend(self._to_events(res, ctx))

    @staticmethod
    def _timed_infer(agent, frame, ctx) -> tuple[list[Detection], float]:
        t0 = time.perf_counter()
        dets = agent.infer(frame, ctx)
        return dets, (time.perf_counter() - t0) * 1000

    def _to_events(self, res: AgentResult, ctx: FrameContext) -> list[Event]:
        spec = self.registry.get(res.model)
        out: list[Event] = []
        for d in res.detections:
            if d.confidence < spec.min_confidence:
                continue
            if spec.alert_labels is not None and d.label not in spec.alert_labels:
                continue
            ev = Event(
                ctx.timestamp,
                ctx.camera_id,
                ctx.frame_index,
                res.model,
                spec.severity,
                d.label,
                d.confidence,
                d.bbox,
                ctx.scene_description,
                d.attributes,
            )
            if self.sink.emit(ev):
                out.append(ev)
        return out

    # ---------------------------------------------------------------- status
    def status(self) -> dict[str, Any]:
        """Return a status snapshot of the orchestrator, active sessions, pool, and recent events."""
        cameras: dict[str, Any] = {}
        for cid, s in list(self._sessions.items()):
            with s.lock:
                cameras[cid] = {
                    "active_models": list(s.active),
                    "description": s.description,
                    "last_decision": (
                        {
                            "description": s.last_decision.description,
                            "models": list(s.last_decision.models),
                            "latency_ms": s.last_decision.latency_ms,
                            "error": s.last_decision.error,
                            "ok": s.last_decision.ok,
                        }
                        if s.last_decision
                        else None
                    ),
                }
        return {
            "pool": self.pool.status(),
            "cameras": cameras,
            "recent_events": [e.to_dict() for e in list(self.sink.recent_events)[-20:]],
        }
