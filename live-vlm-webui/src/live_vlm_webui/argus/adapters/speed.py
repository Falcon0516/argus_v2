"""Vehicle speed estimation adapter."""

from __future__ import annotations

import logging
from collections import defaultdict, deque

import numpy as np

from ..agents.base import AgentError, BaseAgent
from ..schemas import Detection, FrameContext

log = logging.getLogger("argus.adapters.speed")

VEHICLE_CLASSES = {2, 3, 5, 7}  # car, motorcycle, bus, truck


class SpeedAgent(BaseAgent):
    """Adapter for vehicle tracking and speed estimation."""

    def _load(self) -> None:
        from ..edge_yolo import SharedModelHub

        SharedModelHub.get_yolo_n()
        self._conf = float(self.spec.options.get("conf", 0.35))
        self._speed_limit = float(self.spec.options.get("speed_limit_kmh", 50.0))
        self._px_to_m = float(self.spec.options.get("pixels_per_meter", 14.0))
        self._next_id = 1
        self._tracks: dict[int, deque] = defaultdict(lambda: deque(maxlen=12))

    def _infer(self, frame: np.ndarray, ctx: FrameContext) -> list[Detection]:
        import time
        from ..edge_yolo import SharedModelHub

        res = SharedModelHub.predict_yolo_n(frame, conf=self._conf)
        if res is None or res.boxes is None:
            return []

        boxes = res.boxes.xyxy.cpu().numpy()
        classes = res.boxes.cls.cpu().numpy()
        now = ctx.timestamp or time.time()

        # Lightweight nearest-centroid association (<4 KB RAM per camera instead of spawning duplicate ByteTrack+YOLO!)
        detections = []
        used_tracks: set[int] = set()
        for box, cls_id in zip(boxes, classes):
            if int(cls_id) not in VEHICLE_CLASSES:
                continue
            cx = float((box[0] + box[2]) / 2.0)
            cy = float(box[3])

            best_tid = None
            best_dist = 95.0
            for tid, hist in list(self._tracks.items()):
                if tid in used_tracks or not hist:
                    continue
                last_t, lx, ly = hist[-1]
                if now - last_t > 2.5:
                    del self._tracks[tid]
                    continue
                dist = ((cx - lx) ** 2 + (cy - ly) ** 2) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_tid = tid

            if best_tid is None:
                best_tid = self._next_id
                self._next_id += 1
            used_tracks.add(best_tid)
            self._tracks[best_tid].append((now, cx, cy))

            pts = self._tracks[best_tid]
            if len(pts) >= 4:
                t0, x0, y0 = pts[0]
                t1, x1, y1 = pts[-1]
                dt = max(t1 - t0, 1e-3)
                if dt >= 0.15:
                    px_dist = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
                    speed_kmh = ((px_dist / self._px_to_m) / dt) * 3.6
                    if speed_kmh > self._speed_limit:
                        detections.append(
                            Detection(
                                f"speeding:{speed_kmh:.0f}kmh",
                                0.88,
                                tuple(float(v) for v in box),
                                {"speed_kmh": round(speed_kmh, 1), "tracker_id": best_tid},
                            )
                        )
        return detections

    def reset(self) -> None:
        self._tracks.clear()

    def _unload(self) -> None:
        self.reset()
