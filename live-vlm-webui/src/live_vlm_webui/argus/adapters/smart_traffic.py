"""Smart traffic violation detection adapter (helmet violations, tripling/passenger count)."""

from __future__ import annotations

import logging

import numpy as np

from ..agents.base import AgentError, BaseAgent
from ..schemas import Detection, FrameContext

log = logging.getLogger("argus.adapters.smart_traffic")

PERSON_CLASS = 0
MOTORCYCLE_CLASS = 3


def _box_overlap(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return (x2 - x1) * (y2 - y1)


class SmartTrafficAgent(BaseAgent):
    """Adapter for smart traffic violations: tripling (multiple riders) and helmet checking."""

    def _load(self) -> None:
        from ..edge_yolo import SharedModelHub

        SharedModelHub.get_yolo_n()
        self._conf = float(self.spec.options.get("conf", 0.35))

    def _infer(self, frame: np.ndarray, ctx: FrameContext) -> list[Detection]:
        import cv2
        from ..edge_yolo import SharedModelHub

        res = SharedModelHub.predict_yolo_n(frame, conf=self._conf)
        if not res or res.boxes is None:
            return []

        boxes = res.boxes.xyxy.cpu().numpy()
        classes = res.boxes.cls.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()

        motorcycles = [
            (box, confs[i]) for i, box in enumerate(boxes) if int(classes[i]) == MOTORCYCLE_CLASS
        ]
        persons = [box for i, box in enumerate(boxes) if int(classes[i]) == PERSON_CLASS]

        detections = []
        fh, fw = frame.shape[:2]
        for moto_box, moto_conf in motorcycles:
            riders = [p for p in persons if _box_overlap(moto_box, p) > 0]
            union_box = list(moto_box)
            for rb in riders:
                union_box[0] = min(union_box[0], rb[0])
                union_box[1] = min(union_box[1], rb[1])
                union_box[2] = max(union_box[2], rb[2])
                union_box[3] = max(union_box[3], rb[3])

            if len(riders) >= 3:
                detections.append(
                    Detection(
                        "tripling_violation",
                        float(moto_conf),
                        tuple(float(v) for v in union_box),
                        {"violation": "tripling", "rider_count": len(riders)},
                    )
                )
            elif len(riders) >= 1:
                for rb in riders:
                    rx1, ry1, rx2, ry2 = map(int, rb)
                    head_h = max(8, int((ry2 - ry1) * 0.22))
                    head_crop = frame[
                        max(0, ry1) : min(fh, ry1 + head_h),
                        max(0, rx1) : min(fw, rx2),
                    ]
                    if head_crop.size > 0:
                        ycrcb = cv2.cvtColor(head_crop, cv2.COLOR_BGR2YCrCb)
                        skin_mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
                        skin_ratio = float(np.count_nonzero(skin_mask)) / float(skin_mask.size)
                        if skin_ratio >= 0.14:
                            detections.append(
                                Detection(
                                    "no_helmet_violation",
                                    max(0.55, float(moto_conf)),
                                    tuple(float(v) for v in union_box),
                                    {"violation": "no_helmet", "skin_ratio": round(skin_ratio, 3)},
                                )
                            )
                            break

        return detections

    def _unload(self) -> None:
        pass
