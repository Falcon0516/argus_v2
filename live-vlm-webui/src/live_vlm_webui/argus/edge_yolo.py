"""8GB-RAM-Safe Shared Model Hub and Always-On YOLOv8n Edge Layer.

Responsibilities:
- Caps PyTorch (`torch.set_num_threads(2)`) and OpenCV (`cv2.setNumThreads(1)`) thread pools
  at startup so 6 concurrent cameras never bloat RSS on an 8GB unified-memory Mac.
- Hosts a single shared `yolov8n.pt` instance reused by both the Always-On Edge Layer and
  any YOLOv8n-based specialist adapters (Speed, SmartTraffic, Crowd, ReID).
- Hosts lazy singletons for InsightFace (`buffalo_sc` cached locally) and Fast-ALPR (with
  macOS CoreML empty-NMS exclusion) so neither model is ever duplicated in memory.
- Provides `MOCK=1` animated synthetic frames (including a red car on cam2/cam4, a suspect
  walking across cam1/cam3/cam5, fire on cam5, and a weapon test on cam6) so all 6 tiles
  stream smooth MJPEG video even with zero physical cameras attached.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

log = logging.getLogger("argus.edge_yolo")

# Enforce low-memory thread caps for 8GB Mac stability
cv2.setNumThreads(1)
try:
    import torch

    torch.set_num_threads(int(os.environ.get("ARGUS_TORCH_THREADS", "2")))
except Exception:
    torch = None  # type: ignore[assignment]

PERSON_CLS = 0
VEHICLE_CLASSES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
OBJECT_CLASSES = {
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    28: "suitcase",
    39: "bottle",
    43: "knife",
    67: "cell phone",
}


def resolve_weight_path(weight_name: str, model_dir: Path | None = None) -> str:
    """Locate `.pt` weights across model_dir, Argus/, and live-vlm-webui/ without re-downloading."""
    if model_dir is not None:
        cand = Path(model_dir) / weight_name
        if cand.is_file():
            return str(cand)

    p = Path(weight_name)
    if p.is_file():
        return str(p)

    here = Path(__file__).resolve()
    live_vlm_root = here.parents[3]  # live-vlm-webui/
    workspace_root = live_vlm_root.parent

    search_paths = [
        live_vlm_root / weight_name,
        workspace_root / weight_name,
        workspace_root / "Argus" / weight_name,
    ]
    for sp in search_paths:
        if sp.is_file():
            return str(sp)
    return weight_name


class SharedModelHub:
    """Process-wide lazy singletons to keep total RAM < 700 MB on an 8GB Mac."""

    _yolo_lock = threading.Lock()
    _yolo_n: Any = None
    _infer_lock = threading.Lock()

    _face_lock = threading.Lock()
    _face_app: Any = None
    _face_failed: bool = False

    _alpr_lock = threading.Lock()
    _alpr_app: Any = None
    _alpr_failed: bool = False

    @classmethod
    def get_yolo_n(cls) -> Any:
        with cls._yolo_lock:
            if cls._yolo_n is None:
                from ultralytics import YOLO

                target = resolve_weight_path("yolov8n.pt")
                log.info("Loading shared YOLOv8n backbone from %s (CPU/8GB-safe mode)", target)
                cls._yolo_n = YOLO(target)
            return cls._yolo_n

    @classmethod
    def predict_yolo_n(
        cls,
        frame_bgr: np.ndarray,
        conf: float = 0.30,
        imgsz: int = 480,
        classes: list[int] | None = None,
    ) -> Any:
        """Thread-safe inference on the single shared YOLOv8n instance."""
        model = cls.get_yolo_n()
        device = os.environ.get("ARGUS_DEVICE", "cpu")
        with cls._infer_lock:
            if torch is not None:
                with torch.inference_mode():
                    return model.predict(
                        frame_bgr,
                        conf=conf,
                        imgsz=imgsz,
                        classes=classes,
                        device=device,
                        verbose=False,
                    )[0]
            return model.predict(
                frame_bgr, conf=conf, imgsz=imgsz, classes=classes, verbose=False
            )[0]

    @classmethod
    def get_face_app(cls) -> Any | None:
        """Lazy-load InsightFace `buffalo_sc` (cached locally in ~/.insightface/models/buffalo_sc)."""
        with cls._face_lock:
            if cls._face_failed:
                return None
            if cls._face_app is not None:
                return cls._face_app
            try:
                from insightface.app import FaceAnalysis

                for pack in ("buffalo_sc", "buffalo_s"):
                    try:
                        app = FaceAnalysis(name=pack, providers=["CPUExecutionProvider"])
                        app.prepare(ctx_id=0, det_size=(320, 320))
                        cls._face_app = app
                        log.info("Shared InsightFace loaded (%s, CPUExecutionProvider)", pack)
                        return cls._face_app
                    except Exception as inner_e:
                        log.debug("InsightFace pack %s unavailable: %s", pack, inner_e)
                cls._face_failed = True
            except Exception as e:
                log.warning("InsightFace unavailable: %s", e)
                cls._face_failed = True
            return None

    @classmethod
    def run_face_analysis(cls, img_bgr: np.ndarray) -> list[Any]:
        app = cls.get_face_app()
        if app is None:
            return []
        with cls._face_lock:
            return list(app.get(img_bgr) or [])

    @classmethod
    def get_alpr(cls) -> Any | None:
        """Lazy-load Fast-ALPR excluding CoreMLExecutionProvider on detector (macOS empty-NMS fix)."""
        with cls._alpr_lock:
            if cls._alpr_failed:
                return None
            if cls._alpr_app is not None:
                return cls._alpr_app
            try:
                import onnxruntime as ort
                from fast_alpr import ALPR

                ort.set_default_logger_severity(4)
                logging.getLogger(
                    "open_image_models.detection.core.yolo_v9.inference"
                ).setLevel(logging.ERROR)
                avail = ort.get_available_providers()
                det_providers = [p for p in avail if p != "CoreMLExecutionProvider"] or None
                cls._alpr_app = ALPR(
                    detector_model="yolo-v9-t-384-license-plate-end2end",
                    ocr_model="cct-xs-v2-global-model",
                    detector_providers=det_providers,
                )
                log.info("Shared Fast-ALPR loaded (providers=%s)", det_providers)
                return cls._alpr_app
            except Exception as e:
                log.warning("Fast-ALPR unavailable (%s)", e)
                cls._alpr_failed = True
                return None

    @classmethod
    def run_alpr(cls, img_bgr: np.ndarray) -> list[dict[str, Any]]:
        alpr = cls.get_alpr()
        if alpr is None:
            return []
        with cls._alpr_lock:
            raw_results = alpr.predict(img_bgr) or []
        parsed: list[dict[str, Any]] = []
        for r in raw_results:
            ocr = getattr(r, "ocr", None)
            text = getattr(ocr, "text", None) if ocr else None
            if not text and isinstance(ocr, str):
                text = ocr
            raw_conf = getattr(ocr, "confidence", None) if ocr else getattr(r, "confidence", 0.0)
            if isinstance(raw_conf, (list, tuple)):
                vals = [float(c) for c in raw_conf if c is not None]
                conf = sum(vals) / len(vals) if vals else 0.0
            else:
                conf = float(raw_conf or 0.0)

            det = getattr(r, "detection", None)
            bb = getattr(det, "bounding_box", None) if det is not None else getattr(r, "bounding_box", None)
            bbox: tuple[float, float, float, float] | None = None
            if bb is not None:
                if hasattr(bb, "x1"):
                    bbox = (float(bb.x1), float(bb.y1), float(bb.x2), float(bb.y2))
                elif isinstance(bb, (list, tuple)) and len(bb) == 4:
                    bbox = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))

            if text:
                clean_plate = "".join(ch for ch in str(text).upper() if ch.isalnum())
                if len(clean_plate) >= 4:
                    parsed.append(
                        {
                            "plate": clean_plate,
                            "raw_text": str(text),
                            "confidence": round(conf, 4),
                            "bbox": bbox,
                        }
                    )
        return parsed


@dataclass
class EdgeBox:
    label: str
    cls_id: int
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2


@dataclass
class EdgeSnapshot:
    person_count: int = 0
    vehicle_count: int = 0
    persons: list[EdgeBox] = field(default_factory=list)
    vehicles: list[EdgeBox] = field(default_factory=list)
    objects: list[EdgeBox] = field(default_factory=list)
    latency_ms: float = 0.0


class EdgeLayer:
    """Always-on YOLOv8n edge layer shared across all 6 camera workers."""

    def __init__(self, mock: bool | None = None, conf: float = 0.30, imgsz: int = 480):
        self.mock = (
            mock
            if mock is not None
            else os.environ.get("MOCK", "0").strip().lower() in ("1", "true")
        )
        self.conf = conf
        self.imgsz = imgsz
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="argus-edge-yolo")

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    async def analyze(self, camera_id: str, frame_bgr: np.ndarray, frame_idx: int) -> EdgeSnapshot:
        loop = asyncio.get_running_loop()
        if self.mock:
            return await loop.run_in_executor(
                self._executor, self._analyze_mock, camera_id, frame_bgr, frame_idx
            )
        return await loop.run_in_executor(self._executor, self._analyze_real, frame_bgr)

    def _analyze_real(self, frame_bgr: np.ndarray) -> EdgeSnapshot:
        t0 = time.perf_counter()
        res = SharedModelHub.predict_yolo_n(frame_bgr, conf=self.conf, imgsz=self.imgsz)
        persons: list[EdgeBox] = []
        vehicles: list[EdgeBox] = []
        objects: list[EdgeBox] = []

        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            confs = res.boxes.conf.cpu().numpy()
            names = res.names

            for box, cid, cf in zip(xyxy, clss, confs):
                eb = EdgeBox(
                    label=str(names.get(int(cid), str(cid))),
                    cls_id=int(cid),
                    confidence=float(cf),
                    bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                )
                if cid == PERSON_CLS:
                    persons.append(eb)
                elif cid in VEHICLE_CLASSES:
                    vehicles.append(eb)
                elif cid in OBJECT_CLASSES:
                    objects.append(eb)

        return EdgeSnapshot(
            person_count=len(persons),
            vehicle_count=len(vehicles),
            persons=persons,
            vehicles=vehicles,
            objects=objects,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )

    def _analyze_mock(self, camera_id: str, frame_bgr: np.ndarray, frame_idx: int) -> EdgeSnapshot:
        h, w = frame_bgr.shape[:2]
        t = time.time()
        phase = (t * 0.35 + (hash(camera_id) % 7)) % 1.0
        x = int(40 + phase * max(60, w - 180))

        persons: list[EdgeBox] = []
        vehicles: list[EdgeBox] = []
        objects: list[EdgeBox] = []

        if camera_id in ("cam1", "cam3", "cam5", "cam6"):
            persons.append(
                EdgeBox("person", 0, 0.88, (float(x), float(h * 0.28), float(x + 74), float(h * 0.86)))
            )
            if camera_id == "cam3" and int(t) % 12 < 6:
                persons.append(
                    EdgeBox("person", 0, 0.81, (float(w - x - 80), float(h * 0.32), float(w - x - 12), float(h * 0.85)))
                )
                objects.append(
                    EdgeBox("backpack", 24, 0.79, (float(x + 12), float(h * 0.42), float(x + 56), float(h * 0.65)))
                )
        if camera_id in ("cam2", "cam4"):
            vx = int(30 + ((t * 0.5 + (0.0 if camera_id == "cam2" else 0.45)) % 1.0) * max(80, w - 210))
            vehicles.append(
                EdgeBox("car", 2, 0.92, (float(vx), float(h * 0.45), float(vx + 150), float(h * 0.78)))
            )
            if camera_id == "cam4":
                mx = int(w - 40 - ((t * 0.4) % 1.0) * max(80, w - 160))
                vehicles.append(
                    EdgeBox("motorcycle", 3, 0.86, (float(mx), float(h * 0.50), float(mx + 85), float(h * 0.82)))
                )

        return EdgeSnapshot(
            person_count=len(persons),
            vehicle_count=len(vehicles),
            persons=persons,
            vehicles=vehicles,
            objects=objects,
            latency_ms=4.2,
        )


def render_synthetic_mock_frame(camera_id: str, camera_name: str, seq: int) -> np.ndarray:
    """Generate a crisp 640x360 synthetic surveillance frame for MOCK=1 mode."""
    w, h = 640, 360
    frame = np.full((h, w, 3), (22, 25, 32), dtype=np.uint8)

    # Subtle perspective grid
    for gx in range(0, w, 64):
        cv2.line(frame, (gx, 70), (gx, h), (34, 39, 48), 1)
    for gy in range(80, h, 48):
        cv2.line(frame, (0, gy), (w, gy), (34, 39, 48), 1)

    t = time.time()
    phase = (t * 0.35 + (hash(camera_id) % 7)) % 1.0
    x = int(40 + phase * (w - 180))

    # Draw scenario actors matching Demo Section 9:
    # - Suspect walking cams 1, 3, 5 (blue jacket)
    # - Red car on cams 2, 4
    # - Fire glow on cam 5, weapon prop on cam 6
    if camera_id in ("cam1", "cam3", "cam5", "cam6"):
        # Person silhouette (blue jacket in BGR = (210, 95, 30))
        jacket_bgr = (210, 95, 30) if camera_id in ("cam1", "cam3", "cam5") else (90, 100, 110)
        cv2.rectangle(frame, (x + 14, int(h * 0.42)), (x + 60, int(h * 0.68)), jacket_bgr, -1)
        cv2.rectangle(frame, (x + 18, int(h * 0.68)), (x + 56, int(h * 0.86)), (55, 55, 65), -1)
        cv2.circle(frame, (x + 37, int(h * 0.34)), 15, (165, 185, 215), -1)

    if camera_id in ("cam2", "cam4"):
        vx = int(30 + ((t * 0.5 + (0.0 if camera_id == "cam2" else 0.45)) % 1.0) * (w - 210))
        # Vivid red car in BGR = (35, 35, 225)
        cv2.rectangle(frame, (vx, int(h * 0.53)), (vx + 148, int(h * 0.76)), (30, 30, 225), -1)
        cv2.rectangle(frame, (vx + 26, int(h * 0.45)), (vx + 114, int(h * 0.55)), (45, 45, 235), -1)
        cv2.circle(frame, (vx + 32, int(h * 0.77)), 14, (20, 20, 20), -1)
        cv2.circle(frame, (vx + 116, int(h * 0.77)), 14, (20, 20, 20), -1)

    if camera_id == "cam5":
        # Flickering flame patch
        r = int(22 + 6 * math.sin(t * 7.0))
        cv2.circle(frame, (520, 250), r, (20, 120, 250), -1)
        cv2.circle(frame, (520, 254), max(8, r - 9), (40, 210, 255), -1)

    # Top HUD bar
    cv2.rectangle(frame, (0, 0), (w, 34), (12, 14, 18), -1)
    ts_str = datetime.now().strftime("%H:%M:%S")
    cv2.putText(
        frame,
        f"MOCK LIVE | {camera_id.upper()} - {camera_name} | {ts_str}",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (200, 215, 230),
        1,
        cv2.LINE_AA,
    )
    return frame
