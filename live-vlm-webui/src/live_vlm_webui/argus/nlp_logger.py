"""NLP Event Logger: transforms detection reports into legal/tactical narratives via Groq LLM."""

from __future__ import annotations

import logging
import os
import queue
import threading
from datetime import datetime
from typing import Any

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

from .storage.cache import CacheManager
from .storage.db import SurveillanceDB
from .storage.media import MediaManager

log = logging.getLogger("argus.nlp_logger")


class NLPLogger:
    """Asynchronous NLP logger that enriches surveillance alerts using Groq and writes to SQLite/Redis."""

    def __init__(
        self,
        db: SurveillanceDB | None = None,
        media_manager: MediaManager | None = None,
        cache_manager: CacheManager | None = None,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
    ):
        self.db = db or SurveillanceDB()
        self.media = media_manager or MediaManager()
        self.cache = cache_manager or CacheManager()

        self.api_key = (
            api_key or os.environ.get("GROQ_API_KEY_INVESTIGATOR") or os.environ.get("GROQ_API_KEY")
        )
        self.model = model or os.environ.get("GROQ_INVESTIGATOR_MODEL", "openai/gpt-oss-120b")
        self.base_url = base_url or os.environ.get(
            "GROQ_API_BASE", "https://api.groq.com/openai/v1"
        )

        self.client = None
        if self.api_key:
            try:
                self.client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=12.0)
            except Exception as e:
                log.warning(f"Could not initialize Groq client for NLP logger: {e}")

        # Async background worker queue
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=500)
        self._stop_event = threading.Event()
        self._worker_thread = threading.Thread(target=self._process_queue, daemon=True)
        self._worker_thread.start()
        log.info(f"NLPLogger running (Model: {self.model})")

    def assess_fire_metrics(
        self,
        bbox: tuple[float, float, float, float] | list[float] | None,
        frame_shape: tuple[int, ...] | None,
        label: str,
        confidence: float,
    ) -> dict[str, Any]:
        """Calculate fire/smoke coverage area percentage and threat level."""
        if not bbox or not frame_shape or len(frame_shape) < 2:
            return {"fire_intensity": "UNKNOWN", "frame_coverage_pct": 0.0}

        h, w = frame_shape[:2]
        total_pixels = h * w
        x1, y1, x2, y2 = bbox
        box_area = max(0.0, (x2 - x1)) * max(0.0, (y2 - y1))
        coverage_pct = round((box_area / total_pixels) * 100.0, 2)

        if coverage_pct > 25.0:
            intensity = "CRITICAL_CATASTROPHIC"
        elif coverage_pct > 10.0:
            intensity = "HIGH"
        elif coverage_pct > 3.0:
            intensity = "MODERATE"
        else:
            intensity = "LOW"

        return {
            "fire_intensity": intensity,
            "frame_coverage_pct": coverage_pct,
            "flame_confidence": round(confidence, 3),
        }

    def log_event_async(
        self,
        camera_id: str,
        model: str,
        label: str,
        severity: str,
        confidence: float,
        scene_description: str = "",
        bbox: tuple[float, float, float, float] | list[float] | None = None,
        frame: np.ndarray | None = None,
        attributes: dict[str, Any] | None = None,
    ):
        """Enqueue an event for asynchronous NLP enrichment, crop archiving, and DB storage."""
        attrs = dict(attributes or {})

        # Compute fire intensity if fire or smoke
        if (
            "fire" in model.lower() or "fire" in label.lower() or "smoke" in label.lower()
        ) and frame is not None:
            fire_metrics = self.assess_fire_metrics(bbox, frame.shape, label, confidence)
            attrs.update(fire_metrics)

        # Crop thumbnail image
        crop_path = None
        if frame is not None:
            prefix = label.lower().replace(" ", "_")
            crop_path = self.media.save_crop(frame, bbox, prefix=prefix)
            if crop_path:
                attrs["crop_path"] = crop_path

        item = {
            "camera_id": camera_id,
            "model": model,
            "label": label,
            "severity": severity,
            "confidence": confidence,
            "scene_description": scene_description,
            "bbox": bbox,
            "crop_path": crop_path,
            "attributes": attrs,
            "timestamp": datetime.now().isoformat(),
        }

        try:
            self._queue.put_nowait(item)
        except queue.Full:
            log.warning("NLP logger queue full; dropping event to protect real-time pipeline")

    def _generate_narrative(self, item: dict[str, Any]) -> str:
        """Call Groq LLM to synthesize a professional tactical incident summary."""
        if not self.client:
            return self._fallback_narrative(item)

        prompt = (
            f"You are an AI police dispatcher and tactical surveillance logger. "
            f"Write a single concise, objective, legal-grade sentence summarizing this security event for an incident log.\n"
            f"Camera ID: {item['camera_id']}\n"
            f"Model: {item['model']}\n"
            f"Object/Behavior: {item['label']} (Confidence: {item['confidence']:.2f})\n"
            f"Threat Level: {item['severity'].upper()}\n"
            f"Scene Context: {item.get('scene_description') or 'Routine surveillance'}\n"
            f"Attributes: {item.get('attributes')}\n"
            f"Output ONLY the single summary sentence."
        )

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
                temperature=0.0,
            )
            narrative = resp.choices[0].message.content or ""
            narrative = narrative.strip().replace("\n", " ")
            if narrative:
                return narrative
        except Exception as e:
            log.debug(f"Groq narrative generation failed: {e}")

        return self._fallback_narrative(item)

    def _fallback_narrative(self, item: dict[str, Any]) -> str:
        """Deterministic tactical narrative template when LLM is unavailable."""
        cam = item["camera_id"]
        label = item["label"]
        conf = int(item["confidence"] * 100)
        sev = item["severity"].upper()
        attrs = item.get("attributes", {})

        extra = []
        if "fire_intensity" in attrs:
            extra.append(f"Fire Intensity: {attrs['fire_intensity']}")
        if "plate" in attrs:
            extra.append(f"Plate: {attrs['plate']}")
        if "speed_kmh" in attrs:
            extra.append(f"Speed: {attrs['speed_kmh']} km/h")

        extra_str = f" ({', '.join(extra)})" if extra else ""
        return (
            f"[{sev}] Alert on Camera {cam}: {label} detected with {conf}% confidence{extra_str}. "
            f"Scene context: {item.get('scene_description') or 'Active area'}"
        )

    def _process_queue(self):
        """Worker thread loop to process queued alerts."""
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                narrative = self._generate_narrative(item)
                item["attributes"]["nlp_summary"] = narrative

                # Insert event into SQLite
                event_id = self.db.insert_event(
                    camera_id=item["camera_id"],
                    model=item["model"],
                    label=item["label"],
                    severity=item["severity"],
                    confidence=item["confidence"],
                    scene_description=item.get("scene_description", ""),
                    nlp_summary=narrative,
                    attributes=item.get("attributes"),
                    timestamp=item["timestamp"],
                )

                # Insert raw detection
                self.db.insert_detection(
                    camera_id=item["camera_id"],
                    model=item["model"],
                    label=item["label"],
                    confidence=item["confidence"],
                    bbox=item.get("bbox"),
                    crop_path=item.get("crop_path"),
                    attributes=item.get("attributes"),
                    event_id=event_id,
                    timestamp=item["timestamp"],
                )

                # Publish event to Redis
                pub_payload = {
                    "event_id": event_id,
                    "timestamp": item["timestamp"],
                    "camera_id": item["camera_id"],
                    "model": item["model"],
                    "label": item["label"],
                    "severity": item["severity"],
                    "confidence": item["confidence"],
                    "nlp_summary": narrative,
                    "crop_path": item.get("crop_path"),
                }
                self.cache.publish("argus:events", pub_payload)
                self.cache.set(f"argus:latest_event:{item['camera_id']}", pub_payload, ttl_s=600)
                log.info(
                    f"LOGGED EVENT #{event_id} [{item['severity'].upper()}] {item['label']} on {item['camera_id']}"
                )

            except Exception as e:
                log.error(f"Error saving NLP log entry: {e}", exc_info=True)
            finally:
                self._queue.task_done()

    def shutdown(self):
        """Cleanly stop worker thread."""
        self._stop_event.set()
        if self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
