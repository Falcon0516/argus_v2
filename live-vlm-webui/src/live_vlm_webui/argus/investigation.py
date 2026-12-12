"""Police Investigation Engine: Visual ReID Search and Natural Language Intelligence Querying."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

from .storage.db import SurveillanceDB
from .storage.media import MediaManager
from .tracker_cross_cam import CrossCameraTracker

log = logging.getLogger("argus.investigation")


class InvestigationEngine:
    """Provides natural language question answering and visual image search for police officers."""

    def __init__(
        self,
        db: SurveillanceDB | None = None,
        tracker: CrossCameraTracker | None = None,
        media_manager: MediaManager | None = None,
        api_key: str | None = None,
        model: str | None = None,
        vision_model: str | None = None,
        base_url: str | None = None,
    ):
        self.db = db or SurveillanceDB()
        self.media = media_manager or MediaManager()
        self.tracker = tracker or CrossCameraTracker(db=self.db, media_manager=self.media)

        self.api_key = (
            api_key or os.environ.get("GROQ_API_KEY_INVESTIGATOR") or os.environ.get("GROQ_API_KEY")
        )
        self.model = model or os.environ.get("GROQ_INVESTIGATOR_MODEL", "openai/gpt-oss-120b")
        self.vision_model = vision_model or os.environ.get(
            "GROQ_INVESTIGATOR_VISION_MODEL", "qwen/qwen3.8-27b"
        )
        self.base_url = base_url or os.environ.get(
            "GROQ_API_BASE", "https://api.groq.com/openai/v1"
        )

        self.client = None
        if self.api_key:
            try:
                self.client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=15.0)
            except Exception as e:
                log.warning(f"Could not initialize Groq client for investigation engine: {e}")

    # -------------------------------------------------------------------------
    # Natural Language Query & Summarization
    # -------------------------------------------------------------------------
    def query_natural_language(self, question: str) -> dict[str, Any]:
        """Convert natural language questions into database queries and synthesize police briefing reports."""
        if not question or not question.strip():
            return {"answer": "Please provide a search inquiry or question.", "events": []}

        filters = self._extract_query_filters(question)
        keywords = filters.get("keywords") or filters.get("query_text") or ""
        severity = filters.get("severity")

        # Execute search on database using full-text search
        events = []
        if keywords:
            events = self.db.search_events(query_text=keywords, severity=severity, limit=30)
            if not events and " " in keywords:
                # Fallback to OR query for multi-word queries (e.g. red OR car)
                or_query = " OR ".join(w for w in keywords.split() if len(w) > 2)
                if or_query:
                    events = self.db.search_events(query_text=or_query, severity=severity, limit=30)

        # If general summary requested or no specific keyword match, retrieve recent records
        if not events and (
            not keywords or "summar" in question.lower() or "what happened" in question.lower()
        ):
            events = self.db.search_events(query_text=None, severity=severity, limit=30)

        # Synthesize final answer using Groq LLM
        summary = self._synthesize_briefing(question, events)
        return {
            "query": question,
            "filters": filters,
            "total_matches": len(events),
            "answer": summary,
            "events": events,
        }

    def _extract_query_filters(self, question: str) -> dict[str, Any]:
        """Use LLM to extract keywords, time range, and severity from the inquiry."""
        if not self.client:
            # Fallback simple keyword extraction
            words = [
                w
                for w in question.lower().split()
                if len(w) > 3
                and w
                not in (
                    "were",
                    "there",
                    "what",
                    "where",
                    "happened",
                    "interval",
                    "summarise",
                    "summarize",
                )
            ]
            return {"keywords": " ".join(words[:3]), "severity": None}

        prompt = (
            "You are a police database query assistant. Given an officer inquiry, extract search filters as JSON:\n"
            "{\n"
            "  \"keywords\": \"core object or behavior keywords ONLY, excluding time/date words (e.g. 'red car', 'fire', 'pistol', 'accident')\",\n"
            '  "severity": "critical, warning, info, or null"\n'
            "}\n"
            'If the inquiry is asking for a general summary of an interval (e.g. \'what happened between 10pm and 11pm?\'), set "keywords": "".\n'
            "Output ONLY valid JSON.\n\n"
            f'Inquiry: "{question}"'
        )

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
                temperature=0.0,
            )
            raw = resp.choices[0].message.content or "{}"
            raw = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", raw.strip(), flags=re.MULTILINE)
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                return json.loads(m.group(0))
        except Exception as e:
            log.debug(f"Filter extraction failed: {e}")

        return {"keywords": question.strip(), "severity": None}

    def _synthesize_briefing(self, question: str, events: list[dict[str, Any]]) -> str:
        """Synthesize an official police investigation report answering the officer's question."""
        if not events:
            return f"No matching surveillance events or sightings were found in the database for the query: '{question}'."

        if not self.client:
            lines = [f"Found {len(events)} matching surveillance incident(s):"]
            for ev in events[:5]:
                lines.append(
                    f"• [{ev.get('timestamp')}] Cam {ev.get('camera_id')}: {ev.get('nlp_summary')}"
                )
            return "\n".join(lines)

        events_context = []
        for ev in events[:12]:
            events_context.append(
                f"- Time: {ev.get('timestamp')} | Camera: {ev.get('camera_id')} | Threat: {ev.get('severity')} | Summary: {ev.get('nlp_summary')} | Attributes: {ev.get('attributes')}"
            )
        context_str = "\n".join(events_context)

        prompt = (
            f"You are an AI police intelligence analyst assisting an investigating officer. "
            f"Answer the officer's question accurately and objectively using ONLY the retrieved surveillance records below.\n\n"
            f'Officer\'s Question: "{question}"\n\n'
            f"Retrieved Surveillance Records:\n{context_str}\n\n"
            f"Provide a clear, professional intelligence briefing with key timestamps, camera IDs, confidence scores, and findings."
        )

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=600,
                temperature=0.0,
            )
            answer = resp.choices[0].message.content or ""
            if answer.strip():
                return answer.strip()
        except Exception as e:
            log.debug(f"Briefing synthesis failed: {e}")

        return f"Retrieved {len(events)} records matching your query."

    # -------------------------------------------------------------------------
    # Visual Image Search (Police Image Upload)
    # -------------------------------------------------------------------------
    def search_by_image(
        self,
        image_input: np.ndarray | bytes | str,
        entity_type: str | None = None,
        top_k: int = 10,
    ) -> dict[str, Any]:
        """Search the surveillance database using an uploaded image of a person, vehicle, or object."""
        frame = self._load_image(image_input)
        if frame is None or frame.size == 0:
            return {"error": "Invalid or unreadable image uploaded", "matches": []}

        # 1. Analyze image with Groq Vision if available
        vlm_description = self._describe_image(frame)

        # 2. Extract spatial ReID color signature
        sig = self.tracker.extract_visual_signature(frame, bbox=None)
        if not sig:
            return {"error": "Could not extract visual signature from image", "matches": []}

        # 3. Match against known entities in database
        matched_entities = self.db.find_matching_entities(
            sig, entity_type=entity_type, threshold=0.65, limit=top_k
        )

        results = []
        for ent, sim in matched_entities:
            sightings = self.db.get_entity_sightings(ent["entity_id"])
            results.append(
                {
                    "entity_id": ent["entity_id"],
                    "label": ent["label"],
                    "entity_type": ent["entity_type"],
                    "is_suspect": bool(ent.get("is_suspect")),
                    "similarity": round(sim, 3),
                    "first_seen": ent["first_seen"],
                    "last_seen": ent["last_seen"],
                    "last_camera_id": ent["last_camera_id"],
                    "attributes": ent.get("attributes", {}),
                    "sightings_timeline": sightings,
                }
            )

        return {
            "vlm_analysis": vlm_description,
            "total_matches": len(results),
            "matches": results,
        }

    def _describe_image(self, frame: np.ndarray) -> str:
        """Call Groq Vision model to describe the uploaded image query."""
        if not self.client:
            return "Visual query processed."

        try:
            _, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            b64_str = base64.b64encode(buffer).decode("utf-8")

            resp = self.client.chat.completions.create(
                model=self.vision_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Describe the primary person, vehicle, or object in this surveillance query photo in 1-2 sentences (color, clothing/model, key features).",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64_str}"},
                            },
                        ],
                    }
                ],
                max_tokens=150,
            )
            return resp.choices[0].message.content or "Query image analyzed."
        except Exception as e:
            log.debug(f"Groq Vision query description failed: {e}")
            return "Visual query processed."

    @staticmethod
    def _load_image(img_input: np.ndarray | bytes | str) -> np.ndarray | None:
        """Convert input to BGR numpy ndarray."""
        if isinstance(img_input, np.ndarray):
            return img_input
        if isinstance(img_input, bytes):
            nparr = np.frombuffer(img_input, np.uint8)
            return cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if isinstance(img_input, str):
            return cv2.imread(img_input)
        return None
