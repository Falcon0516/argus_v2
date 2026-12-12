"""Shared Pydantic schemas used across all Argus components."""
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum


class SeverityLevel(str, Enum):
    NONE     = "none"
    LOW      = "low"
    MEDIUM   = "medium"
    HIGH     = "high"
    CRITICAL = "critical"


class DetectionResult(BaseModel):
    cam_id:      str
    frame_no:    int
    timestamp:   float
    frame_b64:   Optional[str] = None   # only filled when evidence needed


class YOLODetection(BaseModel):
    class_name:  str
    confidence:  float
    bbox:        List[float]            # [x1, y1, x2, y2]


class PlateDetection(BaseModel):
    text:         str
    confidence:   float
    bbox:         List[float]
    watchlist_hit: bool = False


class FaceDetection(BaseModel):
    bbox:         List[float]
    det_score:    float
    embedding:    Optional[List[float]] = None   # 512-dim InsightFace embedding


class EventRecord(BaseModel):
    id:              Optional[int]  = None
    timestamp:       datetime       = Field(default_factory=datetime.utcnow)
    cam_id:          str
    frame_no:        int
    severity:        SeverityLevel
    event_type:      str
    description:     str
    plate_text:      Optional[str]  = None
    face_count:      int            = 0
    violence_score:  float          = 0.0
    crowd_count:     int            = 0
    models_skipped:  List[str]      = []
    vlm_raw:         Optional[str]  = None
    evidence_hash:   Optional[str]  = None
    locked:          bool           = False


class InvestigationBrief(BaseModel):
    subject_type:      str             = "unknown"
    description:       str
    vehicle_color:     Optional[str]   = None
    vehicle_type:      Optional[str]   = None
    clothing:          Optional[str]   = None
    location_last_seen: str            = "unknown"
    time_last_seen:    Optional[str]   = None
    plate_number:      Optional[str]   = None
    priority:          SeverityLevel   = SeverityLevel.MEDIUM
