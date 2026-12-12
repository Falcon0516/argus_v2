"""CameraState TypedDict — the state schema for the LangGraph camera agent pipeline."""
from typing import TypedDict, List, Dict, Any, Optional


class CameraState(TypedDict):
    cam_id: str
    frame_ts: float
    frame_b64: str                    # base64 JPEG
    frame_no: int
    vlm_description: str
    vlm_keywords: List[str]           # extracted suspicious keywords
    yolo_detections: List[dict]
    plates_detected: List[dict]
    faces_detected: List[dict]
    violence_score: float
    mob_score: float
    crowd_count: int
    threat_level: str                 # "none"|"low"|"medium"|"high"|"critical"
    threat_reasons: List[str]
    active_tracks: Dict[str, Any]
    events_to_log: List[dict]
    models_skipped: List[str]
    investigation_active: bool
    investigation_brief: Optional[dict]
    custom_prompt: Optional[str]
    vlm_service: Optional[Any]
    rtsp_url: Optional[str]
