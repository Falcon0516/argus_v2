"""FastAPI application — Argus API server."""
import os
import time
import logging

from fastapi import FastAPI, WebSocket, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
from typing import Optional

from argus import config
from argus.mac.api.whatsapp import whatsapp_router
from argus.mac.api.dashboard_ws import dashboard_ws_endpoint, presentation_ws_endpoint

logger = logging.getLogger(__name__)

_start_time = time.time()

app = FastAPI(title="Project Argus", version="0.2.0",
              description="AI-Powered Surveillance Investigation Platform")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount evidence directory for Twilio media serving
os.makedirs(config.EVIDENCE_DIR, exist_ok=True)
app.mount("/evidence", StaticFiles(directory=config.EVIDENCE_DIR), name="evidence")

# Mount plate evidence images directory
plate_evidence_dir = os.path.join(config.EVIDENCE_DIR, "plates")
os.makedirs(plate_evidence_dir, exist_ok=True)
app.mount("/evidence/plates", StaticFiles(directory=plate_evidence_dir), name="plate_evidence")

# Include WhatsApp webhook router
app.include_router(whatsapp_router)

@app.on_event("startup")
async def startup_event():
    from argus.mac.event_tracker.tracker import get_tracker
    tracker = get_tracker()
    await tracker.start()
    logger.info("FastAPI backend initialized EventTracker database connection")

@app.on_event("shutdown")
async def shutdown_event():
    from argus.mac.event_tracker.tracker import get_tracker
    tracker = get_tracker()
    await tracker.close()
    logger.info("FastAPI backend closed EventTracker database connection")

# ─── Routes ──────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "cameras": len(config.CAMERAS),
        "uptime": round(time.time() - _start_time, 1),
        "watchlist_plates": len(config.WATCHLIST_PLATES),
    }


@app.get("/events")
async def get_events():
    from argus.mac.event_tracker.tracker import get_tracker
    tracker = get_tracker()
    data = await tracker.get_dashboard_data()
    return data


@app.websocket("/ws/events")
async def ws_events(websocket: WebSocket):
    await dashboard_ws_endpoint(websocket)


@app.websocket("/ws/presentation")
async def ws_presentation(websocket: WebSocket):
    await presentation_ws_endpoint(websocket)


class InvestigationRequest(BaseModel):
    message: str
    sender: str = "whatsapp:+910000000000"


@app.post("/investigation/start")
async def start_investigation_api(req: InvestigationRequest):
    from argus.mac.master_agent.investigation import start_investigation
    brief = await start_investigation(req.message, req.sender)
    return {"status": "started", "brief": brief.model_dump(mode="json")}


# ─── Faces ─────────────────────────────────────────────────────────────────

@app.get("/faces", response_class=HTMLResponse)
async def face_evidence_page():
    with open("argus/dashboard/faces.html", "r") as f:
        return f.read()


@app.get("/api/faces/stats")
async def get_face_stats():
    from argus.mac.event_tracker.tracker import get_tracker
    tracker = get_tracker()
    if hasattr(tracker.storage, 'face_storage'):
        return await tracker.storage.face_storage.get_face_stats()
    return {}


@app.get("/api/faces")
async def get_faces(limit: int = 50, offset: int = 0, cam: Optional[str] = None):
    from argus.mac.event_tracker.tracker import get_tracker
    tracker = get_tracker()
    if hasattr(tracker.storage, 'face_storage'):
        faces = await tracker.storage.face_storage.get_recent_faces(limit, offset, cam_filter=cam)
        return {"faces": faces}
    return {"faces": []}


@app.get("/api/faces/search")
async def search_faces(q: str = Query(..., min_length=1), limit: int = 50):
    from argus.mac.event_tracker.tracker import get_tracker
    tracker = get_tracker()
    if hasattr(tracker.storage, 'face_storage'):
        faces = await tracker.storage.face_storage.search_faces(q, limit)
        return {"faces": faces}
    return {"faces": []}


# ─── Suspects ──────────────────────────────────────────────────────────────

class SuspectAdd(BaseModel):
    evidence_type: str  # 'plate' or 'face'
    evidence_id: int
    identifier: str
    reason: str


@app.post("/api/suspects")
async def add_suspect(req: SuspectAdd):
    from argus.mac.event_tracker.tracker import get_tracker
    tracker = get_tracker()
    
    cursor = await tracker.storage._db.execute(
        "INSERT INTO suspects (evidence_type, evidence_id, identifier, reason) VALUES (?, ?, ?, ?)",
        (req.evidence_type, req.evidence_id, req.identifier, req.reason)
    )
    await tracker.storage._db.commit()
    
    # Also add to watchlist if it's a plate for backwards compatibility
    if req.evidence_type == "plate":
        config.WATCHLIST_PLATES.add(req.identifier.upper().strip())
        
    return {"status": "success", "id": cursor.lastrowid}


@app.get("/api/suspects")
async def get_suspects():
    from argus.mac.event_tracker.tracker import get_tracker
    tracker = get_tracker()
    
    cursor = await tracker.storage._db.execute("SELECT * FROM suspects ORDER BY id DESC")
    rows = await cursor.fetchall()
    
    suspects = []
    for row in rows:
        d = dict(row)
        # Fetch associated evidence to pass back to the frontend for FIR PDF generation
        if d['evidence_type'] == 'plate' and hasattr(tracker.storage, 'plate_storage'):
            d['evidence'] = await tracker.storage.plate_storage.get_plate_by_id(d['evidence_id'])
        elif d['evidence_type'] == 'face' and hasattr(tracker.storage, 'face_storage'):
            d['evidence'] = await tracker.storage.face_storage.get_face_by_id(d['evidence_id'])
        suspects.append(d)
        
    return {"suspects": suspects}


# ─── Watchlist (Legacy) ────────────────────────────────────────────────────

@app.get("/watchlist/plates")
async def get_watchlist():
    return {"plates": sorted(config.WATCHLIST_PLATES)}


class PlateAdd(BaseModel):
    plate: str


@app.post("/watchlist/plates")
async def add_plate(req: PlateAdd):
    plate = req.plate.upper().strip()
    config.WATCHLIST_PLATES.add(plate)
    try:
        from argus.mac.event_tracker.tracker import get_tracker
        tracker = get_tracker()
        await tracker.add_watchlist_plate(plate, "api")
    except Exception:
        pass
    return {"status": "added", "plate": plate}


# ─── Plate Evidence API ─────────────────────────────────────────────────────

@app.get("/api/plates")
async def get_plates(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    cam: Optional[str] = Query(None),
    date_from: Optional[str] = Query(None),
    date_to: Optional[str] = Query(None),
):
    """Get paginated plate evidence records."""
    try:
        from argus.mac.event_tracker.tracker import get_tracker
        tracker = get_tracker()
        if hasattr(tracker.storage, 'plate_storage'):
            records = await tracker.storage.plate_storage.get_recent_plates(
                limit=limit, offset=offset,
                cam_filter=cam, date_from=date_from, date_to=date_to,
            )
            return {"plates": records, "count": len(records), "offset": offset}
    except Exception as e:
        logger.error(f"Failed to get plates: {e}")
    return {"plates": [], "count": 0, "offset": 0}


@app.get("/api/plates/stats")
async def get_plate_stats():
    """Get plate detection statistics."""
    try:
        from argus.mac.event_tracker.tracker import get_tracker
        tracker = get_tracker()
        if hasattr(tracker.storage, 'plate_storage'):
            stats = await tracker.storage.plate_storage.get_plate_stats()
            return stats
    except Exception as e:
        logger.error(f"Failed to get plate stats: {e}")
    return {"total": 0, "today": 0, "unique_plates": 0}


@app.get("/api/plates/search")
async def search_plates(q: str = Query("", min_length=1)):
    """Search plates by partial text match."""
    try:
        from argus.mac.event_tracker.tracker import get_tracker
        tracker = get_tracker()
        if hasattr(tracker.storage, 'plate_storage'):
            records = await tracker.storage.plate_storage.search_plates(q)
            return {"plates": records, "count": len(records), "query": q}
    except Exception as e:
        logger.error(f"Failed to search plates: {e}")
    return {"plates": [], "count": 0, "query": q}


@app.get("/api/plates/{plate_id}")
async def get_plate_detail(plate_id: int):
    """Get a single plate evidence record."""
    try:
        from argus.mac.event_tracker.tracker import get_tracker
        tracker = get_tracker()
        if hasattr(tracker.storage, 'plate_storage'):
            record = await tracker.storage.plate_storage.get_plate_by_id(plate_id)
            if record:
                return record
    except Exception as e:
        logger.error(f"Failed to get plate {plate_id}: {e}")
    return {"error": "not found"}


# ─── Dashboard pages ─────────────────────────────────────────────────────────

DASHBOARD_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "dashboard")


@app.get("/", response_class=HTMLResponse)
async def dashboard_page():
    html_path = os.path.join(DASHBOARD_DIR, "argus_dashboard.html")
    if os.path.exists(html_path):
        return FileResponse(html_path, media_type="text/html")
    return HTMLResponse(content="<h1>Project Argus</h1><p>Dashboard not found. Check /health</p>")

@app.get("/presentation", response_class=HTMLResponse)
async def presentation_page():
    html_path = os.path.join(DASHBOARD_DIR, "presentation.html")
    if os.path.exists(html_path):
        return FileResponse(html_path, media_type="text/html")
    return HTMLResponse(content="<h1>Project Argus</h1><p>Presentation Dashboard not found.</p>")

@app.get("/analysis", response_class=HTMLResponse)
async def analysis_page():
    """Camera Analysis deep-dive page."""
    html_path = os.path.join(DASHBOARD_DIR, "analysis.html")
    if os.path.exists(html_path):
        return FileResponse(html_path, media_type="text/html")
    return HTMLResponse(content="<h1>Project Argus</h1><p>Analysis page not found.</p>")

@app.get("/plates", response_class=HTMLResponse)
async def plates_page():
    """License Plate Evidence Gallery page."""
    html_path = os.path.join(DASHBOARD_DIR, "plates.html")
    if os.path.exists(html_path):
        return FileResponse(html_path, media_type="text/html")
    return HTMLResponse(content="<h1>Project Argus</h1><p>Plates gallery not found.</p>")

