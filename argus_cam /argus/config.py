"""Central configuration for all Argus components."""
import os

# ─── Network ─────────────────────────────────────────────────────────────────
MAC_IP   = os.getenv("MAC_IP",  "192.168.1.100")
WIN1_IP  = os.getenv("WIN1_IP", "127.0.0.1")
WIN2_IP  = os.getenv("WIN2_IP", "127.0.0.1")
WIN3_IP  = os.getenv("WIN3_IP", "127.0.0.1")

WIN1_URL = f"http://{WIN1_IP}:8001"
WIN2_URL = f"http://{WIN2_IP}:8002"
WIN3_URL = f"http://{WIN3_IP}:8003"

# ─── Local Inference Mode ─────────────────────────────────────────────────────
# When true, uses cloud APIs + local models instead of remote Windows workers
LOCAL_INFERENCE = os.getenv("LOCAL_INFERENCE", "true").lower() == "true"

# ─── LLM / VLM ────────────────────────────────────────────────────────────────
GROQ_API_KEY    = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL      = "llama-3.3-70b-versatile"
VLM_API_BASE    = os.getenv("VLM_API_BASE", "https://api.groq.com/openai/v1")
VLM_MODEL       = os.getenv("VLM_MODEL",    "meta-llama/llama-4-scout-17b-16e-instruct")
VLM_API_KEY     = os.getenv("VLM_API_KEY",  os.getenv("GROQ_API_KEY", ""))

# ─── Free Cloud Inference API Keys ────────────────────────────────────────────
ROBOFLOW_API_KEY      = os.getenv("ROBOFLOW_API_KEY", "")
ROBOFLOW_MODEL_ID     = os.getenv("ROBOFLOW_MODEL_ID", "coco/22")  # Pre-trained COCO YOLOv8
PLATE_RECOGNIZER_TOKEN = os.getenv("PLATE_RECOGNIZER_TOKEN", "")
GEMINI_API_KEY        = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL          = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

# ─── Twilio WhatsApp Sandbox ──────────────────────────────────────────────────
TWILIO_ACCOUNT_SID    = os.getenv("TWILIO_ACCOUNT_SID",    "")
TWILIO_AUTH_TOKEN     = os.getenv("TWILIO_AUTH_TOKEN",     "")
TWILIO_WHATSAPP_FROM  = os.getenv("TWILIO_WHATSAPP_FROM",  "whatsapp:+14155238886")  # Twilio sandbox number
# Comma-separated list of officer WhatsApp numbers in E.164 with prefix
OFFICER_WHATSAPP_NUMBERS = [n.strip() for n in os.getenv("OFFICER_WHATSAPP_NUMBERS", "").split(",") if n.strip()]

WHATSAPP_VERIFY_TOKEN = os.getenv("WHATSAPP_VERIFY_TOKEN", "argus_verify_token")

# ─── Public URL (ngrok) ──────────────────────────────────────────────────────
ARGUS_PUBLIC_URL = os.getenv("ARGUS_PUBLIC_URL", "http://localhost:8090")
# Set this to your ngrok public URL so Twilio can fetch evidence media files.
# Example: ARGUS_PUBLIC_URL=https://abc123.ngrok.io python argus/mac/start_argus.py

# ─── Groq Whisper ─────────────────────────────────────────────────────────────
GROQ_WHISPER_MODEL = "whisper-large-v3"
# Used for transcribing voice notes sent by officers via WhatsApp

# ─── Redis ────────────────────────────────────────────────────────────────────
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))

# ─── NATS ─────────────────────────────────────────────────────────────────────
NATS_URL = os.getenv("NATS_URL", "nats://localhost:4222")

# ─── Inference ────────────────────────────────────────────────────────────────
INFERENCE_TIMEOUT_S  = 0.4   # 400ms max wait per Windows model call
FRAME_PROCESS_EVERY  = 15    # Process every N frames from RTSP
VLM_PROMPT_ARGUS = (
    "You are a surveillance AI. Describe this scene for law enforcement. "
    "List: people count, clothing, vehicles with colors, any suspicious activity, "
    "weapons, fire, or unusual behavior. Be factual and concise."
)

# ─── Threat thresholds ────────────────────────────────────────────────────────
MOB_THRESHOLD       = 10
VIOLENCE_THRESHOLD  = 0.72
FACE_SIM_THRESHOLD  = 0.85   # cosine similarity for same-face match

# ─── Evidence ─────────────────────────────────────────────────────────────────
EVIDENCE_DIR  = os.getenv("EVIDENCE_DIR",  "./argus_evidence")
DB_PATH       = os.getenv("ARGUS_DB_PATH", "./argus_events.db")

# ─── Camera config ────────────────────────────────────────────────────────────
CAMERAS = [
    {
        "cam_id": "cam_01",
        "rtsp_url": os.getenv("CAM01_URL", "http://192.168.1.200:8080/video"),
        "location": "Android IPWebcam",
        "api_key": os.getenv("CAM01_GROQ_KEY", GROQ_API_KEY)
    },
    {
        "cam_id": "cam_02",
        "rtsp_url": os.getenv("CAM02_URL", "http://192.168.1.201:8080/video"),
        "location": "iPhone IPCamera",
        "api_key": os.getenv("CAM02_GROQ_KEY", GROQ_API_KEY)
    },
]

# ─── Watchlists (load from DB in production) ──────────────────────────────────
WATCHLIST_PLATES: set = set()   # populated at runtime from DB
WATCHLIST_FACES: list  = []     # list of {"name": str, "embedding": list}
