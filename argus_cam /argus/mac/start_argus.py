"""Argus Master Node — main startup script."""
import asyncio
import logging
import os
import signal
import sys
import time

# Add project root to path so argus and live_vlm_webui are importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

try:
    from dotenv import load_dotenv
    env_path = os.path.join(PROJECT_ROOT, ".env")
    if os.path.exists(env_path):
        load_dotenv(env_path)
except ImportError:
    logging.warning("python-dotenv not installed, .env file will not be loaded")

from argus import config
from argus.mac.event_tracker.tracker import get_tracker
from argus.mac.master_agent.stream_pump import MultiCameraPump
from argus.shared.evidence import ensure_evidence_dir

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("argus.main")


async def start_api_server():
    """Start the FastAPI server using uvicorn."""
    import uvicorn
    from argus.mac.api.main import app

    uv_config = uvicorn.Config(
        app, host="0.0.0.0", port=8090,
        log_level="info", access_log=False,
    )
    server = uvicorn.Server(uv_config)
    await server.serve()


async def main():
    """Main entry point — start all Argus services."""
    start_time = time.time()

    logger.info("=" * 60)
    logger.info("  PROJECT ARGUS — Master Node Starting")
    logger.info("=" * 60)

    # Ensure evidence directory exists
    ensure_evidence_dir()

    # Initialize event tracker
    tracker = get_tracker()
    await tracker.start()
    logger.info(f"EventTracker ready (DB: {config.DB_PATH})")

    # Log configuration
    logger.info(f"Cameras configured: {len(config.CAMERAS)}")
    for cam in config.CAMERAS:
        logger.info(f"  {cam['cam_id']}: {cam['location']} → {cam['rtsp_url']}")
    logger.info(f"Windows workers: W1={config.WIN1_URL} W2={config.WIN2_URL} W3={config.WIN3_URL}")
    logger.info(f"VLM: {config.VLM_MODEL} @ {config.VLM_API_BASE}")
    logger.info(f"Frame interval: every {config.FRAME_PROCESS_EVERY} frames")
    if config.OFFICER_WHATSAPP_NUMBERS:
        logger.info(f"WhatsApp officers: {len(config.OFFICER_WHATSAPP_NUMBERS)} numbers")
    else:
        logger.info("WhatsApp: No officer numbers configured")

    # Create camera pump
    pump = MultiCameraPump(config.CAMERAS)

    # Start all services concurrently
    logger.info(f"Argus Master Node running. Cameras: {len(config.CAMERAS)}")
    logger.info(f"Dashboard: http://0.0.0.0:8090")
    logger.info(f"Health: http://0.0.0.0:8090/health")
    logger.info(f"Startup time: {time.time() - start_time:.2f}s")
    logger.info("=" * 60)

    try:
        await asyncio.gather(
            pump.start_all(),
            start_api_server(),
        )
    except asyncio.CancelledError:
        logger.info("Shutting down...")
    finally:
        await pump.stop_all()
        await tracker.close()
        logger.info("Argus Master Node stopped.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Interrupted by user. Goodbye.")
