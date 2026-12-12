#!/usr/bin/env bash
# 1-Command Launcher for Project ARGUS 6-Camera Live Demo (8GB RAM Mac Optimized)
#
# Usage:
#   ./start_demo.sh --mock    # Run offline simulation (MOCK=1, no cameras or Groq keys needed)
#   ./start_demo.sh           # Run LIVE mode (real YOLOv8n + specialists + Groq 20-key router)
#   ./start_demo.sh --dev     # Run Next.js in dev hot-reload mode instead of low-RAM production server

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PY="${ROOT_DIR}/live-vlm-webui/.venv/bin/python"
DASH_DIR="${ROOT_DIR}/dashboard"

MOCK_MODE="${MOCK:-0}"
DEV_UI=0

for arg in "$@"; do
  case "$arg" in
    --mock)
      MOCK_MODE="1"
      ;;
    --live)
      MOCK_MODE="0"
      ;;
    --dev)
      DEV_UI=1
      ;;
  esac
done

export MOCK="$MOCK_MODE"
export PYTHONPATH="${ROOT_DIR}/live-vlm-webui/src"
export ARGUS_DEVICE="${ARGUS_DEVICE:-cpu}"
export ARGUS_TORCH_THREADS="${ARGUS_TORCH_THREADS:-2}"
export ARGUS_MAX_LOADED_MODELS="${ARGUS_MAX_LOADED_MODELS:-3}"
export ARGUS_VRAM_SAFETY_MARGIN_MB="${ARGUS_VRAM_SAFETY_MARGIN_MB:-900}"

echo "=================================================================="
echo "  PROJECT ARGUS — 6-Camera Live VLM Surveillance Grid"
echo "  Mode: $( [[ "$MOCK" == "1" ]] && echo "MOCK=1 (Offline Simulation)" || echo "LIVE (Hardware + Groq 20-Key Pool)" )"
echo "  8GB Mac Guards: device=${ARGUS_DEVICE} | max_loaded=${ARGUS_MAX_LOADED_MODELS} | torch_threads=${ARGUS_TORCH_THREADS}"
echo "=================================================================="

API_PID=""
UI_PID=""
cleanup() {
  echo ""
  echo "[ARGUS] Shutting down services..."
  [[ -n "$UI_PID" ]] && kill "$UI_PID" 2>/dev/null || true
  [[ -n "$API_PID" ]] && kill "$API_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# 1. Build Next.js production bundle if missing or if dashboard/src changed (uses ~85MB RAM vs ~650MB in `next dev`)
if [[ "$DEV_UI" -eq 0 ]]; then
  if [[ ! -f "${DASH_DIR}/.next/BUILD_ID" ]] || [[ -n "$(find "${DASH_DIR}/src" -type f -newer "${DASH_DIR}/.next/BUILD_ID" 2>/dev/null)" ]]; then
    echo "[ARGUS] Building Next.js production bundle for low-RAM serving..."
    (cd "$DASH_DIR" && NODE_OPTIONS="--max-old-space-size=1024" npm run build)
  fi
fi

# 2. Launch FastAPI Backend (:8000)
echo "[ARGUS] Starting FastAPI Orchestrator on http://localhost:8000 ..."
"$VENV_PY" -m live_vlm_webui.argus.api_server &
API_PID=$!

# 3. Launch Next.js Dashboard (:3000)
echo "[ARGUS] Starting Next.js Dashboard on http://localhost:3000 ..."
if [[ "$DEV_UI" -eq 1 ]]; then
  (cd "$DASH_DIR" && NODE_OPTIONS="--max-old-space-size=512" ./node_modules/.bin/next dev -p 3000) &
  UI_PID=$!
else
  (cd "$DASH_DIR" && NODE_OPTIONS="--max-old-space-size=384" ./node_modules/.bin/next start -p 3000) &
  UI_PID=$!
fi

echo ""
echo "[ARGUS] Ready:"
echo "  -> Dashboard : http://localhost:3000"
echo "  -> API / Docs: http://localhost:8000/docs"
echo "  Press Ctrl+C to stop both servers."
echo ""

wait
