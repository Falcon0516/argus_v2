#!/bin/bash
# Argus Agentic Workflow - Presentation Launcher

echo "=========================================================="
echo " Starting Argus Presentation Demo (Mac Master Node)       "
echo "=========================================================="

if [ -f .env ]; then
    echo "Loading .env variables..."
    set -a; source .env; set +a
fi

# Ensure Redis is running (silently)
brew services start redis >/dev/null 2>&1

# Load virtual environment
source .venv/bin/activate

# Define PYTHONPATH
export PYTHONPATH="$PWD:$PWD/src"

# Function to handle shutdown gracefully
cleanup() {
    echo ""
    echo "==============================================="
    echo "   🛑 SHUTTING DOWN ARGUS PIPELINE 🛑"
    echo "==============================================="
    kill $(jobs -p) 2>/dev/null
    exit
}

# Trap CTRL+C to run cleanup
trap cleanup SIGINT SIGTERM

echo ""
echo "🚀 Starting WebRTC Dashboard Engine (Port 8000)..."
# Start the WebRTC Video server in the background
python -m live_vlm_webui.server --port 8000 &
WEBRTC_PID=$!

# Wait a moment for it to bind
sleep 2

echo "🚀 Starting Argus Command Center & Webhook (Port 8090)..."
# Start the FastAPI backend in the background
uvicorn argus.mac.api.main:app --host 0.0.0.0 --port 8090 &
API_PID=$!

echo ""
echo "==============================================="
echo "✅ SYSTEM ONLINE AND READY FOR PRESENTATION"
echo "==============================================="
echo "🌐 Multi-Camera WebRTC : http://localhost:8000/multi"
echo "📊 Master Log Dashboard: http://localhost:8090/"
echo "🎥 Presentation View   : http://localhost:8090/presentation"
echo "==============================================="
echo "Press Ctrl+C to stop all servers."

# Wait for both processes to keep script running
wait
