#!/usr/bin/env bash
# Loop local .mp4 scenario clips into MediaMTX RTSP endpoints (rtsp://127.0.0.1:8554/cam3..cam6)
# Zero transcoding (-c copy) so CPU & RAM overhead on an 8GB Mac stays near zero.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEMO_DIR="${ROOT_DIR}/demo_data"

if ! command -v mediamtx >/dev/null 2>&1; then
  echo "[ERROR] mediamtx is not installed. Run: brew install mediamtx"
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "[ERROR] ffmpeg is not installed. Run: brew install ffmpeg"
  exit 1
fi

PIDS=()
cleanup() {
  echo ""
  echo "[ARGUS RTSP] Stopping FFmpeg loops and MediaMTX..."
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

MTX_CFG="/tmp/argus_mediamtx.yml"
cat > "$MTX_CFG" <<'EOF'
logLevel: warn
rtspAddress: :8554
webrtc: no
hls: no
rtmp: no
srt: no
paths:
  all_others:
EOF

echo "[ARGUS RTSP] Starting MediaMTX on rtsp://127.0.0.1:8554 ..."
mediamtx "$MTX_CFG" &
PIDS+=($!)
sleep 1.2

STARTED=0
for slot in cam1 cam2 cam3 cam4 cam5 cam6; do
  clip="${DEMO_DIR}/${slot}.mp4"
  if [[ -f "$clip" ]]; then
    echo "[ARGUS RTSP] Looping ${clip} -> rtsp://127.0.0.1:8554/${slot}"
    ffmpeg -nostdin -loglevel error -re -stream_loop -1 -i "$clip" -c copy -f rtsp "rtsp://127.0.0.1:8554/${slot}" &
    PIDS+=($!)
    STARTED=$((STARTED + 1))
  fi
done

if [[ "$STARTED" -eq 0 ]]; then
  # Fall back to looping the bundled sample feeds on cam3 and cam4 if present
  for pair in "cam3:sample_person_feed.mp4" "cam4:sample_road_feed.mp4"; do
    slot="${pair%%:*}"
    fname="${pair##*:}"
    clip="${DEMO_DIR}/${fname}"
    if [[ -f "$clip" ]]; then
      echo "[ARGUS RTSP] Looping sample ${clip} -> rtsp://127.0.0.1:8554/${slot}"
      ffmpeg -nostdin -loglevel error -re -stream_loop -1 -i "$clip" -c copy -f rtsp "rtsp://127.0.0.1:8554/${slot}" &
      PIDS+=($!)
      STARTED=$((STARTED + 1))
    fi
  done
fi

echo "[ARGUS RTSP] ${STARTED} RTSP stream(s) active. Press Ctrl+C to stop."
wait
