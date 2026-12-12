# ARGUS 6-Camera Live Demo — Quick Start & Demo Data

## 1. Paste Your 20 Groq Keys & Verify
1. Open `../keys.json` and replace `gsk_REPLACE_ME_KEY_01` .. `20` with your 20 Groq API keys (or export `GROQ_KEYS="gsk_1,gsk_2,..."`).
   - Keys `#0..#7` (8 keys) are dedicated to **Stage-1 Scene Routing** (`max_tokens=300`).
   - Keys `#8..#19` (12 keys) are dedicated to **Stage-2 Threat Verification & Live Search** (`max_tokens=150`), so verification never starves routing.
2. Test every key once before the demo:
   ```bash
   ../live-vlm-webui/.venv/bin/python ../scripts/test_keys.py
   ```

## 2. Configure Your 6 Camera Sources (Live IP Cameras + Video Clips)
You can connect cameras **live from the dashboard UI** (`Camera Wall` -> `Add / Replace Camera`) OR copy `cameras.example.json` to `cameras.json`:
```bash
cp cameras.example.json cameras.json
```
Supported stream formats in `CameraWorker`:
- **Mobile / IP Webcam HTTP streams** (Android *IP Webcam*, iOS *IP Cam*, ESP32-CAM):
  - `http://192.168.1.50:8080/video`
  - `http://192.168.1.50:8080/mjpegfeed`
  - `http://192.168.1.50:8080/shot.jpg` (snapshot polling auto-fallback)
  - Bare `192.168.1.50:8080` (auto-probes `/video`, `/videofeed`, `/mjpegfeed`, `/stream`, and `/shot.jpg`)
- **RTSP streams** (IP cameras or MediaMTX loops):
  - `rtsp://127.0.0.1:8554/cam3` (run `../scripts/start_rtsp_loops.sh` after placing `cam3.mp4`..`cam6.mp4` in `demo_data/`)
- **Direct looped `.mp4` files** (zero RTSP server overhead on 8GB RAM):
  - `demo_data/sample_person_feed.mp4`
- **Local MacBook Webcam**:
  - `0` or `1`

## 3. Launch the Full Stack (8GB-RAM Safe Mode)
- **Offline / Mock Simulation Mode** (no cameras or Groq keys required):
  ```bash
  ../start_demo.sh --mock
  ```
- **Live Hardware + Groq VLM Mode**:
  ```bash
  ../start_demo.sh
  ```
- Open **http://localhost:3000** (`Camera Wall`, `Live Feed`, `Investigate`, `System`).
