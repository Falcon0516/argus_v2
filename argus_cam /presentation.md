# 🛡️ Project Argus: Agentic Surveillance Platform
**Presentation Guide & Live Demonstration Script**

---

## 🎯 The Core Concept (The "Elevator Pitch")
Project Argus is an autonomous, **Agentic Law Enforcement Surveillance Platform**. 
Traditional security cameras are "dumb"—they just record video for humans to watch later. Argus transforms ordinary IP cameras into **autonomous AI agents** that can:
1. "Watch" the live video stream in real-time.
2. Reason about what they see using Large Vision Models (VLMs) and specialized inference models (YOLO, FaceID).
3. Determine threat levels autonomously.
4. Dispatch WhatsApp alerts to law enforcement officers instantly when threats are detected.

**Key Technical Differentiator to emphasize to judges:** 
Instead of relying on a single slow AI, we built an **Asynchronous Multi-Agent Pipeline using LangGraph**. We decoupled the fast WebRTC video stream (rendered at 30 FPS) from the slow AI inference engines. The master orchestrator runs on a Mac, dispatching specialized tasks to independent Windows worker nodes simultaneously. 

---

## 🏗️ System Architecture & Key Files

When explaining how it works to the judges, you can point to these specific files in the codebase to prove the technical depth:

### 1. The Multi-Agent Orchestrator (LangGraph)
* **File:** `argus/mac/master_agent/graph.py`
* **What it does:** This is the "brain" of the system. It receives a frame from the camera and orchestrates the AI workflow. It defines the sequence of operations: VLM -> YOLO -> Face -> Threat -> Aggregator.

### 2. The Distributed Worker Nodes (FastAPI)
* **Files:** `argus/workers/win1_yolo_lpr/main.py`, `win2_face/main.py`, `win3_violence/main.py`
* **What it does:** To achieve low latency, we distributed the processing. The Mac master sends HTTP requests to these independent Windows servers, which run specialized, highly-optimized models for object tracking, license plate reading, and facial recognition.

### 3. The WebRTC Engine (Live Streaming)
* **File:** `src/live_vlm_webui/video_processor.py` & `src/live_vlm_webui/static/multi.html`
* **What it does:** This handles the flawless, jitter-free live streaming directly from your mobile phones using WebRTC (Real-Time Communication). While the video plays smoothly, the `video_processor.py` silently siphons off a frame every 10-15 seconds and passes it to the LangGraph brain for deep analysis. 

### 4. Dynamic API Key Routing
* **File:** `argus/mac/master_agent/nodes/base_vlm.py`
* **What it does:** Because vision models (Groq Llama 3.2 11B/90B) have strict rate limits, we built a system that dynamically assigns unique API keys to *each individual camera stream*. This prevents the entire system from crashing when analyzing multiple streams.

---

## 🎬 Live Demonstration Script

### Step 1: The Setup
1. **Action:** Open two terminal tabs on your Mac.
2. **Action:** Run `./start_presentation.sh` in one terminal to launch the system. Ensure your Windows worker nodes are already running.
3. **Action:** Open `http://localhost:8000/multi` in your browser.
4. **Script:** *"Judges, what you are looking at is the Argus Dashboard. Traditional systems struggle to stream video and run heavy AI simultaneously without extreme lag. We solved this using WebRTC. I am going to connect two live camera feeds now."*
5. **Action:** Enter your IP Camera URLs, set the interval to **300**, and click **Start**.

### Step 2: Live Agentic Reasoning
1. **Action:** Wait for the Pipeline visualizer (VLM, YOLO, Face, Threat) at the bottom of the camera card to light up.
2. **Script:** *"Notice the video is flawless. But underneath, the Argus Multi-Agent pipeline is working. Every 10 seconds, a frame is pulled and sent to our LangGraph orchestrator. First, a Large Vision Model (VLM) describes the scene. Then, YOLO detects specific objects, and a facial recognition node scans for known targets. Finally, a dedicated Threat Analyzer evaluates all this data to compute a threat level."*

### Step 3: Custom Prompts
1. **Action:** Click the "API Config" dropdown on a camera and type a custom prompt in the input box.
2. **Script:** *"This isn't hardcoded. Because this is an agentic system, we can dynamically instruct the camera on what to look for using natural language. I can tell Camera 1 to look strictly for weapons, while Camera 2 monitors for specific vehicles."*

### Step 4: The Alert (The Climax)
1. **Action:** Point one of the cameras at something suspicious (a person running, holding a "weapon", or a dense crowd), or let the VLM hallucinate a minor threat based on your prompt.
2. **Action:** Wait for the Threat node to flash red and the WhatsApp alert to trigger.
3. **Action:** Click the "Log Dashboard" button in the top right to open `http://localhost:8090/`.
4. **Script:** *"The system just detected an anomaly. It bypassed human monitoring and instantly dispatched a WhatsApp alert to the officer on duty with the exact context and threat score. If the officer replies, the LangGraph agent can actually open an interactive investigation log, which you can see populating here on our Master Dashboard."*

---

## ⚙️ Pro-Tips for the Presentation
* **Rate Limits:** Keep your interval set to **300** or higher in the `multi.html` dashboard to avoid hitting Groq's Tokens-Per-Day limit mid-presentation.
* **Network Stability:** Ensure your Mac and Windows laptops are on the same WiFi network, and the mobile phones (IP Webcam) have strong signals. If a video disconnects, just click Stop and Start again.
* **If Twilio Fails:** If you haven't recently verified your Twilio sandbox, WhatsApp messages might not go through to your phone. Don't panic—just show the judges the **Log Dashboard** (`http://localhost:8090/`), which proves the threat was detected and logged successfully by the Aggregator node!
