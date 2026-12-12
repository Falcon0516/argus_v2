# Project ARGUS v2.0 — Complete System Architecture, Change Log & Technical Report

**Project Title:** Project ARGUS — Autonomous Real-Time Multi-Camera Surveillance with Two-Stage Vision-Language Routing, Dynamic Specialist Model Pooling, and Cross-Camera Forensic Search  
**Workspace Root:** `/Users/falcon/Downloads/argus_needs_to_be_integrated `  
**Document Purpose:** Complete plain-language + deep technical reference and architectural change log for updating the official Project ARGUS engineering report.

---

## Table of Contents

1. [Part 1: How Project ARGUS Works (Plain-Language Overview)](#part-1-how-project-argus-works-plain-language-overview)
   - [1.1 The Problem with Traditional CCTV and Naive AI Surveillance](#11-the-problem-with-traditional-cctv-and-naive-ai-surveillance)
   - [1.2 The ARGUS Solution in Everyday Terms (The Control-Room Analogy)](#12-the-argus-solution-in-everyday-terms-the-control-room-analogy)
   - [1.3 Step-by-Step Walkthrough of a Real Incident](#13-step-by-step-walkthrough-of-a-real-incident)
   - [1.4 Step-by-Step Walkthrough of a Live Police Search](#14-step-by-step-walkthrough-of-a-live-police-search)
2. [Part 2: Complete Summary of Changes (Legacy Prototypes vs. Unified ARGUS v2.0)](#part-2-complete-summary-of-changes-legacy-prototypes-vs-unified-argus-v20)
   - [2.1 Architectural Evolution from the Three Original Repositories](#21-architectural-evolution-from-the-three-original-repositories)
   - [2.2 What Was Reused vs. Newly Built](#22-what-was-reused-vs-newly-built)
   - [2.3 Critical Engineering Problems Solved During Integration](#23-critical-engineering-problems-solved-during-integration)
3. [Part 3: How the Project Is Built (Tech Stack, Directory Layout & Build Pipeline)](#part-3-how-the-project-is-built-tech-stack-directory-layout--build-pipeline)
   - [3.1 Technology Stack Breakdown](#31-technology-stack-breakdown)
   - [3.2 Unified Directory Structure](#32-unified-directory-structure)
   - [3.3 Execution Modes (`LIVE` vs. `MOCK=1`) and Build Pipeline](#33-execution-modes-live-vs-mock1-and-build-pipeline)
4. [Part 4: Deep Technical Architecture & Subsystem Specifications](#part-4-deep-technical-architecture--subsystem-specifications)
   - [4.1 End-to-End Dataflow & Frame Lifecycle](#41-end-to-end-dataflow--frame-lifecycle)
   - [4.2 Multi-Protocol Non-Blocking Video Ingestion (`LatestFrameGrabber`)](#42-multi-protocol-non-blocking-video-ingestion-latestframegrabber)
   - [4.3 Shared Model Hub & Always-On Edge Sentry (`SharedModelHub` & `EdgeLayer`)](#43-shared-model-hub--always-on-edge-sentry-sharedmodelhub--edgelayer)
   - [4.4 Four-Condition Stage-1 VLM Gating Engine](#44-four-condition-stage-1-vlm-gating-engine)
   - [4.5 20-Key Two-Pool Groq VLM Router (`KeyRouter` & `GroqVLMService`)](#45-20-key-two-pool-groq-vlm-router-keyrouter--groqvlmservice)
   - [4.6 Two-Stage Prompt Engineering & Hallucination Guardrails](#46-two-stage-prompt-engineering--hallucination-guardrails)
   - [4.7 Dynamic 18-Model Registry, Hysteresis & 3-Slot LRU `AgentPool`](#47-dynamic-18-model-registry-hysteresis--3-slot-lru-agentpool)
   - [4.8 Stage-2 Visual Verification & False-Positive Suppression](#48-stage-2-visual-verification--false-positive-suppression)
   - [4.9 Unified `EventBus`, 10-Second Deduplicator & SQLite WAL Store](#49-unified-eventbus-10-second-deduplicator--sqlite-wal-store)
   - [4.10 Cross-Camera Live Police Search & Forensic Identity Tracking (`LiveSearchEngine`)](#410-cross-camera-live-police-search--forensic-identity-tracking-livesearchengine)
   - [4.11 FastAPI Orchestrator API & Next.js 14 Tactical Dashboard](#411-fastapi-orchestrator-api--nextjs-14-tactical-dashboard)
   - [4.12 8 GB Apple Silicon Unified-Memory Engineering](#412-8-gb-apple-silicon-unified-memory-engineering)
   - [4.13 Verification Suite & Live Performance Metrics](#413-verification-suite--live-performance-metrics)

---

## Part 1: How Project ARGUS Works (Plain-Language Overview)

*This section explains Project ARGUS in clear, intuitive terms suitable for the Executive Summary, Introduction, and Concept Overview chapters of your project report.*

### 1.1 The Problem with Traditional CCTV and Naive AI Surveillance

Modern cities, campuses, transit hubs, and commercial buildings rely on dozens of CCTV cameras. However, existing surveillance approaches suffer from three fundamental bottlenecks:

1. **Passive Human Monitoring Fails at Scale:** Studies consistently show that a human security operator watching 6 or more live video screens misses the majority of critical events after 20 minutes due to cognitive fatigue. Traditional CCTV mostly serves as a *post-incident recording tool* rather than a *real-time prevention system*.
2. **Running Every AI Detector on Every Camera Crashes Hardware & Floods Operators with False Alarms:** Suppose a security system has **18 specialized AI models** (for weapons, fire/smoke, car accidents, helmet violations, speeding, unattended baggage, shoplifting, crowd stampedes, fighting/falls, license plates, and face recognition). Running all 18 deep-learning models simultaneously across 6 live cameras ($18 \times 6 = 108$ model streams) would require an expensive data-center GPU cluster ($>24\text{ GB}$ VRAM) and would immediately crash an ordinary 8 GB laptop. Worse, single-stage object detectors frequently trigger **false alarms** — mistaking a black smartphone or power drill for a pistol, or mistaking steam or a bright orange television screen for a fire.
3. **Sending Every Video Frame to a Cloud AI (VLM) Is Too Slow and Expensive:** Large Vision-Language Models (VLMs) understand context brilliantly (they easily tell a smartphone apart from a handgun), but streaming 6 cameras at 15 frames per second to a cloud VLM would require **5,400 API calls per minute** — instantly hitting API rate limits, introducing multi-second video lag, and costing thousands of dollars.

---

### 1.2 The ARGUS Solution in Everyday Terms (The Control-Room Analogy)

**Project ARGUS v2.0** solves all three problems by combining **fast local edge computer vision** with **two-stage cloud Vision-Language reasoning** inside a non-blocking pipeline capable of running **6 live cameras simultaneously on a standard 8 GB RAM MacBook**.

Think of ARGUS as an automated security command center staffed by five coordinated roles:

```mermaid
flowchart LR
    CAMS["1. Live Cameras (Phones, CCTV, Webcams, MP4s)"] --> SENTRY["2. Front-Door Sentry (Always-On Tiny YOLOv8n)"]
    SENTRY -->|"Only when scene changes"| DISPATCH["3. Scene Dispatcher (Stage-1 Groq VLM)"]
    DISPATCH -->|"Picks up to 3 of 18 models"| BENCH["4. Rotating Expert Bench (3-Slot Memory Pool)"]
    BENCH -->|"Possible threat spotted"| JUDGE["5. Senior Supervisor (Stage-2 Groq VLM Verify)"]
    JUDGE -->|"Confirmed = YES"| ALERT["Red Alert + Evidence Photo on Dashboard"]
    JUDGE -->|"Confirmed = NO"| SUPP["Logged as 'False Positive Filtered'"]
```

1. **The Eyes (Universal Camera Connector):**  
   ARGUS connects to up to 6+ cameras at the same time — including mobile phone IP camera apps over Wi-Fi (such as *IP Camera Lite for iOS* or *Android IP Webcam*), RTSP CCTV streams, USB/MacBook webcams, WebSocket camera feeds, or pre-recorded `.mp4` test videos. It always keeps only the **newest video frame** so the live video feed on screen never lags behind real life.

2. **Role 1 — The Front-Door Sentry (Always-On Edge YOLOv8n):**  
   A single, ultra-lightweight AI detector (`YOLOv8n`, using only a few megabytes of memory) watches every camera every 2nd frame. Its only job is to count **how many people, vehicles, and everyday objects** are in view and check whether the scene visually changed. If a camera is pointing at an empty corridor and nothing changes, ARGUS makes **zero cloud calls** (except a quiet 20-second health check).

3. **Role 2 — The Control-Room Dispatcher (Stage-1 VLM Scene Router):**  
   The moment a person enters the frame, a vehicle pulls up, or the scene changes significantly, the Front-Door Sentry wakes up the **Stage-1 VLM** (`Qwen 3.8 27B` running on Groq). ARGUS sends a single compact thumbnail image and asks: *"Describe what is happening in one sentence, and tell me which (up to 3) of our 18 specialist detectors should watch this camera right now."*
   - If the VLM sees **a busy road intersection**, it activates `Vehicle-Speed-Estimation-System`, `Smart-Traffic-Violation-Detection`, and `alpr-webcam`.
   - If it sees **people arguing or holding suspicious objects indoors**, it activates `realtime-weapon-detection` and `pose-anomaly-live`.
   - If it sees **a calm, empty lobby**, it selects **no specialists**, saving memory and CPU.

4. **Role 3 — The 3-Seat Specialist Bench (`AgentPool` Dynamic Memory Manager):**  
   Although ARGUS has **18 specialist AI models** ready on disk, it keeps **at most 3 specialist models loaded in RAM at any instant**. Just like a sports team with 18 players on the roster but only 3 active spots on the court, ARGUS loads the exact models needed right now and automatically unloads the least-recently-used model when a new threat context appears. This allows an 8 GB RAM laptop to wield the power of 18 separate AI systems without ever running out of memory.

5. **Role 4 — The Senior Supervisor (Stage-2 VLM False-Alarm Filter):**  
   When an active specialist model spots something suspicious (for example, `weapon.pt` flags an object in someone's hand with 62% confidence), ARGUS **does not immediately sound a false alarm**. Instead, it cuts out a high-clarity close-up crop around that exact bounding box and sends it to the **Stage-2 VLM** with a strict verification question: *"Is a real firearm or knife clearly visible and held or carried? Toys, phones and tools are NOT weapons."*
   - **If Stage-2 answers `"confirmed": true`:** ARGUS saves forensic JPEG evidence (both the annotated full camera frame and the close-up crop), records the event in SQLite, and flashes a **Critical Red Alert** on the Next.js Command Dashboard in real time.
   - **If Stage-2 answers `"confirmed": false`:** ARGUS suppresses the alarm and logs it in the dashboard feed under a green **"False Positive Filtered"** badge (e.g., *"Person is holding a smartphone, not a firearm"*).

6. **Role 5 — The Live Police Search & Manhunt Coordinator (`/investigate`):**  
   At any moment, a police operator can open the **Investigate Console**, type a natural-language search request (such as *"Find a red car with plate MH12DE1433"* or *"Person wearing a black jacket with a backpack"*), and optionally upload a **reference face photograph** of a suspect.
   - ARGUS translates the sentence into structured search rules using an LLM (`Llama 3.3 70B` / `Qwen 3.8 27B`) and extracts a 512-dimensional biometric face signature (`InsightFace`) plus a 96-dimensional clothing color signature from the uploaded photo.
   - Every active camera immediately begins scanning live frames for matching faces, clothing, vehicle colors, objects, or license plates.
   - As the suspect walks from **Camera 1** to **Camera 3** to **Camera 5**, ARGUS automatically links each sighting into a chronological **Cross-Camera Movement Timeline** and generates a one-click **Printable Forensic Police Dossier (PDF / HTML)** containing every timestamp, confidence score, and evidence photograph.

---

### 1.3 Step-by-Step Walkthrough of a Real Incident

To illustrate how smoothly these layers cooperate without freezing the live video feed:

1. **00:00.000 — Frame Captured:** An IP camera on `cam1` streams a live video frame over Wi-Fi. The background ingestion thread resizes it to 640px width and immediately displays it on the Next.js Camera Wall over a binary WebSocket at ~15 FPS.
2. **00:00.040 — Edge Sentry Detects Arrival:** Shared `YOLOv8n` sees `person_count` jump from `0` to `1` and draws a live green tracking box around the person.
3. **00:00.450 — Stage-1 Scene Routing:** Because `person_count` changed, Stage-1 Groq VLM (using Key Pool #1, keys `0–7`) inspects a 768px snapshot in ~400 ms, outputs *"A man standing near the main entrance holding a dark object"*, and activates `realtime-weapon-detection` and `pose-anomaly-live`.
4. **00:00.600 — Specialist Detection:** `AgentPool` loads `weapon.pt` into one of its 3 RAM slots and runs fast-loop inference. `weapon.pt` detects `Pistol (0.78)` at coordinates `[210, 140, 310, 260]`.
5. **00:01.050 — Stage-2 Visual Verification:** ARGUS crops the hand/object region with 30% context padding and queries Stage-2 Groq VLM (using Key Pool #2, keys `8–19` — completely isolated so verification never waits behind routing). Within ~380 ms, Stage-2 responds: `{"confirmed": true, "reason": "A black semi-automatic handgun is clearly held in the subject's right hand."}`
6. **00:01.070 — Evidence & Alert Dispatch:** ARGUS writes `evidence/cam1/20261030_225712_weapon.jpg` and `_crop.jpg`, commits the event through `EventBus.emit()` to SQLite (merging duplicates within 10 seconds), and pushes the JSON payload over `/ws/events` — causing `cam1`'s tile on the Next.js dashboard to flash crimson red with an instant threat banner.

---

### 1.4 Step-by-Step Walkthrough of a Live Police Search

1. **Officer Submits BOLO:** On `/investigate`, the officer types `"red car"` (or uploads `suspect_ref.jpg` + `"man in dark shirt"`).
2. **Instant Parsing & Signature Extraction:** ARGUS parses the text into `{"targets": [{"kind": "vehicle", "color": "red", "type": "car"}], "needs_face_match": false}` (or extracts a 512-D `InsightFace` face vector + 96-D HSV body vector if a photo was uploaded).
3. **Zero-Waste Pre-Filtering:** Instead of sending every car on all 6 cameras to Groq, ARGUS first checks the central 72% pixels of each `EdgeLayer` vehicle box in HSV color space. Silver, black, and white cars are rejected locally in `< 0.5 ms` at zero API cost!
4. **VLM / Biometric Confirmation:** Only vehicles passing the red HSV pre-filter are cropped and sent to Groq with Prompt 4D (*"Does this crop match: red car? Be strict about color and type."*). For person searches, `InsightFace` matches 512-D cosine similarity ($\ge 0.42$) locally in ~25 ms, falling back to 96-D clothing ReID ($\ge 0.74$) if the suspect's face is turned away.
5. **Live Timeline & Dossier Export:** Confirmed matches stream live onto the Investigation Console timeline across cameras (`cam2 -> cam4`) with saved crops, ready for 1-click **Export Forensic Dossier**.

---

## Part 2: Complete Summary of Changes (Legacy Prototypes vs. Unified ARGUS v2.0)

*Use this section directly when updating your old project report to document what existed previously, what was preserved, what was newly engineered, and why.*

### 2.1 Architectural Evolution from the Three Original Repositories

Prior to this integration, the workspace contained three separate, disconnected codebases representing earlier phases of development:

| Dimension | Old State (`Argus/` + `argus_cam ` + `live-vlm-webui/`) | New Unified State (**Project ARGUS v2.0**) |
| :--- | :--- | :--- |
| **System Topology** | Fragmented across 3 folders: 18 standalone Streamlit apps (`Argus/`), a Gen-1 distributed macOS+Windows LangGraph prototype (`argus_cam `), and an aiohttp WebRTC single-VLM server (`live-vlm-webui/`). | **Single Unified Platform**: FastAPI Async Orchestrator (`:8000`) + Next.js 14 Tactical Command Dashboard (`:3000`) driving all 6 cameras and 18 models on one machine. |
| **Multi-Camera Pipeline** | Single-stream WebRTC track or heavy multi-machine Windows worker fan-out over HTTP/Redis. | **6+ Concurrent Async `CameraWorker` Pipelines** with threaded zero-lag `LatestFrameGrabber` and shared `EdgeLayer` on a single 8 GB Mac. |
| **VLM Routing & False-Alarm Control** | Single-stage VLM routing every 5 seconds with a single API key (prone to `HTTP 429` rate limits and unverified YOLO false positives). | **Event-Gated 2-Stage VLM Architecture**: Stage-1 Scene Router + Stage-2 Crop Verifier (`confirmed` vs. `suppressed` false-positive filter). |
| **Groq Key Management** | 1–2 static API keys in `.env`; single 429 rate-limit error stalled VLM reasoning. | **20-Key Dual-Pool `KeyRouter`** (`8` Stage-1 keys / `12` Stage-2 keys), sticky per-camera assignment, 60s least-loaded spillover, instant cross-key 429 retry, dead-key quarantine, and model fallback. |
| **Frontend UI** | Static HTML pages (`index.html`, `multi.html`) or per-model Streamlit scripts. | **4-View Next.js 14 Dark Command Center** (`/` Camera Wall, `/events` Live Feed, `/investigate` Police Console + PDF/HTML Dossier, `/system` Pool & 20-Key Health Grid). |
| **Browser Video Transport** | WebRTC `aiortc` (heavy CPU transcoding) or HTTP/1.1 MJPEG (deadlocks at 6 streams per origin). | **Binary JPEG over WebSockets (`WS /ws/cameras/{id}`)** rendered onto HTML5 `<canvas>` via `createImageBitmap()` with zero HTTP/1.1 socket exhaustion and zero RAM growth. |
| **Camera Protocol Support** | RTSP via PyAV (`rtsp_track.py`) or browser `getUserMedia`. | **Universal Ingestion**: iOS/Android HTTP IP cams (with automatic HTML & WebSocket endpoint discovery), direct `ws://`/`wss://` cams, `push://` WS ingest, `rtsp://`, local webcam (`0`/`1`), looped `.mp4`, and `mock://`. |
| **Cross-Camera Police Search** | Separate standalone prototypes (`person-reid-search`, `face-recognition-live`, `alpr-webcam`). | **Unified `LiveSearchEngine`**: LLM query parser + HSV color pre-filter + VLM crop confirm + `InsightFace` 512-D face match + 96-D spatial HSV ReID + fuzzy Levenshtein $\le 1$ ALPR + SQLite multi-camera timeline. |
| **Hardware-Free Testing** | Required live cameras, GPU/weights, and live API keys to test UI or workflows. | **End-to-End `MOCK=1` Simulation Mode** across every backend module, generating animated 6-camera scenarios, threat/suppressed events, key telemetry, and cross-camera suspect sightings offline. |

---

### 2.2 What Was Reused vs. Newly Built

Following strict modular engineering principles, existing tested components were **reused in-place without rewriting**, while new orchestration, VLM routing, search, API, and frontend layers were added cleanly on top:

#### A. Reused Assets (Preserved Unmodified)
1. **18 Model Weights & Domain Implementations (`Argus/*`):** Reused `weapon.pt`, `fire_smoke.pt`, `shoplifting.pt`, `yolov8n.pt`, `yolov8s-worldv2.pt`, sample videos, and domain logic.
2. **Model Registry & YAML Single Source of Truth ([`registry.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/registry.py) & [`config/models.yaml`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/config/models.yaml)):** Reused `ModelRegistry`, `ModelSpec`, alias canonicalization, and all 18 model declarations.
3. **LRU Model Pool & Memory Guard ([`pool.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/pool.py) & [`memory_manager.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/memory_manager.py)):** Reused `AgentPool` (`max_loaded=3`, stateful `model@camera_id` vs. stateless `model` keying, pin safety, idle reaping) and `MemoryManager` (Apple Silicon MPS / CUDA / RAM pressure monitoring).
4. **Hysteresis, Scene Diff & Specialist Adapters ([`orchestrator.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/orchestrator.py), [`scene.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/scene.py), [`agents.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/agents.py), `adapters/*`):** Reused `merge_active()` hysteresis, `SceneChangeDetector`, `_extract_json_object()`, and all specialist Python/Ultralytics adapters (`SpeedAgent`, `SmartTrafficAgent`, `PoseAnomalyAgent`, `AccidentAgent`, `BaggageAgent`, `VandalAgent`, etc.).
5. **PyAV Low-Latency RTSP Pattern (`argus_cam /src/live_vlm_webui/rtsp_track.py`):** Adapted the proven PyAV `rtsp_transport=tcp`, `nobuffer`, `low_delay` demuxing strategy directly into `LatestFrameGrabber._read_pyav_stream()`.

#### B. Newly Built Backend Modules (`live-vlm-webui/src/live_vlm_webui/argus/`)
1. **[`vlm/key_router.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/vlm/key_router.py) (1,068 lines):** 20-key Groq `KeyRouter`, `KeyState`, `split_key_pools()` (8 Stage-1 / 12 Stage-2), `GroqVLMService` async HTTP/2 client, 429 cross-key retry, 401/403 quarantine, preemptive rate-limit header cooldowns, vision & parser model auto-fallback, p50/p95 latency telemetry, and `MOCK=1` simulator.
2. **[`demo_prompts.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/demo_prompts.py) (135 lines):** Dynamic Stage-1 router prompt generator (`build_stage1_router_prompt`), static + dynamic Stage-2 verification prompt resolver (`STATIC_VERIFY_PROMPTS`, `get_stage2_verify_prompt`), Police NL query parser prompt (`build_police_query_prompt`), and candidate crop confirmation prompt (`build_candidate_confirm_prompt`).
3. **[`edge_yolo.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/edge_yolo.py) (414 lines):** 8 GB-safe `SharedModelHub` (process-wide singletons for `yolov8n.pt`, `InsightFace buffalo_sc`, and `Fast-ALPR` with CoreML NMS exclusion), `EdgeLayer` async person/vehicle/object sentry, and deterministic 6-camera `MOCK=1` synthetic video renderer.
4. **[`camera_worker.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/camera_worker.py) (1,148 lines):** Multi-protocol `LatestFrameGrabber` (HTTP MJPEG, HTML stream auto-discovery, WebSocket `ws://`/`wss://`, `push://`, PyAV RTSP/HLS, OpenCV webcam, looped MP4) + async `CameraWorker` implementing 4-trigger Stage-1 gating, 5-second `AgentPool` slot lease, Stage-2 crop verification, live bounding-box overlay encoding, and sequence-tracked JPEG broadcasting.
5. **[`event_bus.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/event_bus.py) (523 lines):** Single canonical `EventBus.emit()` pipeline, Section-5 schema normalizer, 10-second `(camera_id, kind, type)` sliding-window deduplicator, dual annotated+crop JPEG evidence writer, thread-safe WAL SQLite `DemoStore` (`events`, `identities`, `investigations`), and non-blocking WebSocket pub/sub queues.
6. **[`live_search.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/live_search.py) (1,156 lines):** `LiveSearchEngine` executing multimodal cross-camera search (LLM BOLO parsing, central-ROI HSV color pre-filtering, VLM crop confirmation, 512-D ArcFace cosine matching, 96-D 3-zone spatial HSV body ReID fallback, Levenshtein $\le 1$ ALPR matching, and cross-camera identity timelines).
7. **[`api_server.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/api_server.py) (682 lines):** `ArgusRuntime` lifecycle manager and FastAPI server exposing all REST endpoints, static `/evidence` hosting, case-insensitive in-place slot assignment with `data/active_cameras.json` persistence, and 4 WebSocket streams (`/ws/events`, `/ws/system`, `/ws/cameras/{id}`, `/ws/ingest/{id}`).

#### C. Newly Built Next.js 14 Tactical Dashboard (`dashboard/`)
1. **[`src/lib/types.ts`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/dashboard/src/lib/types.ts):** Unified TypeScript interfaces mirroring Section 5's Event Schema and LAN-aware `getApiBase()` / `getWsBase()` resolvers.
2. **[`src/context/EventStreamContext.tsx`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/dashboard/src/context/EventStreamContext.tsx):** Global React provider maintaining `/ws/events` and 1 Hz `/ws/system` WebSockets with exponential-backoff auto-reconnect, initial REST hydration, and 8-second critical camera flash timers.
3. **[`src/components/TopNav.tsx`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/dashboard/src/components/TopNav.tsx) & [`src/components/ModalDialog.tsx`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/dashboard/src/components/ModalDialog.tsx):** Persistent telemetry status bar (`LIVE` / `MOCK=1` badge, **Fallback Model** alert badge, active search indicator, pool slot & RAM meter) and accessible native HTML `<dialog closedby="any">` modal component.
4. **[`src/app/page.tsx`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/dashboard/src/app/page.tsx) (`/` Live Camera Wall):** 3x2 responsive grid powered by `<LiveVideoCanvas>` (WebSocket binary JPEG + `createImageBitmap`), interactive zero-socket Standby Slot cards, HUD overlays (FPS, people/vehicle counters, Stage-1 description, active specialist chips, critical red flash banner), expanded camera modal, and slot-picker camera connection modal.
5. **[`src/app/events/page.tsx`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/dashboard/src/app/events/page.tsx) (`/events` Live Event & Suppression Feed):** Real-time filterable stream (`All`, `Threats`, `Search Matches`, `Identity Sightings`, `False Positives Filtered`, plus camera & severity filters) with full forensic inspection modal (Stage-2 VLM reasoning, key index, latency, annotated frame + raw crop comparison).
6. **[`src/app/investigate/page.tsx`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/dashboard/src/app/investigate/page.tsx) (`/investigate` Police Live Search Console):** Natural-language BOLO bar, quick-preset chips, multi-photo suspect drag-and-drop uploader, parsed JSON target badge viewer, cross-camera suspect movement timeline (`cam1 -> cam3 -> cam5`), live match gallery, and standalone HTML / printable PDF Forensic Dossier exporter.
7. **[`src/app/system/page.tsx`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/dashboard/src/app/system/page.tsx) (`/system` Architecture & Health Telemetry):** Live 3-slot LRU active pool vs. 18 registered models table, unified RAM/MPS memory pressure bar, p50/p95 VLM latency metrics, and the **20-Square Groq API Key Health Grid** (`router_pool` keys `#00–#07` and `verify_pool` keys `#08–#19`).

#### D. Scripts, Configuration & Automated Test Suites
- [`start_demo.sh`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/start_demo.sh), [`scripts/test_keys.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/scripts/test_keys.py), [`scripts/start_rtsp_loops.sh`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/scripts/start_rtsp_loops.sh), `keys.json` (20 live Groq keys, gitignored), `demo_data/*`, and 5 comprehensive pytest suites (`test_key_router.py`, `test_step2_camera_worker.py`, `test_step3_api_server.py`, `test_step5_live_search.py`, `test_step7_dry_run_checklist.py`).

---

### 2.3 Critical Engineering Problems Solved During Integration

> [!IMPORTANT]
> Including real engineering bottlenecks encountered and solved during hardware testing significantly strengthens the *Implementation & Challenges* chapter of a project report. Below are the five major technical issues resolved in ARGUS v2.0.

1. **Eliminating Browser 6-Connection HTTP/1.1 Exhaustion on Multi-Camera Grids:**  
   - *Problem:* Standard web dashboards render MJPEG streams via `<img src="http://host:8000/api/cameras/camX/stream.mjpg">`. All Chromium and WebKit browsers enforce a strict **6 concurrent HTTP/1.1 connections per origin** limit. With 6 camera slots open, all 6 TCP connections to `:8000` were permanently occupied — causing any 7th camera stream, expanded modal stream, evidence image request, or `POST /api/cameras` REST request to hang indefinitely in `Pending (Stalled)`.  
   - *Solution:* Engineered a binary WebSocket frame transport (`WS /ws/cameras/{camera_id}`) paired with a custom React `<LiveVideoCanvas>` component that decodes incoming `ArrayBuffer` JPEG frames off-main-thread via `createImageBitmap()` and immediately releases GPU/heap memory via `bitmap.close()`. Furthermore, unassigned standby slots in `LIVE` mode render interactive CSS cards consuming **zero** network sockets.

2. **Single-Socket Auto-Discovery for Mobile IP Cameras (`IP Camera Lite for iOS` & Android IP Webcams):**  
   - *Problem:* Mobile IP camera apps typically expose an HTML viewer page on their root URL (e.g., `http://192.168.1.60:8081`) while serving the actual video feed on `/video`, `/live`, `/shot.jpg`, or an embedded `ws://` WebSocket — and many mobile apps reject or time out if a client holds two TCP connections open simultaneously.  
   - *Solution:* `LatestFrameGrabber._read_http_stream()` reads the root response headers, extracts up to 64 KB of HTML, **closes the initial HTTP socket immediately**, parses `<img/video/source src="...">` and `new WebSocket(...)` endpoints from the HTML, probes candidates sequentially with a fast 2.5s single-socket check, sniffs raw `\xff\xd8` JPEG magic bytes even on headerless streams, and caches `_resolved_url` so subsequent Wi-Fi reconnects jump straight to the working stream endpoint.

3. **Preventing `gc.collect()` Thrashing & Stateful Tracker Resets on an 8 GB Mac:**  
   - *Problem:* Releasing a model back to `AgentPool` after every single frame unpins it immediately; across 6 cameras requesting more than 3 distinct models, `AgentPool` would evict and reload `.pt` weights dozens of times per second (triggering `gc.collect()` + `torch.mps.empty_cache()`), while resetting stateful per-camera trackers (`SpeedAgent`, `SmartTrafficAgent`, `PoseAnomalyAgent`).  
   - *Solution:* Implemented a **5-second cooperative slot lease (`_PIN_LEASE_S = 5.0`)** in `CameraWorker` alongside `IDENTITY_ONLY_MODELS` separation. A camera keeps its active specialist pinned for at least 5 seconds to accumulate multi-frame velocity/pose history, yielding the slot early *only* when `_slot_wait_ts` signals another camera is waiting and the 5-second lease has expired.

4. **Live Groq Model Catalog Adaptation & Dual-Pool Starvation Prevention:**  
   - *Problem:* During live 20-key testing against Groq's production API, `qwen/qwen3.8-27b` delivered `352–880 ms` vision responses, whereas `llama-3.3-70b-versatile` returned `HTTP 404 model_not_found` due to catalog rotation. Additionally, bursty Stage-2 crop verifications during an active police search could starve Stage-1 scene routing if they shared keys.  
   - *Solution:* Partitioned the 20 keys into two isolated `KeyRouter` instances (`router_pool`: 8 keys `#00–#07`; `verify_pool`: 12 keys `#08–#19`) and implemented automatic `HTTP 404 / model_decommissioned / 3x 5xx` failover switching both vision (`qwen/qwen3.8-27b` $\rightarrow$ `meta-llama/llama-4-scout-17b-16e-instruct`) and text query parsing (`llama-3.3-70b-versatile` $\rightarrow$ active vision model) seamlessly at runtime.

5. **macOS ONNX Runtime CoreML Empty-NMS Fix for License Plate Recognition:**  
   - *Problem:* On Apple Silicon macOS, `onnxruntime`'s `CoreMLExecutionProvider` fails on dynamic-shape Non-Maximum Suppression (NMS) tensors inside `Fast-ALPR`'s `yolo-v9-t-384-license-plate-end2end` detector.  
   - *Solution:* `SharedModelHub.get_alpr()` programmatically filters `CoreMLExecutionProvider` out of `detector_providers` while preserving fast CPU ONNX execution for both plate detection and `cct-xs-v2-global-model` OCR.

---

## Part 3: How the Project Is Built (Tech Stack, Directory Layout & Build Pipeline)

### 3.1 Technology Stack Breakdown

| Layer | Technologies & Libraries | Role in Project ARGUS v2.0 |
| :--- | :--- | :--- |
| **Backend Framework** | Python 3.12, **FastAPI**, **Uvicorn** (ASGI) | Asynchronous REST API, lifecycle orchestration (`ArgusRuntime`), static `/evidence` serving, and real-time binary/JSON WebSockets. |
| **Always-On Edge & Specialist CV** | **PyTorch**, **Ultralytics YOLOv8 / YOLO-World**, **OpenCV (`cv2`)**, **NumPy** | Shared `yolov8n.pt` edge sentry + custom domain detectors (`weapon.pt`, `fire_smoke.pt`, `shoplifting.pt`, `yolov8s-worldv2.pt`, speed, traffic, crowd, pose, baggage). |
| **Biometrics & License Plate OCR** | **InsightFace (`buffalo_sc`)**, **Fast-ALPR** (`YOLOv9-t-384` + `CCT-XS-v2`), **ONNX Runtime** | 512-D ArcFace facial embeddings for cross-camera person search and end-to-end license plate localization + OCR. |
| **Cloud VLM & LLM Tier** | **Groq Cloud API** (`httpx.AsyncClient`), **`qwen/qwen3.8-27b`**, **`meta-llama/llama-4-scout-17b-16e-instruct`** | Sub-second Stage-1 scene routing, Stage-2 close-up false-positive filtering, Prompt 4C police query parsing, and Prompt 4D candidate confirmation across 20 pooled API keys. |
| **Video Ingestion** | **OpenCV**, **PyAV (`av` / FFmpeg)**, **`urllib`**, **`websockets`** | Multi-protocol frame grabbing from HTTP MJPEG, HTML camera pages, WebSocket camera streams, RTSP (TCP low-delay), USB/built-in webcams, and looped MP4 clips. |
| **Persistence & Pub/Sub** | **SQLite 3 (WAL Mode)**, **`asyncio.Queue`** | Thread-safe concurrent storage for `events`, `identities`, and `investigations` (`data/argus_demo.db`) + zero-blocking real-time WebSocket event broadcast. |
| **Frontend Dashboard** | **Next.js 14.2 (App Router)**, **React 18**, **TypeScript**, **Tailwind CSS**, **Lucide Icons** | Dark-mode tactical command center with `<canvas>` binary WebSocket video player, native `<dialog>` modals, live telemetry grids, and printable forensic dossier generator. |
| **Hardware Resource Guards** | **`psutil`**, `torch.mps`, `MemoryManager` | Unified-memory monitoring on 8 GB Apple Silicon Macs, dynamic pool slot throttling (`3 -> 2 -> 1`), and thread-pool caps. |

---

### 3.2 Unified Directory Structure

```text
argus_needs_to_be_integrated /
├── start_demo.sh                         # 1-command launcher (builds Next.js if changed, starts FastAPI :8000 & UI :3000)
├── keys.json                             # 20 live Groq API keys (gitignored; split 8 Stage-1 / 12 Stage-2)
├── yolov8n.pt                            # Shared lightweight YOLOv8n backbone (6.5 MB)
├── PROJECTS_ANALYSIS.md                  # Pre-integration analysis of the 3 original repositories
├── ARGUS_COMPLETE_PROJECT_REPORT.md      # Complete plain-language + deep technical report (this file)
│
├── Argus/                                # Reused 18-Model Vision Zoo (weights & domain modules)
│   ├── realtime-weapon-detection/        # models/weapon.pt (Pistol, Rifle, Shotgun, Knife, Grenade)
│   ├── fire-and-smoke-detection/         # models/fire_smoke.pt (fire, smoke)
│   ├── shoplifting-detection/            # models/shoplifting.pt
│   ├── Smart-Traffic-Violation-Detection-System/
│   ├── Vehicle-Speed-Estimation-System/
│   ├── accident-detection/
│   ├── Unattended-Baggage-Detection/
│   ├── Crowd_Density_Estimator/
│   ├── EMERGENCY_VEHICLE_DETECTION/      # yolov8s-worldv2.pt zero-shot emergency vehicles
│   ├── alpr-webcam/
│   ├── face-recognition-live/
│   ├── person-reid-search/               # Includes sample test_feed.mp4 & target_person.jpg
│   ├── person-tracking-live/
│   ├── pose-anomaly-live/
│   ├── traffic-violation-live/
│   ├── vandal-vision/
│   ├── waste-dumping-detection/
│   └── pothole-damage-detection/         # Includes sample_video.mp4
│
├── live-vlm-webui/                       # Python Backend & Unified ARGUS v2.0 Orchestrator Package
│   ├── .venv/                            # Python 3.12 virtual environment (PyTorch, Ultralytics, FastAPI, PyAV, etc.)
│   ├── src/live_vlm_webui/argus/
│   │   ├── config/models.yaml            # Declarative registry of all 18 specialist models & router hints
│   │   ├── vlm/key_router.py             # [NEW] 20-key 2-pool Groq router, retry, quarantine & model fallback
│   │   ├── demo_prompts.py               # [NEW] Prompts 4A (Router), 4B (Verify), 4C (Query Parser), 4D (Confirm)
│   │   ├── edge_yolo.py                  # [NEW] SharedModelHub singletons + Always-On YOLOv8n EdgeLayer + Mock renderer
│   │   ├── camera_worker.py              # [NEW] Multi-protocol LatestFrameGrabber + async per-camera 2-stage pipeline
│   │   ├── event_bus.py                  # [NEW] Canonical EventBus.emit, 10s dedup, JPEG evidence writer, WAL SQLite
│   │   ├── live_search.py                # [NEW] Cross-camera BOLO search (Face 512-D, ReID 96-D, HSV, ALPR, VLM 4D)
│   │   ├── api_server.py                 # [NEW] FastAPI REST + WebSocket video/events/system server (:8000)
│   │   ├── pool.py                       # [REUSED] 3-slot LRU AgentPool with pin protection & idle reaping
│   │   ├── registry.py                   # [REUSED] ModelRegistry & alias canonicalizer
│   │   ├── memory_manager.py             # [REUSED] Dynamic MPS/CUDA/RAM safety margin monitor
│   │   ├── orchestrator.py               # [REUSED] merge_active() hysteresis filter
│   │   ├── scene.py                      # [REUSED] Thumbnail L1 SceneChangeDetector
│   │   ├── agents.py & schemas.py        # [REUSED] BaseAgent, UltralyticsAgent, PythonEntryAgent, Detection, FrameContext
│   │   └── adapters/                     # [REUSED] Specialist Python adapters (speed, smart_traffic, pose, baggage, etc.)
│   └── tests/unit/                       # 28 automated pytest unit & integration tests
│
├── dashboard/                            # [NEW] Next.js 14 Tactical Command Center (:3000)
│   ├── package.json & tsconfig.json
│   └── src/
│       ├── lib/types.ts                  # Shared TypeScript event/system schemas & LAN URL resolvers
│       ├── context/EventStreamContext.tsx # Dual global WebSocket state (/ws/events + /ws/system)
│       ├── components/
│       │   ├── TopNav.tsx                # Live status header, fallback badge, RAM/Pool meters
│       │   └── ModalDialog.tsx           # Native HTML <dialog closedby="any"> accessible modal
│       └── app/
│           ├── page.tsx                  # View 1 (/): 6-Camera Wall + WebSocket <LiveVideoCanvas>
│           ├── events/page.tsx           # View 2 (/events): Real-Time Threat & Suppressed FP Feed
│           ├── investigate/page.tsx      # View 3 (/investigate): Police Search, Timeline & Dossier Export
│           └── system/page.tsx           # View 4 (/system): 3-Slot Pool, 18 Models & 20-Key Health Grid
│
├── scripts/
│   ├── test_keys.py                      # Live parallel health validator for all 20 Groq API keys
│   └── start_rtsp_loops.sh               # Optional MediaMTX + FFmpeg RTSP stream simulator
├── demo_data/                            # Sample MP4 symlinks, suspect_ref.jpg, queries.txt, cameras.example.json
├── data/                                 # Runtime WAL SQLite DB (argus_demo.db) & active_cameras.json (gitignored)
└── evidence/                             # Saved forensic JPEGs: evidence/{camera}/{ts}_{type}[_crop].jpg (gitignored)
```

---

### 3.3 Execution Modes (`LIVE` vs. `MOCK=1`) and Build Pipeline

The entire platform is launched with a single script ([`start_demo.sh`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/start_demo.sh)):

1. **Automatic Low-RAM Frontend Compilation:**  
   Running `next dev` in development mode typically consumes `~650 MB` of resident RAM due to Webpack Watchpack and HMR compilers. To protect 8 GB Macs, `start_demo.sh` checks whether `dashboard/.next/BUILD_ID` is missing or older than any source file in `dashboard/src/`. If changed, it compiles an optimized static production bundle (`npm run build`) and serves it via `NODE_OPTIONS="--max-old-space-size=384" next start -p 3000`, keeping the Next.js server footprint at **`~85 MB` RAM**.
2. **Hardware-Accelerated / 8 GB-Guarded Backend Launch:**  
   Exports `ARGUS_DEVICE=cpu` (or `mps`/`cuda`), `ARGUS_TORCH_THREADS=2`, `ARGUS_MAX_LOADED_MODELS=3`, and `ARGUS_VRAM_SAFETY_MARGIN_MB=900`, launching `uvicorn` on `0.0.0.0:8000`.
3. **Dual Operational Modes:**
   - `./start_demo.sh` (**LIVE Mode, `MOCK=0`**): Uses real PyTorch/Ultralytics/ONNX weights, real 20-key Groq Cloud VLM calls, real SQLite persistence, and persists connected IP/webcam sources in `data/active_cameras.json`.
   - `./start_demo.sh --mock` (**Offline Simulation Mode, `MOCK=1`**): Exercises the **exact same async code paths, EventBus, SQLite tables, and WebSockets** without requiring physical cameras, GPUs, or internet access — rendering 6 animated synthetic camera feeds (including a red car moving across `cam2`/`cam4`, a suspect traversing `cam1 -> cam3 -> cam5`, a fire test on `cam5`, and weapon verification/suppression cycles on `cam6`).

---

## Part 4: Deep Technical Architecture & Subsystem Specifications

*This section provides exhaustive engineering detail, algorithms, schemas, thresholds, and protocol specifications for the Technical Architecture, Methodology, and System Design chapters of your report.*

### 4.1 End-to-End Dataflow & Frame Lifecycle

```mermaid
flowchart TB
    subgraph Ingest["1. Per-Camera Threaded Ingestion (LatestFrameGrabber)"]
        SRC["Stream Source (HTTP MJPEG / WS / RTSP / Webcam / MP4)"]
        DS["Capture & Downscale (Width <= 640px, INTER_AREA)"]
        BUF["Single-Slot Latest Frame Buffer (Drops Stale Frames)"]
        SRC --> DS --> BUF
    end

    subgraph FastVideo["2. Non-Blocking Video Broadcast Loop"]
        OVL["Overlay Renderer (Cached Edge + Specialist Boxes)"]
        JPG["Async JPEG Encoder (Quality 72, ~25-35 KB)"]
        WSVID["WS /ws/cameras/{id} Binary Push"]
        CANVAS["Next.js <LiveVideoCanvas> (createImageBitmap -> bitmap.close)"]
        BUF --> OVL --> JPG --> WSVID --> CANVAS
    end

    subgraph EdgeGate["3. Edge Sentry & 4-Trigger Gating (Every 2nd Frame)"]
        YOLO["SharedModelHub YOLOv8n (imgsz=480, conf=0.30)"]
        GATE{"Stage-1 Gate Triggered? (Count Delta | L1 Diff > 0.18 | 20s Heartbeat | Search Candidate)"}
        BUF --> YOLO --> GATE
    end

    subgraph Stage1["4. Stage-1 VLM Scene Router (Slow Loop)"]
        KP1["KeyRouter: router_pool (8 Groq Keys #00-#07)"]
        VLM1["Qwen 3.8 27B (768px JPEG, max_tokens=300, JSON)"]
        VAL["ModelRegistry Whitelist & Hysteresis (merge_active, cap=3)"]
        GATE -->|"Yes (Async Task)"| KP1 --> VLM1 --> VAL
    end

    subgraph Specialists["5. Dynamic Specialist Pool (Fast Loop)"]
        POOL["AgentPool (3-Slot LRU + 5s Lease + MemoryManager)"]
        DET["Active Specialist Detectors (Weapon, Fire, Speed, Traffic, Pose, etc.)"]
        VAL --> POOL --> DET
    end

    subgraph Stage2["6. Stage-2 VLM Crop Verification"]
        CROP["Context-Padded Crop (pad=30%, or Full Frame if <3% Area)"]
        KP2["KeyRouter: verify_pool (12 Groq Keys #08-#19)"]
        VLM2["Qwen 3.8 27B Verify (Static 4B or Dynamic Prompt, max_tokens=150)"]
        DET -->|"conf >= spec.min_confidence"| CROP --> KP2 --> VLM2
    end

    subgraph Search["7. Cross-Camera Police Search (LiveSearchEngine)"]
        PRE["HSV Color Pre-Filter | InsightFace 512-D | 96-D Spatial HSV ReID | Fast-ALPR"]
        VLM4D["Prompt 4D VLM Crop Confirm (via verify_pool)"]
        YOLO -->|"If Investigation Active"| PRE --> VLM4D
    end

    subgraph Bus["8. Unified EventBus & Storage"]
        EVJPEG["Save Dual Evidence JPEGs (evidence/{cam}/{ts}_{type}[_crop].jpg)"]
        DEDUP["EventBus.emit() -> 10s Sliding-Window Deduplicator"]
        SQL["WAL SQLite Store (events, identities, investigations)"]
        WSEV["WS /ws/events Real-Time UI Push"]
        VLM2 -->|"confirmed=true (threat) OR false (suppressed)"| EVJPEG
        VLM4D -->|"match=true (search_match / identity_sighting)"| EVJPEG
        EVJPEG --> DEDUP --> SQL
        DEDUP --> WSEV
    end
```

#### Frame-to-Alert Asynchronous Sequence Diagram

```mermaid
sequenceDiagram
    participant Cam as "IP Camera / Phone (:8081)"
    participant Grab as "LatestFrameGrabber (Thread)"
    participant Work as "CameraWorker (Asyncio)"
    participant UI as "Next.js Canvas (WS)"
    participant Edge as "EdgeLayer (YOLOv8n)"
    participant S1 as "Groq Stage-1 (router_pool)"
    participant Pool as "AgentPool (3-Slot LRU)"
    participant S2 as "Groq Stage-2 (verify_pool)"
    participant Bus as "EventBus + SQLite"

    Cam->>Grab: Stream raw frame (1080p MJPEG / WS / RTSP)
    Grab->>Grab: Resize <= 640px & overwrite _frame (seq++)
    Work->>Grab: Poll latest() -> (seq, frame)
    Work->>UI: Encode annotated JPEG -> WS /ws/cameras/{id} (Never blocked!)
    par Async Edge & Gating
        Work->>Edge: analyze(frame, imgsz=480) in ThreadPool
        Edge-->>Work: EdgeSnapshot (persons, vehicles, objects)
        Work->>S1: Triggered! 768px JPEG + Prompt 4A (Key #0..7)
        S1-->>Work: JSON {description, model_name: ["realtime-weapon-detection"], verify}
        Work->>Work: Canonicalize against models.yaml + merge_active()
    and Async Fast-Loop Specialist Inference
        Work->>Pool: acquire("realtime-weapon-detection", cam_id) [5s Lease]
        Pool-->>Work: Loaded UltralyticsAgent (weapon.pt)
        Work->>Work: infer(frame) -> Detection("Pistol", conf=0.81, bbox)
        Work->>S2: 30%-padded crop + Static Weapon Prompt 4B (Key #8..19)
        S2-->>Work: JSON {"confirmed": true, "reason": "Real handgun held in hand"}
        Work->>Bus: Save evidence JPEGs + EventBus.emit(kind="threat", severity="critical")
        Bus->>UI: Broadcast JSON over WS /ws/events -> Red Tile Flash!
    end
```

---

### 4.2 Multi-Protocol Non-Blocking Video Ingestion (`LatestFrameGrabber`)

Implemented in [`camera_worker.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/camera_worker.py#L102-L450), each `CameraWorker` owns one daemon `LatestFrameGrabber` thread (`grabber-{camera_id}`).

#### Key Design Mechanics
1. **Queue-Free Latest-Frame Overwrite Semantics:**  
   Traditional `queue.Queue` video pipelines accumulate multi-second latency whenever downstream AI inference slows down. `LatestFrameGrabber` uses a mutex-protected **single-frame slot** (`self._frame`, `self._seq`). Every newly decoded frame immediately overwrites `self._frame` and increments `self._seq`, guaranteeing `0 ms` queuing lag.
2. **Immediate Capture-Time Downscaling (`max_width = 640`):**  
   A raw $1920 \times 1080$ BGR frame occupies $1920 \times 1080 \times 3 \approx 6.22\text{ MB}$. Downscaling on arrival to $640 \times 360$ via `cv2.INTER_AREA` reduces per-frame memory to **$0.69\text{ MB}$** — a **$9\times$ reduction** in memory bandwidth and downstream OpenCV/NumPy copy cost without sacrificing YOLO or VLM accuracy.
3. **Seven Supported Stream Protocols:**
   - **HTTP / HTTPS Multipart MJPEG (`multipart/x-mixed-replace`):** Custom bounded-buffer (`1.5 MB` max) reverse SOI/EOI byte scanner (`buf.rfind(b"\xff\xd9")` paired with `buf.rfind(b"\xff\xd8", 0, eoi)`). If multiple JPEGs arrive in one TCP read, older JPEGs in the buffer are discarded immediately and only the newest complete JPEG is decoded.
   - **HTTP Root HTML Auto-Discovery (iOS & Android IP Camera Apps):** When a user enters a bare root URL like `http://192.168.1.60:8081` (*IP Camera Lite for iOS*, *Android IP Webcam*, *DroidCam*), `_read_http_stream()` reads up to 64 KB of HTML, **closes the initial HTTP socket first** (preventing single-client mobile server deadlocks), extracts `<img/video/source src="...">` and `new WebSocket(...)` URLs via regex, probes standard endpoints (`/video`, `/live`, `/stream`, `/mjpeg`, `/videofeed`, `/mjpegfeed`, `/cam.mjpg`, `/shot.jpg`, plus `/ws`), and caches the winning endpoint in `self._resolved_url` for instant reconnection.
   - **Headerless Raw MJPEG Sniffing:** If an embedded/mobile HTTP server omits `multipart` from `Content-Type`, the grabber peeks the first `16 KB` on the already-open socket for JPEG SOI magic bytes (`\xff\xd8`) before falling back to FFmpeg/PyAV.
   - **HTTP Snapshot Polling (`/shot.jpg`):** Automatically detected via `Content-Type: image/jpeg` and polled smoothly at ~12 FPS (`85 ms` target cycle).
   - **WebSocket Camera Streams (`ws://` / `wss://`):** Connects via `websockets.sync.client.connect`, decoding raw binary JPEG frames, binary MJPEG chunks, or JSON/data-URL base64 frames (`{"image"|"frame"|"data"|"jpeg": "..."}`).
   - **External WebSocket Push (`push://{camera_id}` via `WS /ws/ingest/{camera_id}`):** Allows external mobile browsers or edge scripts to push binary JPEG or base64 frames directly into `push_external_frame()`.
   - **RTSP (`rtsp://`) & HLS/HTTP Video via PyAV + OpenCV Fallback:** Uses PyAV (`av.open`) with `rtsp_transport=tcp`, `fflags=nobuffer`, `flags=low_delay`, `max_delay=500000` (500 ms), and `stimeout=5000000`, falling back to `cv2.VideoCapture(..., cv2.CAP_FFMPEG)` with `CAP_PROP_BUFFERSIZE=1`, plus native FPS-paced infinite looping for local `.mp4` scenario files.
4. **Exponential Backoff Auto-Reconnection:**  
   Stream drops (such as a phone screen briefly locking) trigger automatic reconnection with bounded exponential backoff (`0.5s -> 0.85s -> 1.45s -> ... -> max 4.0s`). If a cached `_resolved_url` fails twice consecutively, it resets to re-run full HTML/endpoint discovery.

---

### 4.3 Shared Model Hub & Always-On Edge Sentry (`SharedModelHub` & `EdgeLayer`)

Implemented in [`edge_yolo.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/edge_yolo.py), `SharedModelHub` enforces **zero duplicate backbone weights** across the entire Python process:

1. **Process-Wide Thread & Singleton Governance:**
   - Sets `cv2.setNumThreads(1)` and `torch.set_num_threads(2)` at import time so OpenMP/MKL thread pools do not spawn $6 \times 8 = 48$ threads across 6 cameras.
   - Hosts thread-safe lazy singletons for:
     - **`yolov8n.pt`** (`SharedModelHub.predict_yolo_n`, serialized under `_infer_lock` inside `torch.inference_mode()`). Reused simultaneously by `EdgeLayer`, `SpeedAgent`, `SmartTrafficAgent`, `Crowd_Density_Estimator`, and `PersonReIDAgent`.
     - **`InsightFace buffalo_sc`** (`SharedModelHub.get_face_app`, `CPUExecutionProvider`, `det_size=(320, 320)`).
     - **`Fast-ALPR`** (`SharedModelHub.get_alpr`, `yolo-v9-t-384-license-plate-end2end` + `cct-xs-v2-global-model`, excluding `CoreMLExecutionProvider`).
2. **Always-On `EdgeLayer` Execution:**
   - Runs in a dedicated 2-worker `ThreadPoolExecutor` (`argus-edge-yolo`) every `edge_stride = 2` frames per camera using **drop-if-busy** scheduling (`if not self._edge_busy`) — meaning slow inference simply skips an intermediate frame rather than building a backlog.
   - Executes `yolov8n.pt` at `imgsz=480, conf=0.30` and partitions detections into an `EdgeSnapshot`:
     - **`persons`**: COCO class `0` (`person`) $\rightarrow$ updates `person_count`.
     - **`vehicles`**: COCO classes `{1: bicycle, 2: car, 3: motorcycle, 5: bus, 7: truck}` $\rightarrow$ updates `vehicle_count`.
     - **`objects`**: Surveillance-relevant COCO objects `{24: backpack, 25: umbrella, 26: handbag, 28: suitcase, 39: bottle, 43: knife, 67: cell phone}` (used for unattended baggage, weapon false-positive context, and missing-object searches).

---

### 4.4 Four-Condition Stage-1 VLM Gating Engine

To minimize Groq API token consumption while maintaining instant responsiveness, [`CameraWorker._should_trigger_stage1()`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/camera_worker.py#L798-L819) invokes the Stage-1 VLM **only** when:
1. No Stage-1 request is currently in flight for that camera (`_stage1_task.done()`), **AND**
2. At least `min_route_gap_s = 2.5s` has elapsed since the camera's last route call (debounce guard), **AND**
3. **At least one** of the following four triggers holds:
   - **Trigger A (Initial Boot or Heartbeat Expiry):** `_last_route_ts == 0` or `(now - _last_route_ts) >= 20.0s`. Guarantees periodic scene re-evaluation even during slow, gradual changes (e.g., smoke slowly filling a room).
   - **Trigger B (Entity Count Delta):** `(edge.person_count, edge.vehicle_count) != _routed_counts`. Fires immediately when a person or vehicle enters or leaves the camera's field of view.
   - **Trigger C (Visual Scene Difference):** `SceneChangeDetector.changed(frame)` ([`scene.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/scene.py)) downsamples the frame to a $64 \times 36$ grayscale thumbnail and computes the normalized mean absolute pixel difference ($L_1$ distance $\in [0, 1]$) against the last routed thumbnail, firing when $\Delta L_1 \ge 0.18$.
   - **Trigger D (Active Police Investigation Candidate):** An investigation is active in `LiveSearchEngine`, `has_candidate(camera_id, edge)` detects a matching target class (`person`, `vehicle`, or `object`) on this camera, and $\ge 6.0\text{s}$ has elapsed since the last route.

---

### 4.5 20-Key Two-Pool Groq VLM Router (`KeyRouter` & `GroqVLMService`)

Implemented in [`vlm/key_router.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/vlm/key_router.py), the VLM layer manages 20 Groq API keys (`keys.json` or `GROQ_KEYS`) across two isolated `KeyRouter` pools:

```mermaid
stateDiagram-v2
    [*] --> Healthy: Key loaded from keys.json
    Healthy --> Healthy: HTTP 200 OK (record latency & tokens, prune >60s calls)
    Healthy --> ShortCooldown: x-ratelimit-remaining-requests <= 1 OR remaining-tokens <= 600
    Healthy --> RateLimited429: HTTP 429 Too Many Requests
    RateLimited429 --> Healthy: Cooldown expires (Retry-After header or 20s default)
    ShortCooldown --> Healthy: Preemptive cooldown expires (2s - 6s)
    Healthy --> DeadQuarantine: HTTP 401 Unauthorized / 403 Forbidden
    DeadQuarantine --> [*]: Excluded for remainder of session
```

#### 1. Dual-Pool Partitioning (`split_key_pools`, ratio `0.40 / 0.60`)
- **`router_pool` (Keys `#00` to `#07` — 8 keys):** Dedicated exclusively to Stage-1 Scene Routing (`route_scene`).
- **`verify_pool` (Keys `#08` to `#19` — 12 keys):** Dedicated to Stage-2 Threat Crop Verification (`verify_crop`), Prompt 4C Police Query Parsing (`parse_police_query`), and Prompt 4D Search Candidate Confirmation (`confirm_search_candidate`).
- *Why 8 / 12?* Verification and active multi-camera search generate bursty, high-priority confirmation calls; giving `verify_pool` 12 isolated keys ensures threat confirmation never starves scene routing and vice versa. (With 20 keys at ~30 RPM/key on Groq's developer tier, ARGUS sustains up to **~600 VLM calls/minute** cleanly.)

#### 2. Three-Step `acquire(camera_id)` Selection Algorithm
Inside an async mutex (`self._lock`), `KeyRouter.acquire(camera_id)` prunes timestamps older than `60.0s` from every key's `calls_1m` deque and selects:
1. **Sticky Key Preference:** Computes deterministic slot `(camera_number - 1) % pool_size` (or `CRC32(camera_id) % pool_size`). If that camera's sticky key is healthy (`not dead` and `now >= cooldown_until`), it is selected immediately — maximizing cache locality and giving predictable key spread across `cam1..cam6`.
2. **Least-Loaded Healthy Spillover:** If the sticky key is cooling down, chooses the healthy key minimizing `(len(calls_1m), last_ok, key_index)` (fewest calls in the trailing 60 seconds).
3. **Bounded Asynchronous Cooldown Wait:** If every alive key in the pool is currently cooling down, releases the lock and `await asyncio.sleep(min(earliest.cooldown_until - now, 3.0))` (capped at `max_wait_s = 3.0s`), then retries acquisition without ever blocking the video event loop.

#### 3. Header Telemetry, Instant Cross-Key Retry & Model Fallback
- **On `HTTP 429`:** Parses `retry-after` (supporting seconds or duration strings like `"2.5s"`, `"1m3s"`, default `20.0s`), sets `cooldown_until = now + retry_after`, and **immediately retries the exact same VLM request on a freshly acquired healthy key** (up to `3` attempts).
- **On `HTTP 401 / 403`:** Marks `key.dead = True` with `dead_reason = "HTTP 401/403"` for the session and retries on another key.
- **Preemptive Header Throttling:** Reads `x-ratelimit-remaining-requests` and `x-ratelimit-remaining-tokens` on every `HTTP 200` response; if remaining requests $\le 1$ or remaining tokens $\le 600$, applies a short preemptive cooldown (`1.5s–4.0s` or parsed `x-ratelimit-reset-*`) *before* hitting a 429 error.
- **Automatic Vision & Parser Model Failover:**
  - Primary Vision Model: **`qwen/qwen3.8-27b`**.
  - Fallback Vision Model: **`meta-llama/llama-4-scout-17b-16e-instruct`**.
  - If the primary model returns `HTTP 404`, `"model_not_found"`, `"decommissioned"`, or `3` consecutive `5xx` server errors, `GroqVLMService` automatically flips `self.fallback_active = True`, switches all subsequent calls to the fallback model, and illuminates the amber **`Fallback Model`** badge in the Next.js top navigation bar.
- **Latency & Token Optimization:** Images are resized before base64 encoding (`768px` max edge JPEG Q75 for Stage 1; `512px` max edge JPEG Q80 for Stage 2 crops), `response_format={"type": "json_object"}` forces structured JSON output, `temperature=0.1`, and `max_tokens` is strictly capped (`300` for Stage 1, `150` for Stage 2, `220` for 4C).

---

### 4.6 Two-Stage Prompt Engineering & Hallucination Guardrails

All prompts are centralized in [`demo_prompts.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/demo_prompts.py):

1. **Prompt 4A — Stage-1 Scene Router (Auto-Generated from `models.yaml`):**
   ```text
   You are the scene router of a surveillance system. Look at the image.
   Return ONLY JSON:
   {
    "description": "<one sentence about the scene>",
    "people": <int>, "vehicles": <int>,
    "model_name": ["<up to 3 names from the list below>"],
    "verify": {"<model_name>": "<one short yes/no question to confirm this specific threat in a close-up>"}
   }
   Choose only models relevant to what you SEE. If nothing needs a specialist, return an empty list.
   Available models:
   - Crowd_Density_Estimator - large gatherings, dense crowds, congestion of people, stampede risk
   ... (all 18 models auto-injected from models.yaml)
   ```
   *Hallucination Guardrail:* Every model string returned by the VLM is passed through `ModelRegistry.canonicalize(name)`. Any hallucinated or unknown model name not present in `models.yaml` is rejected and logged before reaching `AgentPool`.

2. **Prompt 4B — Stage-2 Threat Crop Verifier (Static Precision + Dynamic Fallback):**
   - High-false-positive threat domains use strict **Static Verify Prompts** engineered to reject common visual lookalikes:
     - **Weapon:** `'Is a real firearm or knife clearly visible and held or carried? Toys, phones and tools are NOT weapons. JSON {"confirmed":bool,"reason":str}'`
     - **Fire/Smoke:** `'Is there real visible fire or smoke (not a screen, lamp or steam)? JSON {"confirmed":bool,"reason":str}'`
     - **Accident:** `'Is there a vehicle collision or overturned vehicle? JSON {"confirmed":bool,"reason":str}'`
     - **Unattended Baggage:** `'Is a bag left alone with no person close to it? JSON {"confirmed":bool,"reason":str}'`
     - **Shoplifting:** `'Is a person hiding merchandise in clothing or bag? JSON {"confirmed":bool,"reason":str}'`
   - For all other specialist models (e.g., `Vehicle-Speed-Estimation-System`, `Smart-Traffic-Violation-Detection`, `pose-anomaly-live`, `Crowd_Density_Estimator`), `get_stage2_verify_prompt()` wraps the scene-specific `verify[model_name]` yes/no question generated dynamically by Stage 1 (or the model's `router_hint` if omitted) with `'Return ONLY JSON {"confirmed":bool,"reason":str}'`.

3. **Prompt 4C — Police Natural-Language Query Parser:**
   ```text
   Convert this police request into JSON:
   {"targets":[{"kind":"vehicle|person|object","color":str|null,"type":str|null,"clothing":str|null,"plate":str|null,"extra":str|null}],
    "needs_face_match":bool}
   Request: "{{query}}"
   ```

4. **Prompt 4D — Live Search Candidate Confirmation:**
   ```text
   Does this crop match: {{target description}}? Be strict about color and type.
   JSON {"match":bool,"confidence":0-1,"reason":str}
   ```

---

### 4.7 Dynamic 18-Model Registry, Hysteresis & 3-Slot LRU `AgentPool`

#### Complete Catalog of the 18 Registered Models (`config/models.yaml`)

| # | Canonical Model Name | Kind | Weights / Adapter Class | Stateful | Severity | Min Conf | Primary Surveillance Role |
| :- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| 1 | `realtime-weapon-detection` | `ultralytics` | `models/weapon.pt` | No | `critical` | `0.45` | Firearms (`Pistol`, `Rifle`, `Shotgun`), `Knife`, `Grenade` |
| 2 | `fire-and-smoke-detection` | `ultralytics` | `models/fire_smoke.pt` | No | `critical` | `0.35` | Active flames and early smoke plumes |
| 3 | `accident-detection` | `python` | `AccidentAgent` | **Yes** | `critical` | `0.25` | Vehicle collisions, crashes, overturned cars |
| 4 | `Unattended-Baggage-Detection` | `python` | `BaggageAgent` | **Yes** | `critical` | `0.25` | Abandoned bags/packages with owner-distance dwell timer |
| 5 | `pose-anomaly-live` | `python` | `PoseAnomalyAgent` | **Yes** | `critical` | `0.25` | `FALL_DETECTED`, `FIGHT_STANCE`, `SUSPICIOUS_GAIT` |
| 6 | `Smart-Traffic-Violation-Detection` | `python` | `SmartTrafficAgent` | **Yes** | `warning` | `0.25` | Helmet violations, red-light jumping, wrong-way driving |
| 7 | `traffic-violation-live` | `python` | `TrafficViolationLiveAgent` | **Yes** | `warning` | `0.25` | Junction stop-line and lane violations |
| 8 | `Vehicle-Speed-Estimation-System` | `python` | `SpeedAgent` | **Yes** | `warning` | `0.25` | Multi-frame centroid displacement vehicle speed estimation |
| 9 | `Crowd_Density_Estimator` | `ultralytics` | `yolov8n.pt` (`crowd_grid`) | No | `warning` | `0.25` | $3 \times 3$ zone density (`crowd_high` $\ge 10$, `crowd_critical` $\ge 20$) |
| 10 | `shoplifting-detection` | `ultralytics` | `models/shoplifting.pt` | No | `warning` | `0.45` | Merchandise concealment in retail environments |
| 11 | `vandal-vision` | `python` | `VandalAgent` | No | `warning` | `0.25` | Property damage (`GRAFFITI`, `SPITTING`) |
| 12 | `face-recognition-live` | `python` | `FaceRecognitionAgent` | No | `warning` | `0.25` | Biometric face identification (`InsightFace`) |
| 13 | `alpr-webcam` | `python` | `ALPRAgent` | No | `info` | `0.25` | Automatic License Plate Recognition (`Fast-ALPR`) |
| 14 | `person-reid-search` | `python` | `PersonReIDAgent` | No | `info` | `0.25` | Cross-camera body appearance re-identification |
| 15 | `person-tracking-live` | `python` | `PersonTrackingAgent` | **Yes** | `info` | `0.25` | Multi-object person trajectory tracking |
| 16 | `EMERGENCY_VEHICLE_DETECTION` | `ultralytics` | `yolov8s-worldv2.pt` | No | `info` | `0.25` | Zero-shot `ambulance`, `fire engine`, `police car` |
| 17 | `waste-dumping-detection` | `ultralytics` | `yolov8n.pt` | No | `info` | `0.35` | Public littering / illegal waste dumping |
| 18 | `pothole-damage-detection` | `ultralytics` | `yolov8n.pt` | No | `info` | `0.35` | Roadway surface potholes and structural cracks |

#### Temporal Hysteresis (`merge_active`) & 5-Second Cooperative Slot Lease
1. **Anti-Flicker Hysteresis (`drop_after_misses = 2`):**  
   If Stage-1 selects `["realtime-weapon-detection"]` at $t=0$ and briefly misses it at $t=5\text{s}$ due to motion blur, `merge_active()` keeps the model active until it is omitted for **2 consecutive Stage-1 evaluations**, capping active models per camera at `3`.
2. **Stateful Isolation (`model@camera_id` vs. `model`):**  
   In `AgentPool.key()`, stateless detectors (`weapon.pt`, `fire_smoke.pt`) share **one loaded instance across all 6 cameras**, whereas `stateful: true` detectors (`SpeedAgent`, `PoseAnomalyAgent`, `BaggageAgent`) are keyed as `model@camera_id` so `cam1`'s vehicle velocity tracks never contaminate `cam2`.
3. **Identity-Model Fast-Loop Bypass (`IDENTITY_ONLY_MODELS`):**  
   `face-recognition-live`, `person-reid-search`, `person-tracking-live`, and `alpr-webcam` are handled on-demand by `LiveSearchEngine` via `SharedModelHub` singletons rather than consuming the 3 precious threat-detector slots in `AgentPool`.
4. **5-Second Cooperative Lease (`_PIN_LEASE_S = 5.0`):**  
   When `CameraWorker` acquires a pool slot, it holds the pin for at least `5.0s`. If a 4th distinct model is requested by another camera while all 3 slots are pinned, `_slot_wait_ts` records the contention timestamp; on its next tick, any camera holding a pin older than `5.0s` cooperatively calls `pool.release()`, allowing smooth LRU rotation without per-frame load/unload thrashing.

---

### 4.8 Stage-2 Visual Verification & False-Positive Suppression

When a fast-loop specialist returns a `Detection` with `det.confidence >= spec.min_confidence` (and `det.label in spec.alert_labels` when specified):
1. **Per-(Camera, Model) Cooldown & Inflight Guard:** Checks `vkey = f"{camera_id}:{model_name}"`. If a Stage-2 verification for `vkey` is already in flight or within its `6.0s` post-trigger cooldown, duplicate triggers are skipped.
2. **Adaptive Crop Extraction:**
   - Extracts a `30%` context-padded crop around `det.bbox` (`crop_with_padding(..., pad_ratio=0.30)`).
   - **Tiny-Object Full-Frame Fallback:** If the bounding box area is `< 3%` of total frame area (`(bw * bh) / (fw * fh) < 0.03`), Stage-2 sends the **full camera frame** instead of a blurry micro-crop so the VLM retains spatial context.
3. **Dual-Outcome Forensic Logging:**
   - **`confirmed == True`:** Emits `kind = "threat"`, `severity = spec.severity` (`critical` or `warning`), saving annotated frame + raw crop to `evidence/{camera}/{ts}_{type}.jpg`.
   - **`confirmed == False`:** Emits `kind = "suppressed"`, `severity = "info"`, saving evidence under `suppressed_{type}` so operators and evaluators can inspect exact proof of **false positives filtered by Stage-2 VLM**.

---

### 4.9 Unified `EventBus`, 10-Second Deduplicator & SQLite WAL Store

Every event across the entire system (Stage-2 threats, suppressed false positives, police search matches, identity sightings, and system startup notifications) passes through **one single function**: `await EventBus.emit(event)` in [`event_bus.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/event_bus.py).

#### 1. Canonical Event JSON Schema (Single Source of Truth)
```json
{
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "ts": "2026-10-30T22:57:12.418+05:30",
  "camera_id": "cam1",
  "kind": "threat | search_match | identity_sighting | system | suppressed",
  "type": "weapon | fire | speeding | red_car | person:Suspect | plate:MH12DE1433 | ...",
  "severity": "info | warning | critical",
  "confidence": 0.87,
  "description": "A black handgun is clearly visible in the person's right hand.",
  "model": "realtime-weapon-detection",
  "evidence": {
    "frame": "/evidence/cam1/20261030_225712_418_weapon.jpg",
    "crop": "/evidence/cam1/20261030_225712_418_weapon_crop.jpg"
  },
  "bbox": [210.0, 140.0, 310.0, 260.0],
  "investigation_id": null,
  "track_id": null,
  "vlm": {
    "stage": 2,
    "model": "qwen/qwen3.8-27b",
    "latency_ms": 384.2,
    "key_index": 11
  },
  "count": 1
}
```

#### 2. 10-Second Sliding-Window Deduplication
For non-system events, `EventBus` maintains a hash map keyed by `(camera_id, kind, type, investigation_id)`. If an identical event fires on the same camera within `dedup_window_s = 10.0s`:
- It **does not** insert a duplicate row or spam new alerts.
- Instead, it atomically increments `count` (`count = 2, 3, ...`) and updates `last_merged_ts` on the existing SQLite record, broadcasting the updated counter to connected UI clients so the event card cleanly displays an **`x2` / `x3`** badge.

#### 3. Thread-Safe WAL SQLite Database Schema (`data/argus_demo.db`)

```mermaid
erDiagram
    INVESTIGATIONS ||--o{ EVENTS : "links via investigation_id"
    INVESTIGATIONS ||--o{ IDENTITIES : "tracks across cameras"

    EVENTS {
        TEXT id PK
        TEXT ts
        TEXT camera_id
        TEXT kind
        TEXT type
        TEXT severity
        TEXT investigation_id FK
        INTEGER count
        TEXT json
    }

    IDENTITIES {
        TEXT identity_id PK
        TEXT investigation_id FK
        TEXT label
        TEXT embeddings_json
        TEXT first_seen
        TEXT last_seen
        TEXT last_camera
        TEXT sightings_json
    }

    INVESTIGATIONS {
        TEXT id PK
        TEXT created
        TEXT status
        TEXT query_text
        TEXT parsed_targets_json
        TEXT reference_images_json
    }
```

`DemoStore` uses thread-local SQLite connections configured with `PRAGMA journal_mode=WAL;` and `PRAGMA synchronous=NORMAL;`, allowing concurrent reads from FastAPI REST handlers while background executor threads commit events without `database is locked` errors.

---

### 4.10 Cross-Camera Live Police Search & Forensic Identity Tracking (`LiveSearchEngine`)

Implemented in [`live_search.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/live_search.py), `LiveSearchEngine` hooks directly into every `CameraWorker`'s `EdgeLayer` output (`on_camera_frame`) whenever an investigation is `active`:

1. **Query Initialization (`start_investigation`):**
   - Calls Prompt 4C via `GroqVLMService.parse_police_query()` (with an offline deterministic regex parser fallback extracting colors, vehicle types, clothing keywords, and alphanumeric plate patterns `[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{3,4}` if offline).
   - Decodes any uploaded reference photos (multipart bytes, base64 data URLs, or file paths) and extracts:
     - **512-D L2-normalized ArcFace embedding** via `SharedModelHub.run_face_analysis()` (`InsightFace buffalo_sc`).
     - **96-D 3-Zone Spatial HSV Body Signature** (`extract_visual_signature_96d`): resizes the person crop to $64 \times 128$, splits vertically into head/upper-torso (`0..42`), lower-torso (`42..85`), and legs (`85..128`), computes normalized `(16 Hue + 8 Saturation + 8 Value) = 32` bins per zone ($32 \times 3 = 96$ floats), and L2-normalizes the vector.

2. **Four Live Per-Camera Matching Pipelines:**
   - **Pipeline A — Vehicle & Missing Object Search:**
     1. Filters `EdgeSnapshot.vehicles` (or `.objects` / `.persons`) matching the requested subtype (e.g., `car`, `motorcycle`, `truck`, `backpack`, `suitcase`).
     2. *Fast HSV Central-ROI Pre-Filter (`color_match_ratio`):* Crops the central $72\%$ of the bounding box (excluding surrounding asphalt/walls) and computes the fraction of pixels falling inside calibrated HSV hue/saturation/value masks (`red`, `blue`, `green`, `yellow`, `orange`, `white`, `black`, `silver/grey`). Candidates with ratio `< 0.08` are rejected locally in `< 0.5 ms` without calling Groq.
     3. *Prompt 4D VLM Confirmation:* Candidates passing HSV pre-filtering are cropped and verified by Groq (`confirm_search_candidate`), emitting `kind = "search_match"` when `match == True` and `confidence >= 0.55`.
   - **Pipeline B — Person Search with Reference Photo (Biometric Face + Body ReID Fallback):**
     1. Runs **only** on cameras where `edge.person_count > 0`.
     2. *Primary Biometric Match:* Runs `InsightFace` on person crops and computes cosine similarity $\cos(\theta) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|\|\mathbf{v}\|}$ against reference 512-D embeddings. Matches above `face_threshold = 0.42` immediately emit `kind = "identity_sighting"` (`severity = "critical"`).
     3. *Occluded/Rear-Angle Body ReID Fallback:* If no face is visible (e.g., suspect walking away from the camera), compares the crop's 96-D 3-zone spatial HSV vector against the reference body signature (`reid_threshold = 0.74`) combined with clothing color ratio, optionally confirming via Prompt 4D.
   - **Pipeline C — Text-Only Person Description Search:**
     - Matches `edge.persons` against parsed clothing colors (`color_match_ratio >= 0.07`) and confirms full clothing/accessory attributes (`"black hoodie carrying red backpack"`) via Prompt 4D VLM crop inspection.
   - **Pipeline D — Fuzzy License Plate Search (`Fast-ALPR`):**
     - Runs `SharedModelHub.run_alpr()` **only** when `edge.vehicle_count > 0` and the active investigation specifies a target `plate` (or `LOG_ALL_PLATES=1`).
     - Strips non-alphanumeric characters and computes dynamic-programming **Levenshtein Edit Distance** against the target plate. Matches with `edit_distance <= 1` (tolerating common 1-character camera motion-blur OCR confusions such as `0` vs `O` or `8` vs `B`) emit `kind = "search_match"`, `type = "plate:<TEXT>"`, `severity = "critical"`.

3. **Cross-Camera Sighting Timeline & Storage Discipline:**
   - Every confirmed person, plate, or vehicle match calls `DemoStore.upsert_identity_sighting()`, merging consecutive sightings on the same camera while appending transitions across cameras (`cam1 22:55:04 -> cam3 22:55:41 -> cam5 22:56:19`).
   - Evidence JPEGs for identities/searches are written to disk **strictly while an investigation is `active`**, preventing unbounded disk growth during normal 24/7 operation.

---

### 4.11 FastAPI Orchestrator API & Next.js 14 Tactical Dashboard

#### Complete Backend API Specification ([`api_server.py`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/live-vlm-webui/src/live_vlm_webui/argus/api_server.py))

| Method / Protocol | Endpoint | Purpose & Payload Summary |
| :--- | :--- | :--- |
| `GET` | `/api/cameras` | Lists live status (`id`, `name`, `url`, `connected`, `error`, `fps`, `person_count`, `vehicle_count`, `active_models`, `description`) for all camera slots. |
| `POST` | `/api/cameras` | Adds or replaces a camera in-place (case-insensitive `id`, auto-picks first empty `mock://` standby slot when `id` omitted, persists to `data/active_cameras.json`). |
| `DELETE` | `/api/cameras/{camera_id}` | Gracefully stops `CameraWorker`, releases pinned `AgentPool` models, and updates saved config. |
| `GET` | `/api/cameras/{camera_id}/snapshot.jpg` | Returns latest annotated 640px JPEG frame immediately (`Cache-Control: no-store`). |
| `GET` | `/api/cameras/{camera_id}/stream.mjpg` | Multipart `x-mixed-replace` MJPEG stream (retained for external VLC / curl / REST clients). |
| `WS` | `/ws/cameras/{camera_id}` | **Primary UI Video Transport:** Pushes sequence-tracked raw binary JPEG frames (`ws.send_bytes`) with zero HTTP/1.1 connection consumption. |
| `WS` | `/ws/ingest/{camera_id}` | Accepts pushed binary JPEG or base64 frames from remote browser/mobile WebSocket camera clients. |
| `GET` | `/api/events` | Queries historical events from SQLite with `?limit=`, `?camera=`, and `?kind=` filters. |
| `WS` | `/ws/events` | Real-time push stream of every `EventBus.emit()` event (new alerts + 10s dedup count merges). |
| `POST` | `/api/investigations` | Accepts `multipart/form-data` (query text + reference photos) or JSON to launch a live cross-camera search. |
| `GET` | `/api/investigations` | Returns the currently active investigation summary (if any). |
| `GET` | `/api/investigations/{inv_id}` | Returns full investigation record, all matched events, and multi-camera `identities` timelines. |
| `POST` | `/api/investigations/{inv_id}/stop` | Terminates an active search and halts search evidence writing. |
| `GET` / `WS` | `/api/system` & `/ws/system` | 1 Hz full telemetry snapshot: cameras, 3-slot `AgentPool` state, all 18 models (`loaded` vs `ready`), RAM/MPS pressure, and 20-key Groq health stats. |
| `GET` | `/evidence/{camera}/{file}.jpg` | Static file mount serving annotated full-frame and cropped forensic evidence JPEGs. |

#### Frontend Engineering Highlights (`dashboard/src/`)
1. **Zero-Leak Binary WebSocket `<LiveVideoCanvas>` ([`src/app/page.tsx`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/dashboard/src/app/page.tsx#L49-L163)):**
   - Performs an instant `/snapshot.jpg` first-paint fetch (`< 50 ms`) while opening `WS /ws/cameras/{id}` (`binaryType = "arraybuffer"`).
   - Drops frames if a previous decode is still running (`if (decoding) return`) or if the browser tab is hidden (`document.hidden`), decodes off-thread via `createImageBitmap(blob)`, paints onto `<canvas>`, and calls `bitmap.close()` inside a `finally` block so GPU texture memory never accumulates over hours of operation.
2. **Native HTML `<dialog closedby="any">` Modals ([`src/components/ModalDialog.tsx`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/dashboard/src/components/ModalDialog.tsx)):**
   - Uses modern native `<dialog>` top-layer rendering (`showModal()`) with built-in Escape key handling, backdrop light-dismiss (`closedby="any"`), and zero z-index stacking bugs.
3. **Self-Contained Forensic Police Dossier Exporter ([`src/app/investigate/page.tsx`](file:///Users/falcon/Downloads/argus_needs_to_be_integrated%20/dashboard/src/app/investigate/page.tsx)):**
   - Generates a clean, court/report-ready HTML document containing case ID, timestamp, parsed BOLO targets, reference photos, ordered cross-camera movement timeline (`cam1 -> cam3 -> cam5`), and embedded evidence crops — supporting both direct `.html` download and one-click browser Print-to-PDF.

---

### 4.12 8 GB Apple Silicon Unified-Memory Engineering

Running 6 concurrent video pipelines + YOLOv8n + 18 specialist detectors + Face Recognition + ALPR + Next.js on an **8 GB unified-memory Mac** without swap death or OOM crashes required seven coordinated memory safeguards:

| # | Safeguard | Implementation Location | Quantified Impact |
| :- | :--- | :--- | :--- |
| 1 | **640px Capture Downscaling** | `downscale_frame()` in `camera_worker.py` | Cuts per-frame BGR buffer from `6.22 MB` (1080p) to `0.69 MB` ($9\times$ reduction). |
| 2 | **Single-Frame Overwrite + Single 30 KB JPEG Buffer** | `LatestFrameGrabber` & `CameraWorker._latest_jpeg` | Eliminates multi-frame queues; total video buffer across 6 cameras stays `< 5 MB`. |
| 3 | **Process-Wide `SharedModelHub` Singletons** | `SharedModelHub` in `edge_yolo.py` | `yolov8n.pt`, `InsightFace buffalo_sc`, and `Fast-ALPR` load **once** globally instead of $6\times$. |
| 4 | **3-Slot Hard Cap + Dynamic Pressure Throttling** | `AgentPool` (`max_loaded=3`) + `MemoryManager` | Scales max loaded specialists `3 -> 2 -> 1` automatically if free RAM drops below `900 MB` safety margin, flushing `gc.collect()` + `torch.mps.empty_cache()` on eviction. |
| 5 | **5-Second Slot Lease & Identity Bypass** | `_acquire_infer_release()` in `camera_worker.py` | Prevents per-frame load/unload memory churn while keeping Face/ALPR/ReID out of pool slots. |
| 6 | **1 FPS Standby Slots + Thread Caps** | `LatestFrameGrabber._loop_mock()` & `torch.set_num_threads(2)` | Unassigned standby slots use `~0%` CPU; OpenCV (`1` thread) + PyTorch (`2` threads) prevent thread-arena RAM bloat. |
| 7 | **Pre-Built Next.js Production Server + `bitmap.close()`** | `start_demo.sh` (`--max-old-space-size=384`) & `<LiveVideoCanvas>` | Next.js uses `~85 MB` RSS (vs `~650 MB` in `next dev`); browser canvas leaks `0 MB/hour`. |

---

### 4.13 Verification Suite & Live Performance Metrics

1. **Automated Test Suite (`28/28` Passing Pytest Tests):**
   - `test_key_router.py`: Verifies 20-key loading, `8/12` pool split, sticky camera routing, least-calls-in-60s spillover, `429 Retry-After` instant cross-key retry, `401/403` dead-key quarantine, and `qwen/qwen3.8-27b` $\rightarrow$ `llama-4-scout` fallback.
   - `test_step2_camera_worker.py`: Verifies HTTP IP camera HTML $\rightarrow$ `/video` MJPEG auto-discovery, HTML $\rightarrow$ `ws://` WebSocket phone camera auto-discovery, real `YOLOv8n` + real `weapon.pt`/`fire_smoke.pt`/`SmartTraffic`/`Speed`/`Crowd` pool cycling ($\le 3$ loaded, Python RSS `< 1,200 MB`), 6-camera concurrent Stage-1/Stage-2 execution, and 10-second `EventBus` deduplication.
   - `test_step3_api_server.py`: Verifies all FastAPI REST routes, `/ws/system`, `/ws/events`, `/ws/cameras/{id}` binary JPEG streaming, `/ws/ingest/{id}` pushed camera frames, case-insensitive `"Cam1"` $\rightarrow$ `"cam1"` in-place slot replacement, LIVE standby auto-slot assignment, and SQLite/evidence serving.
   - `test_step5_live_search.py`: Verifies Prompt 4C parsing, `"red car"` HSV + Prompt 4D cross-camera vehicle search, `InsightFace` + 96-D ReID 3-camera suspect movement timeline (`cam1 -> cam3 -> cam5`), fuzzy Levenshtein $\le 1$ ALPR matching, and evidence-only-when-active discipline.
   - `test_step7_dry_run_checklist.py`: Full pre-demo system dry run + Next.js production build verification (`0` TypeScript/lint errors across all routes).

2. **Measured Live Hardware & Cloud Benchmarks (MacBook 8 GB Unified Memory + 20 Live Groq Keys + iOS IP Camera):**
   - **Groq 20-Key Pool Health:** `20 / 20` keys verified `HEALTHY` (`rem_req = 999` per key).
   - **Stage-1 Scene Routing Latency (`qwen/qwen3.8-27b`):** `352 ms – 880 ms` end-to-end over HTTPS.
   - **Stage-2 Crop Verification Latency:** `~340 ms – 650 ms` (isolated on 12-key `verify_pool`).
   - **Prompt 4C Query Parsing Latency:** `~356 ms`.
   - **Backend Python Resident Memory (RSS):** `~420 MB – 680 MB` under active multi-camera load (well inside the 8 GB unified memory budget).
   - **Next.js Production Server Memory (RSS):** `~85 MB`.
