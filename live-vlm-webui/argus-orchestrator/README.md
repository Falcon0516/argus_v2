# ARGUS Orchestrator (prototype v0.1)

A small, dependency-light Python orchestrator that replaces the OpenCLAW agent framework for the
**scene-routing → on-demand detection** path of Project ARGUS.

```
camera frame ──► Scene Router (VLM) ──► decision {description, model_name[≤3]}
                                              │ validated against the registry
                                              ▼
                       Agent Pool  (lazy spawn · LRU evict · max N loaded · per-camera state)
                                              │
                      active agents run in parallel on the fast loop
                                              ▼
                      detections ─► alert filter ─► EventSink (JSONL · callbacks → NATS/Telegram later)
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                                   # 47 tests, no GPU / weights / VLM needed
python examples/demo_offline.py                       # watch models spawn, linger, evict
python -m argus vlm-check                             # is the VLM backend reachable and answering in router JSON?
python -m argus models                                # registry + which weights exist on disk
python -m argus prompt                                # the router prompt generated from the registry
python -m argus image photo.jpg --mock-vlm --mock-agents          # offline, no VLM, no weights
python -m argus image photo.jpg                                    # real VLM, real agents
python -m argus stream --source rtsp://... --camera-id cam-01      # live stream
python -m argus stream                                             # every camera in settings.yaml
```

## Configure

| File | What it controls |
|---|---|
| `config/settings.yaml` | VLM endpoint, pool size, routing cadence, hysteresis, cameras |
| `config/models.yaml` | The 18 models: router hint, how to build the agent, alert rules |

1. Put your 18 model project folders under `./models/` (or change `paths.models_root`). Weight paths in
   `models.yaml` follow your overview doc (e.g. `realtime-weapon-detection/models/weapon.pt`).
2. **VLM backend.** live-vlm-webui is only a web UI in front of an OpenAI-compatible server (Ollama `:11434/v1`,
   vLLM `:8000/v1`, SGLang `:30000/v1`, or the NVIDIA API Catalog). ARGUS calls that **same backend directly** -
   never the WebUI's `:8090` port. Set `vlm.base_url` / `vlm.model` in `settings.yaml`, or leave both as `auto`
   to detect a local backend and pick a vision model (same approach as the WebUI). For NVIDIA's hosted API
   use `https://integrate.api.nvidia.com/v1` and export the key in `VLM_API_KEY`.
   Run `python -m argus vlm-check` to confirm the backend replies in the router's JSON format.
   Reasoning VLMs that emit `<think>` blocks are handled; keep `vlm.max_tokens` generous (default 512) so the
   reasoning does not cut off the JSON.
3. `python -m argus models` shows `weights MISSING` for anything not found.

## How it works

* **Router** (`router.py`): sends one downscaled frame + the generated system prompt to the VLM, then parses
  the reply defensively (code fences, chatter, wrong case, duplicates, >3 picks, invented names). A
  hallucinated model name can never reach the pool. Failures return a decision with `.error`, never an exception.
* **Two-speed loop** (`orchestrator.py`): routing runs in the background every `router_interval_s`, or sooner
  when the scene changes (cheap thumbnail diff), and never blocks inference. Active agents run on every
  `agent_stride`-th frame, in parallel, with a per-agent timeout.
* **Hysteresis**: new picks activate immediately; a model missing from the latest decision lingers until it
  is missing `drop_after_misses` decisions in a row. Prevents load/unload thrash when the VLM flickers.
* **Pool** (`pool.py`): `max_loaded_models` hard cap, LRU eviction of unpinned agents, idle reaping, failed-load
  backoff. Stateless models are shared across cameras; stateful ones (tracking, pose buffers, baggage timers)
  get one instance per camera and are `reset()` when re-activated.
* **Events** (`events.py`): per-model `severity`, `min_confidence`, `alert_labels`; de-duplicated with a
  cooldown (critical alerts use a 3x shorter one); appended to `logs/events.jsonl`.

## Current status - read this

| Part | State |
|---|---|
| Router, parsing, prompt generation, pool, hysteresis, events, CLI | Implemented and unit-tested |
| Ultralytics adapter for crowd, emergency vehicle, fire/smoke, weapon, shoplifting, waste, pothole | Implemented, **not tested against your real weights** (none were available here) |
| accident, traffic violation x2, speed, ALPR, face, person-tracking, ReID, pose-anomaly, baggage, vandal-vision | `kind: stub` - load instantly, detect nothing. They need adapters (`docs/WIRING_MODELS.md`) |
| OpenAI-compatible VLM client + backend auto-detect | Matches the backends in live-vlm-webui's `server.py`; tested against a fake local server only, **not yet against a real VLM** - run `vlm-check` |

## Layout

```
argus/            router.py pool.py orchestrator.py events.py registry.py prompts.py scene.py ...
argus/agents/     base.py ultralytics_agent.py external_agent.py simple_agents.py
config/           settings.yaml  models.yaml
tests/            47 tests (parsing, pool, hysteresis, orchestrator, client, adapters)
examples/         demo_offline.py
docs/             PLAN.md  WIRING_MODELS.md
```
