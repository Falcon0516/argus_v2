import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from dataclasses import replace

import numpy as np

from argus.agents import create_agent
from argus.config import VLMSettings
from argus.postprocess import crowd_grid
from argus.router import OpenAICompatVLM, SceneRouter
from argus.schemas import Detection, FrameContext


class _Handler(BaseHTTPRequestHandler):
    seen = {}

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.seen = {"path": self.path, "body": body}
        out = {
            "choices": [
                {
                    "message": {
                        "content": '```json\n{"description": "Store aisle.", "model_name": ["shoplifting-detection"]}\n```'
                    }
                }
            ]
        }
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def test_openai_compat_client_against_fake_server(registry, frame):
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        cfg = VLMSettings(
            base_url=f"http://127.0.0.1:{srv.server_port}/v1", model="m", retries=0, timeout_s=5
        )
        d = SceneRouter(OpenAICompatVLM(cfg), registry).route(frame)
    finally:
        srv.shutdown()
    assert d.ok and d.models == ("shoplifting-detection",)
    body = _Handler.seen["body"]
    assert _Handler.seen["path"] == "/v1/chat/completions" and body["model"] == "m"
    assert (
        body["messages"][0]["role"] == "system" and "Scene Router" in body["messages"][0]["content"]
    )
    assert body["messages"][1]["content"][1]["image_url"]["url"].startswith(
        "data:image/jpeg;base64,"
    )


def test_unreachable_vlm_returns_error_decision_not_exception(registry, frame):
    cfg = VLMSettings(base_url="http://127.0.0.1:9/v1", retries=0, timeout_s=1)
    d = SceneRouter(OpenAICompatVLM(cfg), registry).route(frame)
    assert not d.ok and "VLM call failed" in d.error


def test_crowd_grid_levels(registry, frame):
    spec = registry.get("Crowd_Density_Estimator")
    h, w = frame.shape[:2]
    people = [Detection("person", 0.9, (5, 5, 15, 30)) for _ in range(12)]  # all in top-left cell
    out = crowd_grid(people, frame, spec)
    crowd = [d for d in out if d.label.startswith("crowd_")]
    assert len(crowd) == 1 and crowd[0].label == "crowd_high" and crowd[0].attributes["count"] == 12


def test_external_agent_contract(registry, frame, tmp_path):
    script = tmp_path / "fake_model.py"
    script.write_text(
        'import json,sys; print(json.dumps({"detections":[{"label":"plate","confidence":0.8,"bbox":[1,2,3,4],"attributes":{"text":"KA01AB1234","path":sys.argv[1]}}]}))'
    )
    spec = replace(
        registry.get("alpr-webcam"),
        kind="external",
        command=(sys.executable, str(script), "{frame}"),
    )
    agent = create_agent(spec, tmp_path)
    agent.load()
    dets = agent.infer(frame, FrameContext("c", 0))
    assert dets[0].label == "plate" and dets[0].attributes["text"] == "KA01AB1234"


def test_python_agent_entry(registry, tmp_path, frame, monkeypatch):
    mod = tmp_path / "my_adapter.py"
    mod.write_text(
        "from argus.agents import BaseAgent\nfrom argus.schemas import Detection\n"
        "class A(BaseAgent):\n    def _load(self): pass\n    def _infer(self, f, c): return [Detection('x', 1.0)]\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    spec = replace(registry.get("pose-anomaly-live"), kind="python", entry="my_adapter:A")
    agent = create_agent(spec, tmp_path)
    agent.load()
    assert agent.infer(frame, FrameContext("c", 0))[0].label == "x"


def test_missing_weights_fails_cleanly(registry, tmp_path):
    from argus.agents import AgentError

    agent = create_agent(registry.get("realtime-weapon-detection"), tmp_path)
    try:
        agent.load()
    except AgentError as e:
        assert "weights not found" in str(e) or "ultralytics" in str(e)
    else:
        raise AssertionError("expected AgentError")
