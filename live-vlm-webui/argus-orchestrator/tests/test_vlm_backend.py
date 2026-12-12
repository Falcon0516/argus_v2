import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from argus.config import VLMSettings
from argus.router import OpenAICompatVLM, SceneRouter, parse_decision
from argus.vlm_probe import VLMBackendError, list_models, pick_model, resolve_vlm_settings


def test_reasoning_block_is_stripped(registry):
    raw = '<think>Maybe {"model_name": ["x"]} hmm</think>\n{"description": "Road.", "model_name": ["accident-detection"]}'
    assert parse_decision(raw, registry).models == ("accident-detection",)


def test_answer_tags_are_stripped(registry):
    raw = (
        '<think>..</think><answer>{"description": "Road.", "model_name": ["alpr-webcam"]}</answer>'
    )
    assert parse_decision(raw, registry).models == ("alpr-webcam",)


def test_truncated_reasoning_gives_actionable_error(registry):
    d = parse_decision("<think>The frame shows a road and", registry)
    assert not d.ok and "max_tokens" in d.error


def test_pick_model_prefers_vision():
    assert pick_model(["mistral:7b", "llava:7b", "qwen2.5"]) == "llava:7b"
    assert pick_model(["mistral:7b", "qwen2.5"]) == "mistral:7b"
    assert pick_model([]) is None


class _H(BaseHTTPRequestHandler):
    body = None

    def _send(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        assert self.path == "/v1/models"
        self._send({"data": [{"id": "mistral:7b"}, {"id": "llama3.2-vision:11b"}]})

    def do_POST(self):
        _H.body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self._send(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"description": "Dark.", "model_name": ["none"]}'},
                    }
                ]
            }
        )

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    srv = HTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_list_and_auto_model(server):
    assert list_models(server) == ["mistral:7b", "llama3.2-vision:11b"]
    cfg = resolve_vlm_settings(VLMSettings(base_url=server, model="auto"))
    assert cfg.model == "llama3.2-vision:11b" and cfg.base_url == server


def test_explicit_settings_untouched():
    cfg = VLMSettings(base_url="http://x/v1", model="m")
    assert resolve_vlm_settings(cfg) is cfg


def test_auto_backend_missing_gives_clear_error(monkeypatch):
    monkeypatch.setattr("argus.vlm_probe.autodetect", lambda timeout=2.0: None)
    with pytest.raises(VLMBackendError):
        resolve_vlm_settings(VLMSettings(base_url="auto", model="auto"))


def test_extra_body_is_merged_and_route_works(server, registry, frame):
    cfg = VLMSettings(base_url=server, model="m", retries=0, extra_body={"reasoning_effort": "low"})
    d = SceneRouter(OpenAICompatVLM(cfg), registry).route(frame)
    assert d.ok and d.is_none and _H.body["reasoning_effort"] == "low"
