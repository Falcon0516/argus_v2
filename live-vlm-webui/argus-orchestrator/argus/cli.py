"""Command line entry point:  python -m argus.cli <command> ..."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading

from .app import build_orchestrator
from .config import load_settings
from .imaging import read_image
from .registry import ModelRegistry
from .router import ScriptedVLM


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _mock_vlm_for(registry: ModelRegistry) -> ScriptedVLM:
    """Offline demo VLM: cycles through plausible decisions built from real registry names."""
    n = registry.names()
    pick = lambda *c: [x for x in c if x in n] or ["none"]
    return ScriptedVLM(
        [
            {
                "description": "Busy junction with several vehicles and one pedestrian crossing.",
                "model_name": pick("Smart-Traffic-Violation-Detection", "alpr-webcam"),
            },
            {
                "description": "Crowded station platform with many commuters.",
                "model_name": pick("Crowd_Density_Estimator", "Unattended-Baggage-Detection"),
            },
            {
                "description": "Dark, blurry frame with no identifiable objects.",
                "model_name": ["none"],
            },
        ]
    )


def cmd_models(a) -> int:
    s = load_settings(a.config)
    reg = ModelRegistry.from_yaml(s.resolve(s.paths.registry))
    root = s.resolve(s.paths.models_root)
    print(f"{len(reg.names())} models (models_root={root})\n")
    for m in reg.specs():
        w = (root / m.directory / m.weights) if m.weights else None
        state = "-" if not w else ("weights OK" if w.is_file() else "weights MISSING")
        print(
            f"  {m.name:36s} kind={m.kind:11s} stateful={str(m.stateful):5s} sev={m.severity:8s} {state}"
        )
    return 0


def cmd_vlm_check(a) -> int:
    """Verify the VLM backend end to end: list models, then ask it to route one frame."""
    import numpy as np
    from .router import OpenAICompatVLM, SceneRouter
    from .vlm_probe import VLMBackendError, list_models, resolve_vlm_settings

    s = load_settings(a.config)
    reg = ModelRegistry.from_yaml(s.resolve(s.paths.registry))
    try:
        cfg = resolve_vlm_settings(s.vlm)
    except VLMBackendError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1
    import os

    try:
        print(
            "backend :",
            cfg.base_url,
            "| models:",
            list_models(cfg.base_url, os.environ.get(cfg.api_key_env) or None),
        )
    except Exception as e:
        print(f"WARN: could not list models ({e}); continuing", file=sys.stderr)
    frame = read_image(a.image) if a.image else np.full((480, 640, 3), 20, np.uint8)
    d = SceneRouter(OpenAICompatVLM(cfg), reg, s.orchestrator.max_models_per_frame).route(frame)
    print("model   :", cfg.model)
    print("latency : %.0f ms" % d.latency_ms)
    print("raw     :", d.raw[:400].replace("\n", " "))
    print(
        "decision:",
        {
            "ok": d.ok,
            "models": list(d.models),
            "invalid": list(d.invalid),
            "error": d.error,
            "description": d.description,
        },
    )
    return 0 if d.ok else 2


def cmd_prompt(a) -> int:
    s = load_settings(a.config)
    reg = ModelRegistry.from_yaml(s.resolve(s.paths.registry))
    from .prompts import build_system_prompt

    print(build_system_prompt(reg, s.orchestrator.max_models_per_frame))
    return 0


def cmd_image(a) -> int:
    s = load_settings(a.config)
    reg = ModelRegistry.from_yaml(s.resolve(s.paths.registry))
    orch = build_orchestrator(
        s, vlm=_mock_vlm_for(reg) if a.mock_vlm else None, mock_agents=a.mock_agents
    )
    try:
        rep = orch.process_image(a.camera_id, read_image(a.path))
    finally:
        orch.close()
    d = rep.decision
    print(
        json.dumps(
            {
                "decision": {
                    "description": d.description,
                    "models": list(d.models),
                    "invalid": list(d.invalid),
                    "latency_ms": round(d.latency_ms),
                    "error": d.error,
                },
                "results": [
                    {
                        "model": r.model,
                        "latency_ms": round(r.latency_ms),
                        "error": r.error,
                        "detections": [x.to_dict() for x in r.detections],
                    }
                    for r in rep.results
                ],
                "events": [e.to_dict() for e in rep.events],
            },
            indent=2,
        )
    )
    return 0 if d.ok else 2


def cmd_stream(a) -> int:
    s = load_settings(a.config)
    reg = ModelRegistry.from_yaml(s.resolve(s.paths.registry))
    orch = build_orchestrator(
        s, vlm=_mock_vlm_for(reg) if a.mock_vlm else None, mock_agents=a.mock_agents
    )

    def report(r):
        if r.events:
            for e in r.events:
                print(json.dumps(e.to_dict()))

    try:
        if a.source:  # single ad-hoc source
            orch.run_stream(a.camera_id, a.source, a.max_frames, on_report=report)
        else:  # all cameras from settings, one thread each
            threads = [
                threading.Thread(
                    target=orch.run_stream,
                    name=c.id,
                    daemon=True,
                    args=(c.id, c.source, a.max_frames, c.fallback_models, report),
                )
                for c in s.cameras
            ]
            if not threads:
                print("no cameras in settings and no --source given", file=sys.stderr)
                return 1
            for t in threads:
                t.start()
            for t in threads:
                t.join()
    except KeyboardInterrupt:
        pass
    finally:
        logging.getLogger("argus").info("pool status: %s", orch.pool.status())
        orch.close()
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="argus", description="ARGUS VLM-routed agent orchestrator")
    p.add_argument("-c", "--config", default=None)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("models", help="list registry + check weights on disk").set_defaults(
        fn=cmd_models
    )
    sub.add_parser("prompt", help="print the generated VLM router prompt").set_defaults(
        fn=cmd_prompt
    )
    vc = sub.add_parser(
        "vlm-check", help="check the VLM backend answers in the router's JSON format"
    )
    vc.add_argument("--image", help="test with this image instead of a blank frame")
    vc.set_defaults(fn=cmd_vlm_check)

    for name, fn, hlp in (
        ("image", cmd_image, "route + analyse one image"),
        ("stream", cmd_stream, "run on a video file / webcam / RTSP (or all cameras in settings)"),
    ):
        sp = sub.add_parser(name, help=hlp)
        sp.add_argument("--camera-id", default="cam-cli")
        sp.add_argument("--mock-vlm", action="store_true", help="offline scripted VLM")
        sp.add_argument(
            "--mock-agents", action="store_true", help="synthetic agents (no weights needed)"
        )
        if name == "image":
            sp.add_argument("path")
        else:
            sp.add_argument("--source", help="video path, webcam index or rtsp:// URL")
            sp.add_argument("--max-frames", type=int, default=None)
        sp.set_defaults(fn=fn)

    a = p.parse_args(argv)
    _setup_logging(a.verbose)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
