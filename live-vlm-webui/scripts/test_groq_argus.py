#!/usr/bin/env python3
"""Manual test script to verify ARGUS VLM Scene Routing and Agent execution using Groq API."""

import argparse
import os
import sys
from pathlib import Path

import cv2

from live_vlm_webui.argus.app import build_orchestrator
from live_vlm_webui.argus.config import Settings, VLMSettings
from live_vlm_webui.argus.router import OpenAICompatVLM


def main():
    parser = argparse.ArgumentParser(description="Test ARGUS orchestrator with Groq VLM")
    parser.add_argument(
        "--image",
        default="/Users/falcon/Downloads/Argus/person-reid-search/target_person.jpg",
        help="Path to test image",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get(
            "GROQ_API_KEY", "YOUR_GROQ_API_KEY"
        ),
        help="Groq API key",
    )
    parser.add_argument(
        "--model",
        default="qwen/qwen3.8-27b",
        help="Groq Vision model name",
    )
    args = parser.parse_args()

    if not Path(args.image).exists():
        print(f"Error: Image not found at {args.image}", file=sys.stderr)
        return 1

    print("=" * 60)
    print("ARGUS + Groq Vision Orchestrator Manual Test")
    print("=" * 60)
    print(f"Image       : {args.image}")
    print(f"VLM Model   : {args.model}")
    print("API Endpoint: https://api.groq.com/openai/v1\n")

    settings = Settings()
    settings.paths.models_root = "/Users/falcon/Downloads/Argus"
    settings.paths.registry = "src/live_vlm_webui/argus/config/models.yaml"

    os.environ["GROQ_API_KEY"] = args.api_key
    vlm_cfg = VLMSettings(
        base_url="https://api.groq.com/openai/v1",
        model=args.model,
        api_key_env="GROQ_API_KEY",
        max_tokens=512,
    )

    vlm = OpenAICompatVLM(vlm_cfg)
    orch = build_orchestrator(settings, vlm=vlm)

    frame = cv2.imread(args.image)
    print(f"Loaded frame ({frame.shape[1]}x{frame.shape[0]} px). Routing through VLM...")

    report = orch.process_image("manual-test-cam", frame)

    print("\n" + "=" * 30 + " ROUTER DECISION " + "=" * 30)
    print(f"Latency          : {report.decision.latency_ms:.1f} ms")
    print(f"Scene Description: {report.decision.description}")
    print(f"Routed Models    : {list(report.decision.models)}")

    print("\n" + "=" * 30 + " AGENT DETECTIONS " + "=" * 30)
    if not report.results:
        print("No models were executed.")
    for res in report.results:
        print(f"\nModel: {res.model} (Inference time: {res.latency_ms:.1f} ms)")
        if res.error:
            print(f"  [ERROR]: {res.error}")
        elif not res.detections:
            print("  (No objects exceeded confidence threshold)")
        else:
            for det in res.detections:
                print(f"  ✓ [{det.label}] Confidence: {det.confidence:.2f} | BBox: {det.bbox}")

    print("\n" + "=" * 30 + " ALERT EVENTS " + "=" * 30)
    if not report.events:
        print("No alert events triggered.")
    else:
        for ev in report.events:
            print(
                f"  🚨 [{ev.severity.upper()}] {ev.model} -> {ev.label} (Conf: {ev.confidence:.2f})"
            )

    orch.close()
    print("\n" + "=" * 60)
    print("Test Completed Successfully!")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
