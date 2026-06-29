"""Sanity check: ask Bedrock vision models whether a specific image is
AI-generated. Runs Claude Sonnet 4.6 and Amazon Nova Pro with the same
forensic-style prompt and prints both verdicts side by side.

Usage: python build/bedrock_vision_test.py /path/to/image.jpg
"""

from __future__ import annotations

import base64
import json
import sys
import time
from pathlib import Path

import boto3

from src.agent.tools._prompts import FORENSIC_PROMPT

REGION = "eu-west-1"

CLAUDE_MODEL = "eu.anthropic.claude-sonnet-4-6"
NOVA_MODEL = "eu.amazon.nova-pro-v1:0"


def run_claude(img_bytes: bytes, media_type: str) -> dict:
    client = boto3.client("bedrock-runtime", region_name=REGION)
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": base64.b64encode(img_bytes).decode(),
                        },
                    },
                    {"type": "text", "text": FORENSIC_PROMPT},
                ],
            }
        ],
    }
    t0 = time.time()
    resp = client.invoke_model(modelId=CLAUDE_MODEL, body=json.dumps(body))
    dt = time.time() - t0
    payload = json.loads(resp["body"].read())
    text = payload["content"][0]["text"]
    try:
        parsed = json.loads(text)
    except Exception:
        parsed = {"_raw_text": text}
    parsed["_latency_ms"] = int(dt * 1000)
    return parsed


def run_nova(img_bytes: bytes, media_type: str) -> dict:
    client = boto3.client("bedrock-runtime", region_name=REGION)
    fmt = {"image/jpeg": "jpeg", "image/png": "png", "image/webp": "webp"}[media_type]
    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"image": {"format": fmt, "source": {"bytes": base64.b64encode(img_bytes).decode()}}},
                    {"text": FORENSIC_PROMPT},
                ],
            }
        ],
        "inferenceConfig": {"max_new_tokens": 1024, "temperature": 0.1},
    }
    t0 = time.time()
    resp = client.invoke_model(modelId=NOVA_MODEL, body=json.dumps(body))
    dt = time.time() - t0
    payload = json.loads(resp["body"].read())
    text = payload["output"]["message"]["content"][0]["text"]
    try:
        parsed = json.loads(text)
    except Exception:
        parsed = {"_raw_text": text}
    parsed["_latency_ms"] = int(dt * 1000)
    return parsed


def guess_media_type(path: Path) -> str:
    return {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }.get(path.suffix.lower(), "image/jpeg")


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python build/bedrock_vision_test.py /path/to/image")
        sys.exit(2)
    img_path = Path(sys.argv[1])
    img_bytes = img_path.read_bytes()
    media_type = guess_media_type(img_path)
    print(f"Image:     {img_path}  ({len(img_bytes) / 1024:.0f} KB, {media_type})\n")

    print("=== Claude Sonnet 4.6 ===")
    try:
        print(json.dumps(run_claude(img_bytes, media_type), indent=2))
    except Exception as exc:
        print(f"ERROR: {exc}")
    print()

    print("=== Amazon Nova Pro ===")
    try:
        print(json.dumps(run_nova(img_bytes, media_type), indent=2))
    except Exception as exc:
        print(f"ERROR: {exc}")


if __name__ == "__main__":
    main()
