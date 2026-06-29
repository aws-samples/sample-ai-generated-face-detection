"""SageMaker inference handler for the Organika/sdxl-detector model.

Called by the HuggingFace Inference Toolkit inside the DLC container.
We override all four hook points so we can accept raw image bytes
(Content-Type: application/x-image) as well as the HF default JSON.
"""

from __future__ import annotations

import io
import json
import os
from typing import Any, Dict

from PIL import Image
from transformers import pipeline


def model_fn(model_dir: str):
    """Load model once per container."""
    pipe = pipeline(
        "image-classification",
        model=model_dir,
        device=-1,  # CPU for serverless
    )
    # Remember the model id so output_fn can surface it. Falls back to a
    # generic name if the config didn't pin one.
    try:
        model_id = getattr(pipe.model.config, "_name_or_path", "unknown")
    except Exception:
        model_id = "unknown"
    pipe._detector_id = model_id
    return pipe


def input_fn(request_body, content_type: str):
    """Accept raw image bytes or JSON with base64 image."""
    if content_type in ("application/x-image", "image/png", "image/jpeg", "image/webp"):
        return Image.open(io.BytesIO(request_body)).convert("RGB")
    if content_type == "application/json":
        body = json.loads(request_body) if isinstance(request_body, (bytes, str)) else request_body
        if "image_bytes_b64" in body:
            import base64
            return Image.open(io.BytesIO(base64.b64decode(body["image_bytes_b64"]))).convert("RGB")
        if "url" in body:  # not supported intentionally
            raise ValueError("URL inputs are not supported; send raw bytes")
    raise ValueError(f"Unsupported content-type: {content_type}")


def predict_fn(image: Image.Image, detector) -> Dict[str, Any]:
    preds = detector(image)
    # Normalize label casing once
    by_label = {p["label"].lower(): float(p["score"]) for p in preds}
    # The Organika model labels are "human" and "artificial"
    ai_prob = by_label.get("artificial") or by_label.get("ai") or 0.0
    real_prob = by_label.get("human") or by_label.get("real") or (1.0 - ai_prob)
    return {
        "ai_generated_probability": ai_prob,
        "real_probability": real_prob,
        "model_id": getattr(detector, "_detector_id", "unknown"),
        "raw": preds,
    }


def output_fn(prediction: Dict[str, Any], accept: str):
    if accept == "application/json" or accept == "*/*" or not accept:
        return json.dumps(prediction)
    raise ValueError(f"Unsupported accept type: {accept}")
