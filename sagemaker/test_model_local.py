"""Download Organika/sdxl-detector and run it on our test image.

Confirms the model loads and returns a sensible verdict before we spend
time packaging it for SageMaker.
"""

import io
import sys
from pathlib import Path

from PIL import Image
from transformers import pipeline


def main() -> None:
    img_path = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/test.png")
    if not img_path.exists():
        sys.exit(f"Image not found: {img_path}")

    print(f"Loading model Organika/sdxl-detector ...")
    detector = pipeline("image-classification", model="Organika/sdxl-detector")
    print(f"Model loaded. Running on {img_path} ({img_path.stat().st_size} bytes)")

    image = Image.open(img_path).convert("RGB")
    preds = detector(image)

    print("\nRaw predictions:")
    for p in preds:
        print(f"  {p['label']:10s} -> {p['score']:.4f}")

    # Convert to our API shape
    ai_prob = next((p["score"] for p in preds if p["label"].lower().startswith("ai") or p["label"].lower().startswith("art")), 0.0)
    print(f"\nai_generated_probability = {ai_prob:.4f}")


if __name__ == "__main__":
    main()
