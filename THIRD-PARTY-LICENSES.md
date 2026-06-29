# Third-Party Licenses

This file documents third-party models and container images used by this sample. 

---

## HuggingFace Models

### Organika/sdxl-detector

- **Source:** https://huggingface.co/Organika/sdxl-detector
- **License:** CC-BY-NC-3.0 (Creative Commons Attribution-NonCommercial 3.0)
- **Usage:** Downloaded at deployment time via `sagemaker/package_and_deploy.py`
  and served behind a SageMaker Serverless endpoint for AI-generated image
  classification.
- **⚠️ Note:** This license prohibits commercial use. This sample is provided
  for educational and demonstration purposes only. If you intend to use this
  sample in a commercial context, you must replace this model with a
  permissively licensed alternative.

### prithivMLmods/Deep-Fake-Detector-v2-Model

- **Source:** https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model
- **License:** Apache-2.0
- **Usage:** Recommended specialist deepfake detector for the Phase C pipeline.
  Can be deployed via `sagemaker/package_and_deploy.py` by adding a profile
  pointing to this model. ViT-based (google/vit-base-patch16-224-in21k),
  classifies images as "Realism" or "Deepfake".

---

## AWS Deep Learning Containers

### HuggingFace PyTorch Inference DLC

- **Image URI:** `763104351884.dkr.ecr.<region>.amazonaws.com/huggingface-pytorch-inference:2.6.0-transformers4.49.0-cpu-py312-ubuntu22.04-v2.0`
- **Source:** https://github.com/aws/deep-learning-containers
- **License:** Apache License 2.0
- **Usage:** Base container image for serving HuggingFace models on SageMaker
  Serverless Inference endpoints.

---

## Python Dependencies

All Python dependencies listed in `requirements.txt` and
`infrastructure/requirements.txt` are licensed under permissive open-source
licenses (Apache-2.0, MIT, BSD, or PSF). Key dependencies:

| Package | License |
|---------|---------|
| boto3 / botocore | Apache-2.0 |
| Pillow | HPND (Historical Permission Notice and Disclaimer) |
| pydantic | MIT |
| numpy | BSD-3-Clause |
| scipy | BSD-3-Clause |
| PyYAML | MIT |
| jsonschema | MIT |
| piexif | MIT |
| strands-agents | Apache-2.0 |
| aws-cdk-lib | Apache-2.0 |
| huggingface_hub | Apache-2.0 |
| transformers | Apache-2.0 |
