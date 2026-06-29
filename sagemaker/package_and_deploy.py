"""Download an image-classification model from HuggingFace, package as a
SageMaker ``model.tar.gz``, upload to S3, and deploy a serverless endpoint.

Idempotent: safe to re-run. Deletes + recreates the endpoint if it exists.

Usage:
  python sagemaker/package_and_deploy.py            # deploys default (Organika)
  python sagemaker/package_and_deploy.py organika   # same
  python sagemaker/package_and_deploy.py ummmaybe   # deploys second detector
  python sagemaker/package_and_deploy.py deepfake   # deploys deepfake specialist

Add new detectors by extending ``PROFILES`` below.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path

import boto3
from botocore.exceptions import ClientError
from huggingface_hub import snapshot_download


REGION = os.environ.get("AWS_REGION", "us-east-1")
ACCOUNT = boto3.client("sts").get_caller_identity()["Account"]
ROLE_NAME = "ai-image-detector-sm-role"

# HuggingFace PyTorch inference DLC image (us-east-1)
HF_DLC_IMAGE = (
    f"763104351884.dkr.ecr.{REGION}.amazonaws.com/"
    "huggingface-pytorch-inference:2.6.0-transformers4.49.0-cpu-py312-ubuntu22.04-v2.0"
)


@dataclass
class Profile:
    key: str                 # CLI selector
    model_id: str            # HuggingFace repo
    endpoint_name: str       # SageMaker endpoint name
    model_name: str          # SageMaker model name
    s3_prefix: str           # under the sagemaker bucket
    memory_mb: int = 6144
    max_concurrency: int = 5

    @property
    def endpoint_config_name(self) -> str:
        return f"{self.model_name}-cfg"


PROFILES: dict[str, Profile] = {
    "organika": Profile(
        key="organika",
        model_id="Organika/sdxl-detector",
        endpoint_name="ai-image-detector",
        model_name="ai-image-detector-sdxl-v1",
        s3_prefix="ai-image-detector",
    ),
    "ummmaybe": Profile(
        key="ummmaybe",
        model_id="umm-maybe/AI-image-detector",
        endpoint_name="ai-image-detector-v2",
        model_name="ai-image-detector-ummmaybe-v1",
        s3_prefix="ai-image-detector-v2",
    ),
    "deepfake": Profile(
        key="deepfake",
        model_id="prithivMLmods/Deep-Fake-Detector-v2-Model",
        endpoint_name="ai-deepfake-detector",
        model_name="ai-deepfake-detector-v1",
        s3_prefix="ai-deepfake-detector",
    ),
}

BUCKET = f"sagemaker-{REGION}-{ACCOUNT}"


def log(msg: str) -> None:
    print(f">>> {msg}", flush=True)


def ensure_bucket() -> None:
    s3 = boto3.client("s3", region_name=REGION)
    try:
        s3.head_bucket(Bucket=BUCKET)
        log(f"Bucket exists: {BUCKET}")
    except ClientError:
        log(f"Creating bucket: {BUCKET}")
        if REGION == "us-east-1":
            s3.create_bucket(Bucket=BUCKET)
        else:
            s3.create_bucket(
                Bucket=BUCKET,
                CreateBucketConfiguration={"LocationConstraint": REGION},
            )


def ensure_role() -> str:
    iam = boto3.client("iam")
    try:
        role = iam.get_role(RoleName=ROLE_NAME)["Role"]
        log(f"Role exists: {role['Arn']}")
        return role["Arn"]
    except iam.exceptions.NoSuchEntityException:
        pass
    log(f"Creating role: {ROLE_NAME}")
    trust = """{
      "Version": "2012-10-17",
      "Statement": [{
        "Effect": "Allow",
        "Principal": {"Service": "sagemaker.amazonaws.com"},
        "Action": "sts:AssumeRole"
      }]
    }"""
    role = iam.create_role(
        RoleName=ROLE_NAME,
        AssumeRolePolicyDocument=trust,
        Description="Runtime role for ai-image-detector SageMaker endpoint",
    )["Role"]
    for policy_arn in (
        "arn:aws:iam::aws:policy/AmazonSageMakerFullAccess",
        "arn:aws:iam::aws:policy/AmazonS3ReadOnlyAccess",
    ):
        iam.attach_role_policy(RoleName=ROLE_NAME, PolicyArn=policy_arn)
    log("Waiting 15 s for IAM propagation")
    time.sleep(15)
    return role["Arn"]


def work_dir(profile: Profile) -> Path:
    return Path(f"/tmp/sm-detector-{profile.key}")


def download_model(profile: Profile) -> Path:
    tgt = work_dir(profile) / "model"
    if tgt.exists():
        shutil.rmtree(tgt)
    tgt.mkdir(parents=True)
    log(f"Downloading {profile.model_id} to {tgt}")
    snapshot_download(
        repo_id=profile.model_id,
        local_dir=str(tgt),
        allow_patterns=["*.json", "*.safetensors", "*.bin", "*.txt", "*.md"],
    )
    for name in ("training_args.bin", "trainer_state.json"):
        f = tgt / name
        if f.exists():
            f.unlink()
    return tgt


def package_model(profile: Profile, model_dir: Path) -> Path:
    code_src = Path(__file__).parent / "inference.py"
    code_dst = model_dir / "code"
    code_dst.mkdir(exist_ok=True)
    shutil.copy(code_src, code_dst / "inference.py")
    (code_dst / "requirements.txt").write_text("Pillow>=10.0.0\n")

    out = work_dir(profile) / "model.tar.gz"
    log(f"Building {out}")
    with tarfile.open(out, "w:gz") as tar:
        for p in model_dir.iterdir():
            tar.add(p, arcname=p.name)
    size_mb = out.stat().st_size / (1024 * 1024)
    log(f"Packaged: {out} ({size_mb:.1f} MB)")
    return out


def upload_model(profile: Profile, tar_path: Path) -> str:
    s3 = boto3.client("s3", region_name=REGION)
    key = f"{profile.s3_prefix}/model.tar.gz"
    log(f"Uploading to s3://{BUCKET}/{key}")
    s3.upload_file(str(tar_path), BUCKET, key)
    return f"s3://{BUCKET}/{key}"


def reset_endpoint(sm, profile: Profile) -> None:
    try:
        sm.delete_endpoint(EndpointName=profile.endpoint_name)
        log(f"Deleted existing endpoint {profile.endpoint_name}; waiting 20 s")
        time.sleep(20)
    except ClientError as e:
        if "Could not find" not in str(e):
            raise
    try:
        sm.delete_endpoint_config(EndpointConfigName=profile.endpoint_config_name)
        log(f"Deleted endpoint config {profile.endpoint_config_name}")
    except ClientError as e:
        if "Could not find" not in str(e):
            raise
    try:
        sm.delete_model(ModelName=profile.model_name)
        log(f"Deleted model {profile.model_name}")
    except ClientError as e:
        if "Could not find" not in str(e):
            raise


def create_endpoint(profile: Profile, model_s3: str, role_arn: str) -> None:
    sm = boto3.client("sagemaker", region_name=REGION)
    reset_endpoint(sm, profile)

    log(f"Creating model {profile.model_name}")
    sm.create_model(
        ModelName=profile.model_name,
        ExecutionRoleArn=role_arn,
        PrimaryContainer={
            "Image": HF_DLC_IMAGE,
            "ModelDataUrl": model_s3,
            "Environment": {
                "HF_TASK": "image-classification",
                "SAGEMAKER_PROGRAM": "inference.py",
                "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
            },
        },
    )

    log(f"Creating endpoint config {profile.endpoint_config_name} (serverless)")
    sm.create_endpoint_config(
        EndpointConfigName=profile.endpoint_config_name,
        ProductionVariants=[{
            "ModelName": profile.model_name,
            "VariantName": "AllTraffic",
            "ServerlessConfig": {
                "MemorySizeInMB": profile.memory_mb,
                "MaxConcurrency": profile.max_concurrency,
            },
        }],
    )

    log(f"Creating endpoint {profile.endpoint_name}")
    sm.create_endpoint(
        EndpointName=profile.endpoint_name,
        EndpointConfigName=profile.endpoint_config_name,
    )

    log("Waiting for endpoint to be InService (can take 5-10 min)")
    waiter = sm.get_waiter("endpoint_in_service")
    waiter.wait(
        EndpointName=profile.endpoint_name,
        WaiterConfig={"Delay": 20, "MaxAttempts": 60},
    )
    log("Endpoint is InService")


def smoke_test(profile: Profile) -> None:
    import json as _json
    img_path = Path("/tmp/nova.png")
    if not img_path.exists():
        log("Skipping smoke test — /tmp/nova.png missing")
        return
    runtime = boto3.client("sagemaker-runtime", region_name=REGION)
    log(f"Smoke-testing {profile.endpoint_name} with /tmp/nova.png")
    resp = runtime.invoke_endpoint(
        EndpointName=profile.endpoint_name,
        ContentType="application/x-image",
        Accept="application/json",
        Body=img_path.read_bytes(),
    )
    body = _json.loads(resp["Body"].read())
    log(f"Response: {_json.dumps(body, indent=2)[:400]}")


def deploy_profile(profile: Profile) -> None:
    work_dir(profile).mkdir(parents=True, exist_ok=True)
    ensure_bucket()
    role_arn = ensure_role()
    model_dir = download_model(profile)
    tar_path = package_model(profile, model_dir)
    model_s3 = upload_model(profile, tar_path)
    create_endpoint(profile, model_s3, role_arn)
    smoke_test(profile)


def main() -> None:
    key = sys.argv[1] if len(sys.argv) > 1 else "organika"
    if key == "all":
        for profile in PROFILES.values():
            deploy_profile(profile)
        return
    if key not in PROFILES:
        print(f"Unknown profile '{key}'. Options: {list(PROFILES)}", file=sys.stderr)
        sys.exit(2)
    deploy_profile(PROFILES[key])


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        raise
