#!/usr/bin/env python3
"""CDK app entry point for the AI Image Generation and Detection Pipeline.

Deploys everything in us-east-1 (Nova Canvas + Titan v2 region).
"""

import os

import aws_cdk as cdk

from stacks.pipeline_stack import PipelineStack

REGION = os.environ.get("CDK_DEFAULT_REGION", "us-east-1")
ACCOUNT = os.environ.get("CDK_DEFAULT_ACCOUNT")

app = cdk.App()

PipelineStack(
    app,
    "AiImagePipelineStack",
    env=cdk.Environment(account=ACCOUNT, region=REGION),
    description="AI Image Generation and Detection Pipeline",
)

app.synth()
