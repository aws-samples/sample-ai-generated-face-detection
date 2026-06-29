"""Unit tests for the AgentCore IAM wiring on PipelineStack.

Scope after the Req 22 teardown:

* ``detection_lambda`` retains its ``bedrock-agentcore:InvokeAgentRuntime``
  statement scoped to ``runtime/ai-detection-agent`` so the AgentCore
  Runtime path (Tasks 20–25, dormant pending Docker) can still be
  activated by flipping ``AGENTCORE_RUNTIME_ARN``.
* The standalone ``AiDetectionAgentRuntimeRole`` + its ``AgentRuntimeRoleArn``
  CfnOutput were removed from the stack at the same time — the inline
  orchestrator path (which is what ships today) doesn't need them.
  Tests that asserted on the role have been removed rather than gated
  behind a skip; if the AgentCore Runtime is re-introduced, restore the
  role in the stack and re-add matching tests.

Uses ``aws_cdk.assertions.Template.from_stack`` — in-memory template,
no subprocess, orders of magnitude faster than ``cdk synth``.
"""

from __future__ import annotations

import pytest
from aws_cdk import App, Environment
from aws_cdk.assertions import Match, Template

from infrastructure.stacks.pipeline_stack import PipelineStack


@pytest.fixture(scope="module")
def template() -> Template:
    """Synth the stack once per module — ``Template.from_stack`` is pure."""
    app = App()
    stack = PipelineStack(
        app,
        "TestStack",
        env=Environment(account="123456789012", region="us-east-1"),
    )
    return Template.from_stack(stack)


class TestDetectionLambdaRole:
    def test_detection_lambda_role_has_invoke_agent_runtime_statement(self, template):
        template.has_resource_properties(
            "AWS::IAM::Policy",
            Match.object_like(
                {
                    "PolicyDocument": {
                        "Statement": Match.array_with(
                            [
                                Match.object_like(
                                    {
                                        "Action": "bedrock-agentcore:InvokeAgentRuntime",
                                        "Effect": "Allow",
                                        "Resource": Match.string_like_regexp(
                                            r".*:bedrock-agentcore:us-east-1:.*:runtime/ai-detection-agent"
                                        ),
                                    }
                                ),
                            ]
                        ),
                    },
                }
            ),
        )
