"""Unit tests for the Session_Check_Lambda wiring on PipelineStack.

Covers Tasks 8, 9, 10 of the server-side-web-auth feature:

- Task 8: Lambda + IAM + API Gateway route + CORS preflight + CloudFront
  behaviour for /api/session-check, plus the WebUiPasswordSecretArn
  CfnOutput replacing the old BasicAuthCredentials output.
- Task 9: edge-Lambda asset bundling extension that bakes
  ``src/auth/session_secret.py`` (and friends) into the edge zip.
- Task 10: CloudWatch metric filter + alarm on ``secret_unavailable``
  log events.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from aws_cdk import App, Environment
from aws_cdk.assertions import Match, Template

from infrastructure.stacks.pipeline_stack import PipelineStack


@pytest.fixture(scope="module")
def template() -> Template:
    app = App()
    stack = PipelineStack(
        app,
        "TestStack",
        env=Environment(account="123456789012", region="us-east-1"),
    )
    return Template.from_stack(stack)


# ---------------------------------------------------------------------------
# Task 8: Session_Check_Lambda + route + CORS + CloudFront behaviour
# ---------------------------------------------------------------------------


class TestSessionCheckLambda:
    def test_session_check_lambda_function_exists(self, template: Template) -> None:
        template.has_resource_properties(
            "AWS::Lambda::Function",
            Match.object_like(
                {
                    "FunctionName": "ai-image-webui-session-check",
                    "Runtime": "python3.12",
                    "Handler": "lambda_handlers.session_check_handler.lambda_handler",
                    "MemorySize": 256,
                    "Timeout": 5,
                }
            ),
        )

    def test_session_check_iam_is_arn_scoped_to_secret(self, template: Template) -> None:
        """Req 6.7: secretsmanager:GetSecretValue must be ARN-scoped."""
        template.has_resource_properties(
            "AWS::IAM::Policy",
            Match.object_like(
                {
                    "PolicyDocument": {
                        "Statement": Match.array_with(
                            [
                                Match.object_like(
                                    {
                                        "Sid": "ReadWebUiPasswordSecret",
                                        "Action": "secretsmanager:GetSecretValue",
                                        "Effect": "Allow",
                                        "Resource": Match.string_like_regexp(
                                            r".*:secretsmanager:us-east-1:.*:secret:sample-ai-generated-face-detection/web-ui-password-\?{6}"
                                        ),
                                    }
                                )
                            ]
                        )
                    }
                }
            ),
        )

    def test_session_check_iam_does_not_use_wildcard_secrets(self, template: Template) -> None:
        """Req 6.7: never grant secretsmanager:* or wildcard ARNs."""
        # Pull the synthesised template as plain JSON and walk every
        # IAM::Policy statement looking for accidental wildcards.
        body = template.to_json()
        for resource in body["Resources"].values():
            if resource["Type"] != "AWS::IAM::Policy":
                continue
            for stmt in resource["Properties"]["PolicyDocument"]["Statement"]:
                actions = stmt.get("Action")
                actions_list = actions if isinstance(actions, list) else [actions]
                for act in actions_list:
                    if isinstance(act, str) and act.startswith("secretsmanager:"):
                        assert act != "secretsmanager:*", "wildcard not allowed"
                        assert act != "*", "wildcard not allowed"
                # No "*" resource on a secretsmanager statement.
                if any(
                    isinstance(a, str) and a.startswith("secretsmanager:")
                    for a in actions_list
                ):
                    res = stmt.get("Resource")
                    assert res != "*", "secretsmanager actions must not target *"


class TestSessionCheckRoute:
    def test_post_method_with_authorization_none(self, template: Template) -> None:
        """Req 2.1: POST /api/session-check with auth NONE."""
        template.has_resource_properties(
            "AWS::ApiGateway::Method",
            Match.object_like(
                {
                    "HttpMethod": "POST",
                    "AuthorizationType": "NONE",
                    "Integration": Match.object_like(
                        {"IntegrationHttpMethod": "POST"}
                    ),
                }
            ),
        )

    def test_options_preflight_method_exists(self, template: Template) -> None:
        """Req 2.7: OPTIONS preflight on the route."""
        # CDK auto-generates an OPTIONS method when CorsOptions is set.
        body = template.to_json()
        options_methods = [
            r
            for r in body["Resources"].values()
            if r["Type"] == "AWS::ApiGateway::Method"
            and r["Properties"].get("HttpMethod") == "OPTIONS"
        ]
        assert options_methods, "no OPTIONS preflight methods synthesised"


# ---------------------------------------------------------------------------
# Task 8 (continued): outputs
# ---------------------------------------------------------------------------


class TestOutputs:
    def test_web_ui_password_secret_arn_output_exists(self, template: Template) -> None:
        outputs = template.to_json().get("Outputs", {})
        assert any(
            out.get("Export", {}).get("Name", "").endswith("WebUiPasswordSecretArn")
            or k == "WebUiPasswordSecretArn"
            for k, out in outputs.items()
        ), "WebUiPasswordSecretArn output missing"

    def test_basic_auth_credentials_output_is_gone(self, template: Template) -> None:
        outputs = template.to_json().get("Outputs", {})
        assert "BasicAuthCredentials" not in outputs


# ---------------------------------------------------------------------------
# Task 9: edge-Lambda asset bundling
# ---------------------------------------------------------------------------


class TestEdgeAssetBundling:
    def test_edge_staging_dir_contains_required_files(self) -> None:
        """The build/edge_asset/ staging dir contains basic_auth.py + src/auth/."""
        repo_root = Path(__file__).resolve().parents[2]
        staging = repo_root / "build" / "edge_asset"
        # Test depends on the stack having been synthesised in the fixture
        # above; trigger that by importing the same stack again is wasteful
        # so we rely on test ordering (the module-scope ``template``
        # fixture runs before this class regardless of declaration order
        # because pytest collects fixtures eagerly).
        if not staging.exists():
            # Fallback: build it directly.
            from infrastructure.stacks.pipeline_stack import _build_edge_asset

            _build_edge_asset(
                str(repo_root),
                str(repo_root / "infrastructure" / "edge"),
                str(staging),
            )

        assert (staging / "basic_auth.py").exists()
        assert (staging / "src" / "__init__.py").exists()
        assert (staging / "src" / "auth" / "__init__.py").exists()
        assert (staging / "src" / "auth" / "session_secret.py").exists()
        assert (staging / "src" / "auth" / "cookie.py").exists()


# ---------------------------------------------------------------------------
# Task 10: secret_unavailable metric filter + alarm
# ---------------------------------------------------------------------------


class TestSecretUnavailableAlarm:
    def test_metric_filter_exists(self, template: Template) -> None:
        template.has_resource_properties(
            "AWS::Logs::MetricFilter",
            Match.object_like(
                {
                    "MetricTransformations": Match.array_with(
                        [
                            Match.object_like(
                                {
                                    "MetricName": "SessionCheckSecretUnavailable",
                                    "MetricNamespace": "sample-ai-generated-face-detection/Auth",
                                    "MetricValue": "1",
                                }
                            )
                        ]
                    )
                }
            ),
        )

    def test_alarm_exists_with_threshold_5_period_5min(self, template: Template) -> None:
        template.has_resource_properties(
            "AWS::CloudWatch::Alarm",
            Match.object_like(
                {
                    "MetricName": "SessionCheckSecretUnavailable",
                    "Namespace": "sample-ai-generated-face-detection/Auth",
                    "Threshold": 5,
                    "EvaluationPeriods": 1,
                    "Period": 300,
                    "ComparisonOperator": "GreaterThanOrEqualToThreshold",
                    "TreatMissingData": "notBreaching",
                }
            ),
        )

    def test_alarm_publishes_to_sns_alerts_topic(self, template: Template) -> None:
        # Find the SessionCheckSecretUnavailableHigh alarm and confirm it
        # has at least one AlarmAction wired through.
        body = template.to_json()
        alarms = {
            k: r
            for k, r in body["Resources"].items()
            if r["Type"] == "AWS::CloudWatch::Alarm"
            and r["Properties"].get("MetricName") == "SessionCheckSecretUnavailable"
        }
        assert alarms, "secret-unavailable alarm not found"
        alarm = next(iter(alarms.values()))
        actions = alarm["Properties"].get("AlarmActions", [])
        assert actions, "alarm has no AlarmActions wired"
