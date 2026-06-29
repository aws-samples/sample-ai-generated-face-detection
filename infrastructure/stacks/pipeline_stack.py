"""CDK stack: AI Image Detection Pipeline.

Resources created:
  - S3 bucket: intake (detection trigger) + static web-UI bucket
  - DynamoDB tables: detection results (with content-hash GSI for Req 15),
    rate limits (used by detection's SageMaker rate limiter)
  - SNS topic: detection alerts
  - KMS key: C2PA verification key (asymmetric ECC_NIST_P256 — private key
    retained so signed content produced before the Req 22 teardown can
    still be verified against it)
  - Lambda functions (zip asset): detect, health, s3-event-handler, upload-url,
    Lambda@Edge basic auth
  - API Gateway REST API (IAM auth on write endpoints, anonymous CORS
    on /api/detect for the browser client)
  - S3 event notification -> detection Lambda
  - CloudWatch alarms on latency, errors

History note: the generation-side resources (Nova Canvas Lambda,
idempotency + images-metadata tables, generation-bucket, generation
IAM statements) were removed in the Req 22 teardown. If you need to
re-add them, look at git history before that commit — the surgery
was deliberate and the scaffolding is gone, not just commented out.
"""

from aws_cdk import (
    CfnOutput,
    Duration,
    RemovalPolicy,
    Stack,
    aws_apigateway as apigw,
    aws_cloudwatch as cw,
    aws_cloudwatch_actions as cw_actions,
    aws_dynamodb as ddb,
    aws_iam as iam,
    aws_kms as kms,
    aws_lambda as _lambda,
    aws_logs as logs,
    aws_s3 as s3,
    aws_s3_notifications as s3n,
    aws_sns as sns,
)
from constructs import Construct


class PipelineStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs):
        super().__init__(scope, construct_id, **kwargs)

        # ---- Alerts topic (create first; Lambdas subscribe to it later) ----
        alerts_topic = sns.Topic(
            self,
            "DetectionAlerts",
            topic_name="ai-detection-alerts",
            display_name="AI Detection Alerts",
        )

        # ---- S3 intake bucket (detection uploads land here) ----
        intake_bucket = s3.Bucket(
            self,
            "IntakeBucket",
            bucket_name=f"ai-images-to-analyze-{self.account}-{self.region}",
            encryption=s3.BucketEncryption.S3_MANAGED,
            enforce_ssl=True,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            cors=[
                s3.CorsRule(
                    allowed_methods=[s3.HttpMethods.PUT],
                    allowed_origins=["*"],
                    allowed_headers=["*"],
                    exposed_headers=["ETag"],
                    max_age=300,
                )
            ],
            removal_policy=RemovalPolicy.RETAIN,
        )

        # ---- DynamoDB tables (detection-only) ----
        detection_table = _make_table(
            self,
            "DetectionResultsTable",
            "ai-detection-results",
            pk=("image_id", ddb.AttributeType.STRING),
            sk=("tenant_id", ddb.AttributeType.STRING),
        )
        # Content-hash idempotency GSI (Req 15). Partition key is the
        # composite ``{tenant_id}#{content_hash}`` so tenants are
        # isolated by construction (Req 15.6); sort key is the
        # existing ``detection_timestamp`` ISO-8601 string so we can
        # filter the 24-hour reuse window in a single Query.
        detection_table.add_global_secondary_index(
            index_name="by-tenant-content-hash",
            partition_key=ddb.Attribute(
                name="content_hash_pk", type=ddb.AttributeType.STRING
            ),
            sort_key=ddb.Attribute(
                name="detection_timestamp", type=ddb.AttributeType.STRING
            ),
            projection_type=ddb.ProjectionType.ALL,
        )

        # Rate-limit table — detection's SageMaker throttle check
        # writes here. The original name
        # ``generation-rate-limits`` is kept for continuity; renaming
        # it would require a data migration that isn't worth it for
        # a cosmetic cleanup.
        rate_limit_table = _make_table(
            self,
            "RateLimitTable",
            "generation-rate-limits",
            pk=("rate_pk", ddb.AttributeType.STRING),
            sk=None,
        )

        # ---- KMS key for C2PA verification ----
        # Private key retained so C2PA manifests signed by the
        # generation pipeline (before Req 22 teardown) can still be
        # verified. Detection only needs ``kms:GetPublicKey`` +
        # ``kms:Verify`` — the ``kms:Sign`` permission that was on
        # the generation Lambda is gone.
        #
        # Security-scan note (cfn_nag F19 "KMS key rotation"): automatic
        # key rotation is intentionally NOT enabled here. AWS KMS only
        # supports automatic rotation for SYMMETRIC encryption keys; this
        # is an ASYMMETRIC ECC_NIST_P256 SIGN_VERIFY key, for which KMS
        # rejects ``EnableKeyRotation``. Asymmetric keys must be rotated
        # manually by creating a new key and re-pointing references. The
        # finding is therefore a known exception for this key type.
        signing_key = kms.Key(
            self,
            "C2paSigningKey",
            alias="alias/ai-image-c2pa-signing",
            key_spec=kms.KeySpec.ECC_NIST_P256,
            key_usage=kms.KeyUsage.SIGN_VERIFY,
            removal_policy=RemovalPolicy.RETAIN,
            description=(
                "Asymmetric key used to verify C2PA manifests on uploaded "
                "images. Signing (by the decommissioned generation pipeline) "
                "is no longer performed by this stack."
            ),
        )

        # ---- Shared env and policies for Lambdas ----
        common_env = {
            "AWS_REGION_OVERRIDE": self.region,
            "SAGEMAKER_ENDPOINT_NAME": "ai-image-detector",
            "S3_INTAKE_BUCKET_NAME": intake_bucket.bucket_name,
            "DYNAMODB_DETECTION_TABLE": detection_table.table_name,
            "DYNAMODB_RATE_LIMIT_TABLE": rate_limit_table.table_name,
            "SNS_TOPIC_ARN": alerts_topic.topic_arn,
            "KMS_SIGNING_KEY_ARN": signing_key.key_arn,
            "LOG_LEVEL": "INFO",
            "BEDROCK_GUARDRAIL_ID": "REPLACE_ME",  # overridden after creation
            "USE_AGENT": "true",
            "BEDROCK_REGION": "eu-west-1",
        }

        # Path to the project root (one level up from `infrastructure/`)
        import os
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

        # ---- Build the shared Lambda asset (zip packaging, no Docker) ----
        lambda_asset_dir = os.path.join(repo_root, "build", "lambda_asset")
        _build_lambda_asset(repo_root, lambda_asset_dir)

        lambda_code = _lambda.Code.from_asset(lambda_asset_dir)

        # ---- Detection Lambda (API endpoint) ----
        detection_lambda = _lambda.Function(
            self,
            "DetectionLambda",
            function_name="ai-image-detection",
            runtime=_lambda.Runtime.PYTHON_3_12,
            architecture=_lambda.Architecture.X86_64,
            handler="lambda_handlers.detection_handler.lambda_handler",
            code=lambda_code,
            memory_size=3008,
            timeout=Duration.seconds(60),
            environment=common_env,
            tracing=_lambda.Tracing.ACTIVE,
            log_retention=logs.RetentionDays.ONE_YEAR,
        )

        # ---- Health check Lambda ----
        health_lambda = _lambda.Function(
            self,
            "HealthLambda",
            function_name="ai-image-health",
            runtime=_lambda.Runtime.PYTHON_3_12,
            architecture=_lambda.Architecture.X86_64,
            handler="lambda_handlers.health_handler.lambda_handler",
            code=lambda_code,
            memory_size=512,
            timeout=Duration.seconds(10),
            environment=common_env,
            tracing=_lambda.Tracing.ACTIVE,
            log_retention=logs.RetentionDays.ONE_MONTH,
        )

        # ---- S3-event-driven detection Lambda ----
        s3_event_lambda = _lambda.Function(
            self,
            "S3EventLambda",
            function_name="ai-image-s3-event",
            runtime=_lambda.Runtime.PYTHON_3_12,
            architecture=_lambda.Architecture.X86_64,
            handler="lambda_handlers.s3_event_handler.lambda_handler",
            code=lambda_code,
            memory_size=3008,
            timeout=Duration.seconds(60),
            environment=common_env,
            tracing=_lambda.Tracing.ACTIVE,
            log_retention=logs.RetentionDays.ONE_YEAR,
        )

        # ---- IAM least privilege ----
        # Detection: S3 read (intake) + SageMaker invoke + Bedrock invoke
        # + KMS verify/GetPublicKey + DDB write + SNS publish.
        detection_lambda.add_to_role_policy(
            iam.PolicyStatement(
                actions=["sagemaker:InvokeEndpoint"],
                resources=[
                    f"arn:aws:sagemaker:{self.region}:{self.account}:endpoint/ai-image-detector",
                    f"arn:aws:sagemaker:{self.region}:{self.account}:endpoint/ai-composite-specialist",
                ],
            )
        )
        # Bedrock vision invocations — Nova Pro + Claude Sonnet/Opus/Haiku
        # via eu-west-1 inference profiles. Resource scoping is in the
        # shared ``build/bedrock_invoke_policy.json`` applied post-deploy
        # (kept out of CDK so flips to a new model don't require a stack
        # redeploy).
        detection_lambda.add_to_role_policy(
            iam.PolicyStatement(
                sid="InvokeBedrockGuardrailOnly",
                actions=["bedrock:ApplyGuardrail"],
                resources=["*"],
            )
        )
        # Allow Detection_Lambda to call the AgentCore Runtime (agentic path).
        # Runtime lives in us-east-1 regardless of the stack region.
        detection_lambda.add_to_role_policy(
            iam.PolicyStatement(
                sid="InvokeAgentCoreRuntime",
                actions=["bedrock-agentcore:InvokeAgentRuntime"],
                resources=[
                    f"arn:aws:bedrock-agentcore:us-east-1:{self.account}:runtime/ai-detection-agent"
                ],
            )
        )
        signing_key.grant(detection_lambda, "kms:Verify", "kms:GetPublicKey")
        intake_bucket.grant_read(detection_lambda)
        detection_table.grant_read_write_data(detection_lambda)
        rate_limit_table.grant_read_write_data(detection_lambda)
        alerts_topic.grant_publish(detection_lambda)

        # S3 event Lambda shares detection permissions
        s3_event_lambda.add_to_role_policy(
            iam.PolicyStatement(
                actions=["sagemaker:InvokeEndpoint"],
                resources=[
                    f"arn:aws:sagemaker:{self.region}:{self.account}:endpoint/ai-image-detector",
                    f"arn:aws:sagemaker:{self.region}:{self.account}:endpoint/ai-composite-specialist",
                ],
            )
        )
        signing_key.grant(s3_event_lambda, "kms:Verify", "kms:GetPublicKey")
        intake_bucket.grant_read(s3_event_lambda)
        detection_table.grant_read_write_data(s3_event_lambda)
        rate_limit_table.grant_read_write_data(s3_event_lambda)
        alerts_topic.grant_publish(s3_event_lambda)

        # Health Lambda has read-only coverage to check service reachability
        health_lambda.add_to_role_policy(
            iam.PolicyStatement(
                actions=[
                    "bedrock:ListFoundationModels",
                    "rekognition:ListCollections",
                    "sagemaker:DescribeEndpoint",
                    "dynamodb:DescribeTable",
                    "sns:GetTopicAttributes",
                ],
                resources=["*"],
            )
        )

        # ---- S3 event trigger on intake bucket ----
        intake_bucket.add_event_notification(
            s3.EventType.OBJECT_CREATED,
            s3n.LambdaDestination(s3_event_lambda),
        )

        # ---- API Gateway (REST) ----
        api = apigw.RestApi(
            self,
            "PipelineApi",
            rest_api_name="ai-image-pipeline",
            default_method_options=apigw.MethodOptions(
                authorization_type=apigw.AuthorizationType.IAM,
            ),
            deploy_options=apigw.StageOptions(
                tracing_enabled=True,
                logging_level=apigw.MethodLoggingLevel.INFO,
                metrics_enabled=True,
            ),
        )
        api_root = api.root.add_resource("api")

        # /api/detect and /api/detect/batch are open to the browser
        # (no IAM) — S3 upload is still gated via the upload-url
        # Lambda's pre-signed URL.
        #
        # Integration timeout is API Gateway's default ceiling of 29s.
        # The Lambda function timeout itself is 60s, but API Gateway
        # cuts the connection at 29s and returns 504. The cascade is
        # tuned to finish under 29s — see Phase B/C short-circuit logic
        # in src/agent/inline_orchestrator.py and the @timed wrappers
        # in src/agent/tools/_timing.py.
        detect_integration = apigw.LambdaIntegration(
            detection_lambda,
            timeout=Duration.seconds(29),
        )
        detect_res = api_root.add_resource("detect")
        detect_res.add_method(
            "POST",
            detect_integration,
            authorization_type=apigw.AuthorizationType.NONE,
        )
        batch_res = detect_res.add_resource("batch")
        batch_res.add_method(
            "POST",
            detect_integration,
            authorization_type=apigw.AuthorizationType.NONE,
        )

        health_res = api.root.add_resource("health")
        health_res.add_method(
            "GET",
            apigw.LambdaIntegration(health_lambda),
            authorization_type=apigw.AuthorizationType.NONE,
        )

        # ---- CloudWatch alarms ----
        # Detection latency alarm raised from 10s to 25s because deep
        # analysis is now mandatory on every UI upload (Req 21), so
        # Nova + Claude Sonnet fire on every request and the median
        # moves from ~1-3s to ~15-20s.
        _latency_alarm(
            self, "DetectionLatencyHigh", detection_lambda,
            threshold_ms=25_000, topic=alerts_topic,
        )
        _error_alarm(self, "DetectionErrors", detection_lambda, topic=alerts_topic)
        _error_alarm(self, "S3EventErrors", s3_event_lambda, topic=alerts_topic)

        # ---- Web UI (CloudFront + S3 + Lambda@Edge basic auth) ----
        # ``alerts_topic`` is exposed on the stack so ``build_web_ui``
        # can attach the session-check ``secret_unavailable`` alarm to
        # the same topic without a wider refactor of the helper's
        # signature.
        self.alerts_topic = alerts_topic
        build_web_ui(
            stack=self,
            api=api,
            intake_bucket=intake_bucket,
            lambda_code=lambda_code,
            common_env=common_env,
            detection_lambda=detection_lambda,
            health_lambda=health_lambda,
        )

        # ---- Outputs ----
        CfnOutput(self, "ApiEndpoint", value=api.url)
        CfnOutput(self, "IntakeBucketName", value=intake_bucket.bucket_name)
        CfnOutput(self, "AlertsTopicArn", value=alerts_topic.topic_arn)
        CfnOutput(self, "SigningKeyArn", value=signing_key.key_arn)
        CfnOutput(
            self,
            "PostDeployChecklist",
            value=(
                "1) aws bedrock create-guardrail (see docs/DEPLOYMENT.md) | "
                "2) Set env var BEDROCK_GUARDRAIL_ID on each Lambda | "
                "3) Deploy SageMaker endpoint ai-image-detector | "
                "4) Subscribe an email to AlertsTopicArn"
            ),
        )


def _make_table(scope, id_: str, name: str, pk, sk) -> ddb.Table:
    kwargs = dict(
        table_name=name,
        partition_key=ddb.Attribute(name=pk[0], type=pk[1]),
        billing_mode=ddb.BillingMode.PAY_PER_REQUEST,
        time_to_live_attribute="ttl",
        point_in_time_recovery=True,
        encryption=ddb.TableEncryption.AWS_MANAGED,
        removal_policy=RemovalPolicy.RETAIN,
    )
    if sk is not None:
        kwargs["sort_key"] = ddb.Attribute(name=sk[0], type=sk[1])
    return ddb.Table(scope, id_, **kwargs)


def _latency_alarm(scope, id_: str, fn: _lambda.Function, threshold_ms: int, topic: sns.Topic):
    alarm = cw.Alarm(
        scope,
        id_,
        metric=fn.metric_duration(statistic="p95", period=Duration.minutes(5)),
        threshold=threshold_ms,
        evaluation_periods=2,
        treat_missing_data=cw.TreatMissingData.NOT_BREACHING,
        comparison_operator=cw.ComparisonOperator.GREATER_THAN_THRESHOLD,
    )
    alarm.add_alarm_action(cw_actions.SnsAction(topic))


def _error_alarm(scope, id_: str, fn: _lambda.Function, topic: sns.Topic):
    alarm = cw.Alarm(
        scope,
        id_,
        metric=fn.metric_errors(period=Duration.minutes(5)),
        threshold=5,
        evaluation_periods=1,
        treat_missing_data=cw.TreatMissingData.NOT_BREACHING,
        comparison_operator=cw.ComparisonOperator.GREATER_THAN_OR_EQUAL_TO_THRESHOLD,
    )
    alarm.add_alarm_action(cw_actions.SnsAction(topic))


# ---------------------------------------------------------------------------
# Lambda zip-asset builder (no Docker required)
# ---------------------------------------------------------------------------
def _build_lambda_asset(repo_root: str, target_dir: str) -> None:
    """Stage Lambda code + deps into ``target_dir`` for CDK zip packaging.

    Copies ``src/`` and ``lambda_handlers/`` then ``pip install``s the
    pure-Python / manylinux-wheel deps directly into the target_dir so
    Lambda (x86_64 Amazon Linux 2) can load them without any build
    step.

    Builds are skipped when the staging directory is newer than
    every input (lambda_requirements.txt, src/, lambda_handlers/).
    Marker file ``.build_complete`` is touched on success; missing
    marker forces a rebuild.
    """
    import os
    import shutil
    import subprocess
    import sys

    requirements = os.path.join(
        repo_root, "infrastructure", "lambda_requirements.txt"
    )
    marker = os.path.join(target_dir, ".build_complete")

    def _newest_input_mtime() -> float:
        newest = os.path.getmtime(requirements)
        for tree in ("src", "lambda_handlers"):
            for root, _dirs, files in os.walk(os.path.join(repo_root, tree)):
                if "__pycache__" in root:
                    continue
                for fname in files:
                    if fname.endswith((".pyc", ".pyo")):
                        continue
                    path = os.path.join(root, fname)
                    try:
                        newest = max(newest, os.path.getmtime(path))
                    except OSError:
                        continue
        return newest

    if os.path.isfile(marker):
        try:
            if os.path.getmtime(marker) >= _newest_input_mtime():
                return
        except OSError:
            pass

    if os.path.isdir(target_dir):
        shutil.rmtree(target_dir)
    os.makedirs(target_dir, exist_ok=True)

    for name in ("src", "lambda_handlers"):
        shutil.copytree(
            os.path.join(repo_root, name),
            os.path.join(target_dir, name),
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )

    subprocess.check_call([
        sys.executable, "-m", "pip", "install",
        "--platform", "manylinux2014_x86_64",
        "--target", target_dir,
        "--implementation", "cp",
        "--python-version", "3.12",
        "--only-binary=:all:",
        "--upgrade",
        "-r", requirements,
    ])

    with open(marker, "w") as f:
        f.write("ok\n")



# ---------------------------------------------------------------------------
# Web UI stack additions
# ---------------------------------------------------------------------------
def build_web_ui(stack, api, intake_bucket, lambda_code, common_env,
                 detection_lambda, health_lambda):
    """Add upload-url Lambda, CORS OPTIONS, static site bucket, CloudFront.

    Generation Lambda is no longer passed — the build target is the
    detection-only UI, and the web bundle doesn't reference
    ``/api/generate`` any more.
    """
    from aws_cdk import (
        Duration, RemovalPolicy, CfnOutput,
        aws_apigateway as apigw,
        aws_cloudfront as cloudfront,
        aws_cloudfront_origins as origins,
        aws_cloudwatch as cw,
        aws_cloudwatch_actions as cw_actions,
        aws_iam as iam,
        aws_lambda as _lambda,
        aws_logs as logs,
        aws_s3 as s3,
        aws_s3_deployment as s3deploy,
    )
    import os

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    # ---- Upload URL Lambda ----
    upload_lambda = _lambda.Function(
        stack, "UploadUrlLambda",
        function_name="ai-image-upload-url",
        runtime=_lambda.Runtime.PYTHON_3_12,
        architecture=_lambda.Architecture.X86_64,
        handler="lambda_handlers.upload_url_handler.lambda_handler",
        code=lambda_code,
        memory_size=512,
        timeout=Duration.seconds(10),
        environment=common_env,
        tracing=_lambda.Tracing.ACTIVE,
        log_retention=logs.RetentionDays.ONE_MONTH,
    )
    intake_bucket.grant_put(upload_lambda)

    # ---- New API routes with CORS ----
    api_root = api.root.get_resource("api") or api.root.add_resource("api")
    cors_opts = apigw.CorsOptions(
        allow_origins=apigw.Cors.ALL_ORIGINS,
        allow_methods=["POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Tenant-ID", "X-Request-ID"],
        max_age=Duration.minutes(5),
    )

    upload_res = api_root.add_resource(
        "upload-url",
        default_cors_preflight_options=cors_opts,
    )
    upload_res.add_method(
        "POST",
        apigw.LambdaIntegration(upload_lambda),
        authorization_type=apigw.AuthorizationType.NONE,
    )

    # Attach CORS preflight to the existing detect resource
    detect_res = api_root.get_resource("detect")
    if detect_res:
        detect_res.add_cors_preflight(
            allow_origins=apigw.Cors.ALL_ORIGINS,
            allow_methods=["POST", "OPTIONS"],
            allow_headers=["Content-Type", "X-Tenant-ID", "X-Request-ID"],
        )

    # ---- Session-check Lambda (server-side credential verification) ----
    # See .kiro/specs/server-side-web-auth/design.md for the rationale.
    # This Lambda is the single source of truth for the web-UI password.
    # CloudFront proxies /api/session-check to API Gateway so the
    # Set-Cookie is bound to the CloudFront domain and is sent on
    # subsequent navigations.
    # The IAM policy below uses the trailing ``-??????`` wildcard
    # (Secrets Manager appends a 6-char suffix) so the policy matches
    # whichever specific ARN the secret has. The env var the Lambda
    # passes to GetSecretValue is just the secret NAME, which Secrets
    # Manager resolves to the current ARN — no need to round-trip
    # through CDK at synth time.
    web_ui_password_secret_arn_pattern = (
        f"arn:aws:secretsmanager:{stack.region}:{stack.account}"
        f":secret:sample-ai-generated-face-detection/web-ui-password-??????"
    )
    web_ui_password_secret_id = "sample-ai-generated-face-detection/web-ui-password"
    session_check_env = dict(common_env)
    session_check_env.update({
        # GetSecretValue accepts either ARN or secret name. Using the
        # name avoids the synth-time placeholder problem.
        "WEB_UI_PASSWORD_SECRET_ARN": web_ui_password_secret_id,
        # Per-user passwords (May 2026): the secret JSON is now
        # ``{"users": {<username>: <password>, ...}}``. The handler
        # derives Allowed_Username from the keys of that map, so the
        # legacy ``ADDITIONAL_USERNAMES`` env var is no longer needed.
    })
    session_check_lambda = _lambda.Function(
        stack, "SessionCheckLambda",
        function_name="ai-image-webui-session-check",
        runtime=_lambda.Runtime.PYTHON_3_12,
        architecture=_lambda.Architecture.X86_64,
        handler="lambda_handlers.session_check_handler.lambda_handler",
        code=lambda_code,
        memory_size=256,
        timeout=Duration.seconds(5),
        environment=session_check_env,
        tracing=_lambda.Tracing.ACTIVE,
        log_retention=logs.RetentionDays.ONE_MONTH,
    )
    session_check_lambda.add_to_role_policy(
        iam.PolicyStatement(
            sid="ReadWebUiPasswordSecret",
            actions=["secretsmanager:GetSecretValue"],
            # ARN-scoped (Req 6.7) — the trailing ``-??????`` matches
            # the 6-char suffix Secrets Manager appends to every ARN.
            resources=[web_ui_password_secret_arn_pattern],
        )
    )
    session_check_lambda.add_to_role_policy(
        iam.PolicyStatement(
            sid="EmitSessionCheckMetrics",
            actions=["cloudwatch:PutMetricData"],
            resources=["*"],
            conditions={
                "StringEquals": {"cloudwatch:namespace": "sample-ai-generated-face-detection/Auth"},
            },
        )
    )
    # SageMaker pixel-check warmer (May 2026). Fired in a daemon
    # thread on every successful sign-in so the user's first upload
    # is more likely to hit a warm container. ARN-scoped to the
    # pixel-check endpoint only — the session-check Lambda has no
    # legitimate reason to invoke any other endpoint, and the warmer
    # MUST NOT become a privilege-escalation surface.
    session_check_lambda.add_to_role_policy(
        iam.PolicyStatement(
            sid="WarmPixelCheckEndpoint",
            actions=["sagemaker:InvokeEndpoint"],
            resources=[
                f"arn:aws:sagemaker:{stack.region}:{stack.account}:endpoint/ai-image-detector",
            ],
        )
    )

    session_check_res = api_root.add_resource(
        "session-check",
        default_cors_preflight_options=apigw.CorsOptions(
            allow_origins=apigw.Cors.ALL_ORIGINS,
            allow_methods=["POST", "OPTIONS"],
            allow_headers=["Content-Type"],
            allow_credentials=True,
            max_age=Duration.minutes(5),
        ),
    )
    session_check_res.add_method(
        "POST",
        apigw.LambdaIntegration(session_check_lambda),
        authorization_type=apigw.AuthorizationType.NONE,
    )

    # ---- Static site bucket (private; CloudFront is the only reader) ----
    site_bucket = s3.Bucket(
        stack, "WebSiteBucket",
        bucket_name=f"ai-image-webui-{stack.account}-{stack.region}",
        encryption=s3.BucketEncryption.S3_MANAGED,
        enforce_ssl=True,
        block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
        removal_policy=RemovalPolicy.RETAIN,
    )

    # ---- Lambda@Edge basic auth ----
    # Function name is ``ai-image-webui-basic-auth-v2`` to avoid collision
    # with the orphaned v1 function from the May 2026 Cognito experiment.
    # The v1 function is still being held by CloudFront edge replicas; once
    # those drain (~24h after detach) it can be manually deleted.
    edge_dir = os.path.join(repo_root, "infrastructure", "edge")
    edge_staging_dir = os.path.join(repo_root, "build", "edge_asset")
    _build_edge_asset(repo_root, edge_dir, edge_staging_dir)
    basic_auth = _lambda.Function(
        stack, "BasicAuthEdgeV2",
        function_name="ai-image-webui-basic-auth-v2",
        runtime=_lambda.Runtime.PYTHON_3_12,
        handler="basic_auth.lambda_handler",
        code=_lambda.Code.from_asset(edge_staging_dir),
        memory_size=128,
        timeout=Duration.seconds(5),
    )
    basic_auth.grant_invoke(iam.ServicePrincipal("edgelambda.amazonaws.com"))

    # ---- CloudFront distribution ----
    origin = origins.S3BucketOrigin.with_origin_access_control(site_bucket)
    distribution = cloudfront.Distribution(
        stack, "WebDistribution",
        default_root_object="index.html",
        default_behavior=cloudfront.BehaviorOptions(
            origin=origin,
            viewer_protocol_policy=cloudfront.ViewerProtocolPolicy.REDIRECT_TO_HTTPS,
            cache_policy=cloudfront.CachePolicy.CACHING_DISABLED,
            edge_lambdas=[
                cloudfront.EdgeLambda(
                    event_type=cloudfront.LambdaEdgeEventType.VIEWER_REQUEST,
                    function_version=basic_auth.current_version,
                )
            ],
        ),
    )

    # ---- Deploy the web files ----
    api_url = api.url.rstrip("/")
    config_js = (
        'window.APP_CONFIG = ' +
        f'{{"apiBase":"{api_url}","tenantId":"web-demo"}};\n'
    )
    s3deploy.BucketDeployment(
        stack, "WebSiteDeploy",
        sources=[
            s3deploy.Source.asset(os.path.join(repo_root, "web")),
            s3deploy.Source.data("config.js", config_js),
        ],
        destination_bucket=site_bucket,
        distribution=distribution,
        distribution_paths=["/*"],
    )

    # ---- CloudFront behaviour for /api/session-check ----
    # Routes the path to API Gateway so the browser sees a same-origin
    # response. Without this, ``Set-Cookie`` would be scoped to the
    # API Gateway domain and never sent on subsequent navigations.
    # No caching, all viewer methods + headers forwarded. The
    # rewritten ``basic_auth.py`` adds ``/api/session-check`` to its
    # PUBLIC_PATHS set so the edge function forwards rather than 302's.
    distribution.add_behavior(
        "/api/session-check",
        origins.RestApiOrigin(api),
        cache_policy=cloudfront.CachePolicy.CACHING_DISABLED,
        origin_request_policy=cloudfront.OriginRequestPolicy.ALL_VIEWER_EXCEPT_HOST_HEADER,
        viewer_protocol_policy=cloudfront.ViewerProtocolPolicy.REDIRECT_TO_HTTPS,
        allowed_methods=cloudfront.AllowedMethods.ALLOW_ALL,
        edge_lambdas=[
            cloudfront.EdgeLambda(
                event_type=cloudfront.LambdaEdgeEventType.VIEWER_REQUEST,
                function_version=basic_auth.current_version,
            )
        ],
    )

    # ``WEB_UI_ALLOWED_ORIGIN`` must equal the live CloudFront domain
    # for CORS-with-credentials to work. We do NOT set it here from
    # ``distribution.distribution_domain_name`` because that creates
    # a Lambda → Distribution → APIStage → APIDeployment →
    # session-check-method → Lambda dependency cycle. The operator
    # MUST patch it after the first deploy via the
    # ``aws lambda update-function-configuration`` flow documented in
    # ``docs/DEPLOYMENT.md`` section 7, setting it to the CloudFront
    # domain printed as the ``WebUiUrl`` stack output. The Lambda has
    # NO hard-coded domain default (this is a sample), so until the env
    # var is set the session-check endpoint refuses credentialed
    # cross-origin requests.

    # ---- CloudWatch metric filter + alarm on secret_unavailable outcomes ----
    # Reads the structured-JSON log line emitted by the handler and
    # increments ``sample-ai-generated-face-detection/Auth::SessionCheckSecretUnavailable``
    # whenever the secret read fails. Alarm at 5 events / 5 min so a
    # transient blip does not page the operator (Req 11.4).
    secret_unavailable_metric = logs.MetricFilter(
        stack, "SessionCheckSecretUnavailableMetricFilter",
        log_group=session_check_lambda.log_group,
        filter_pattern=logs.FilterPattern.string_value("$.outcome", "=", "secret_unavailable"),
        metric_namespace="sample-ai-generated-face-detection/Auth",
        metric_name="SessionCheckSecretUnavailable",
        metric_value="1",
        default_value=0,
    )
    cw.Alarm(
        stack, "SessionCheckSecretUnavailableHigh",
        metric=secret_unavailable_metric.metric(period=Duration.minutes(5), statistic="Sum"),
        threshold=5,
        evaluation_periods=1,
        treat_missing_data=cw.TreatMissingData.NOT_BREACHING,
        comparison_operator=cw.ComparisonOperator.GREATER_THAN_OR_EQUAL_TO_THRESHOLD,
        alarm_description="Session_Check_Lambda failed to read sample-ai-generated-face-detection/web-ui-password 5+ times in 5 minutes",
    ).add_alarm_action(cw_actions.SnsAction(stack.alerts_topic))

    CfnOutput(stack, "WebUiUrl", value=f"https://{distribution.distribution_domain_name}/")
    CfnOutput(stack, "WebUiBucket", value=site_bucket.bucket_name)
    CfnOutput(stack, "WebUiPasswordSecretArn", value=web_ui_password_secret_arn_pattern)


# ---------------------------------------------------------------------------
# Lambda@Edge asset bundling (extends ``infrastructure/edge/`` with
# ``src/auth/``)
# ---------------------------------------------------------------------------
def _build_edge_asset(repo_root: str, edge_dir: str, target_dir: str) -> None:
    """Stage Lambda@Edge code for CDK packaging.

    Edge functions cannot import from outside their bundled zip, so we
    copy ``infrastructure/edge/basic_auth.py`` plus the ``src/auth/``
    modules it depends on (``session_secret``, ``cookie``, package
    marker) into ``target_dir`` preserving the ``src/auth/`` import
    path. ``cdk synth`` zips ``target_dir`` and CDK publishes a new
    immutable Lambda@Edge version on each stack deploy.

    Idempotent: the helper rebuilds only when an input is newer than
    the staged copy.
    """
    import os
    import shutil

    auth_pkg = os.path.join(repo_root, "src", "auth")

    def _newest_input_mtime() -> float:
        newest = 0.0
        for root, _dirs, files in os.walk(edge_dir):
            if "__pycache__" in root:
                continue
            for fname in files:
                if fname.endswith((".pyc", ".pyo")):
                    continue
                try:
                    newest = max(newest, os.path.getmtime(os.path.join(root, fname)))
                except OSError:
                    continue
        for root, _dirs, files in os.walk(auth_pkg):
            if "__pycache__" in root:
                continue
            for fname in files:
                if fname.endswith((".pyc", ".pyo")):
                    continue
                try:
                    newest = max(newest, os.path.getmtime(os.path.join(root, fname)))
                except OSError:
                    continue
        return newest

    marker = os.path.join(target_dir, ".build_complete")
    if os.path.isfile(marker):
        try:
            if os.path.getmtime(marker) >= _newest_input_mtime():
                return
        except OSError:
            pass

    if os.path.isdir(target_dir):
        shutil.rmtree(target_dir)
    os.makedirs(target_dir, exist_ok=True)

    # Copy ``basic_auth.py`` (and any siblings) into the staging root.
    for fname in os.listdir(edge_dir):
        full = os.path.join(edge_dir, fname)
        if os.path.isdir(full) or fname.endswith((".pyc", ".pyo")):
            continue
        shutil.copy2(full, target_dir)

    # Mirror the ``src/auth/`` package so ``from src.auth...`` resolves.
    src_target = os.path.join(target_dir, "src")
    os.makedirs(src_target, exist_ok=True)
    # ``src`` package marker — must exist for the import path to resolve.
    open(os.path.join(src_target, "__init__.py"), "w").close()
    shutil.copytree(
        auth_pkg,
        os.path.join(src_target, "auth"),
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )

    with open(marker, "w") as f:
        f.write("ok\n")
