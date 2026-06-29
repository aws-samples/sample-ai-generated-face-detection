# sample-ai-generated-face-detection — AI Image Detection Pipeline

> **Sample / reference implementation.** This is a sample application for
> educational purposes. It is not intended for production use without
> additional security hardening. See [Production considerations](#production-considerations)
> for the gaps you would need to close before relying on it.

Sample AWS pipeline that decides whether an uploaded image is a real photo, AI-generated, or a real photo with AI-generated elements (e.g. a face-swap). The cascade runs Rekognition celebrity recognition, EXIF inspection, a SageMaker pixel detector, Claude Haiku 4.5 (first-pass vision), Claude Sonnet 4.6 (second-opinion, dispatched in parallel with Haiku), Claude Opus 4.7 tiebreaker, per-region re-analysis, and a face-forensics specialist that elevates the verdict when an AI-generated face is detected on an otherwise-real photo.

Deployed in **us-east-1**. All Bedrock model invocations (Claude Haiku 4.5, Sonnet 4.6, Opus 4.7, Nova Pro) are routed via **Amazon Bedrock Global Inference Profiles**, which automatically select the optimal region for latency and availability. No hard-coded region is required for model calls — the global inference profile ARN handles cross-region routing transparently.  

## Architecture

![Architecture diagram](docs/diagrams/architecture.png)

Live web UI: `https://<your-cloudfront-domain>/` (the CDK stack prints the
CloudFront distribution domain as a stack output after deploy).

## What's removed

- **Image generation half** (Nova Canvas, Titan v2, `POST /api/generate`, DWT watermarking, C2PA manifest signing) — fully decommissioned 2026-05-06 (Req 22). Check git history before the teardown commit if you need it.
- **C2PA verification in the live cascade** — removed 2026-05-13 (face-swap detection rework, TASK 6). The `c2pa_check` MCP tool was deleted; `src/provenance.py` is now a stub kept only so the legacy SageMaker code path doesn't crash on import. The KMS asymmetric key is retained for historical use; signing (`kms:Sign`) was already removed from all IAM. The face-forensics check (Rekognition `DetectFaces` gate + AIGC SageMaker endpoint) replaced C2PA as the primary "is this a manipulated photo" signal.

## Project layout

```
.
├── src/                           # detection library
│   ├── config.py                  # singleton configuration
│   ├── exceptions.py              # typed errors
│   ├── logger.py                  # structured JSON logging
│   ├── utils.py                   # tracing, retry, circuit breaker
│   ├── aws_clients.py             # boto3 singleton factory
│   ├── exif.py                    # shared ExifInfo extractor
│   ├── alerts.py                  # SNS publisher
│   ├── rate_limit.py              # per-tenant DDB atomic counters
│   ├── provenance.py              # C2PA verifier (read-only)
│   ├── storage.py                 # S3 read + detection-results DDB write
│   ├── detection.py               # legacy SageMaker pipeline (USE_AGENT=false)
│   └── agent/                     # agentic detection path (USE_AGENT=true)
│       ├── inline_orchestrator.py # decision tree that ships today
│       ├── pipeline.py            # AgentDetectionPipeline (wraps orchestrator)
│       ├── runtime_client.py      # AgentCore Runtime client (dormant, needs Docker)
│       ├── cache.py               # content-hash GSI lookup (Req 15)
│       └── tools/                 # 9 MCP tools called by the orchestrator
│           ├── exif_check.py
│           ├── sagemaker_pixel_check.py
│           ├── face_forensics_check.py    # Rekognition gate + AIGC SageMaker endpoint
│           ├── rekognition_celebrities.py
│           ├── rekognition_regions.py
│           ├── nova_pro_vision.py          # retained as a one-line fallback; not scheduled by the live orchestrator
│           ├── claude_vision.py           # Claude Sonnet 4.6 (second opinion)
│           ├── claude_haiku_vision.py     # Claude Haiku 4.5 (first-pass vision; sole live model post-canary)
│           ├── claude_opus_tiebreaker.py  # Claude Opus 4.7
│           ├── specialist_composite_check.py
│           ├── combine_evidence.py
│           ├── _prompts.py / _opus_prompts.py / _regions.py / _schema.py / _timing.py
│           └── __init__.py
├── lambda_handlers/
│   ├── detection_handler.py       # POST /api/detect + /api/detect/batch
│   ├── health_handler.py          # GET /health
│   ├── s3_event_handler.py        # S3 intake-bucket ObjectCreated trigger
│   └── upload_url_handler.py      # POST /api/upload-url (pre-signed PUT)
├── infrastructure/
│   ├── app.py                     # CDK app entry point
│   ├── stacks/pipeline_stack.py   # CDK stack
│   ├── edge/basic_auth.py         # Lambda@Edge basic-auth for the web UI
│   └── lambda_requirements.txt    # pip deps bundled into the zip
├── web/                           # static web UI (CloudFront + S3)
├── scripts/
│   ├── deploy.sh                  # cdk deploy wrapper
│   ├── deploy_web_bundle.sh       # web-only deploy with cache-busting stamps
│   ├── lint_app_js.js             # pre-flight identifier check
│   └── test_lint_regression.sh    # guards the lint against regressions
├── tests/                         # 321 tests (unit + property + integration)
└── docs/                          # architecture, deployment, ops, openapi, diagrams
```

## Deploy

```bash
./scripts/deploy.sh bootstrap       # one-time CDK bootstrap
./scripts/create_guardrail.sh       # one-time — creates the Bedrock guardrail
./scripts/deploy.sh deploy
./scripts/deploy_web_bundle.sh      # push cache-busted web pages to S3
```

The web UI password is stored in AWS Secrets Manager
(`sample-ai-generated-face-detection/web-ui-password`) as a `{"users": {"<name>": "<password>"}}`
map and read at request time by the `ai-image-webui-session-check`
Lambda. Sign-in works immediately after `cdk deploy` and
`deploy_web_bundle.sh` — no manual sync step. To rotate or add a
user: `aws secretsmanager update-secret --secret-id
sample-ai-generated-face-detection/web-ui-password --secret-string
'{"users":{"ravi":"<new>","admin":"<new>"}}'`.
The new value is picked up within 300 seconds (the in-memory cache
TTL on the Lambda) without a redeploy.

Full procedure, including post-deploy guardrail wire-up and SageMaker endpoint deployment, is in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

### API Gateway timeout quota (required)

The detection cascade typically takes 20–35 seconds. API Gateway REST APIs default to a 29-second integration timeout, which will cause `504 Gateway Timeout` errors on longer analyses. You must increase the quota **before** using the app:

```bash
aws service-quotas request-service-quota-increase \
  --service-code apigateway \
  --quota-code L-E5AE38E3 \
  --desired-value 120000 \
  --region us-east-1
```

- **Quota code:** `L-E5AE38E3` ("Maximum integration timeout in milliseconds")
- **Recommended value:** `120000` (120 seconds)
- Approval is typically automatic within minutes

Once approved, update the integration timeout on the detect endpoints:

```bash
API_ID="<your-api-gateway-id>"  # from the ApiEndpoint stack output
for RESOURCE_ID in $(aws apigateway get-resources --rest-api-id $API_ID --query "items[?contains(path,'/detect')].id" --output text); do
  aws apigateway update-integration --rest-api-id $API_ID \
    --resource-id $RESOURCE_ID --http-method POST \
    --patch-operations "op=replace,path=/timeoutInMillis,value=120000"
done
aws apigateway create-deployment --rest-api-id $API_ID --stage-name prod
```

## Example requests

```bash
# Health (no auth)
curl https://<api-id>.execute-api.us-east-1.amazonaws.com/prod/health

# Detect a single image already in S3 (anonymous through the CloudFront
# browser client; IAM-signed via CLI).
awscurl --service execute-api --region us-east-1 \
  -X POST "https://<api-id>.execute-api.us-east-1.amazonaws.com/prod/api/detect" \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: tenant-1" \
  -d '{"s3_bucket": "ai-images-to-analyze-<account>-us-east-1",
       "s3_key": "foo/bar.png",
       "force_fresh": true,
       "deep_analysis": true,
       "fast_mode": true}'

# Batch — up to 100 images
awscurl --service execute-api --region us-east-1 \
  -X POST "https://<api-id>.execute-api.us-east-1.amazonaws.com/prod/api/detect/batch" \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: tenant-1" \
  -d '{"batch_mode": true, "images": [{"s3_bucket": "...", "s3_key": "..."}]}'
```

## Features

- **Forensic cascade** — Rekognition celebrity recognition (always runs), EXIF, SageMaker pixel detector, Claude Haiku 4.5 first-pass vision (run in parallel with Sonnet on UI uploads to stay under the 29 s API Gateway ceiling), Claude Sonnet 4.6, Claude Opus 4.7 tiebreaker + composite-zoom, Rekognition-guided per-crop analysis, a face-forensics gate (Rekognition `DetectFaces` → AIGC SageMaker endpoint), and a specialist composite check. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full decision tree.
- **Five verdict variants** — `Real photo` (NATURAL), `Real photo with some AI generated elements in it` (NATURAL with hedge, fires when whole-image probability > 15%), `AI-generated`, `Real photo with an AI-generated face` / `…faces` (face-swap composite — fires when face-forensics flags ≥ 0.85 AIGC on a face but the whole-image cascade says NATURAL), and `Likely real (N% confident)` / `Likely AI-generated (N% confident)` (UNCERTAIN — directional with confidence number).
- **Deep analysis on every UI upload** (Req 21). The web bundle hard-codes `deep_analysis: true`; non-UI callers (S3-event Lambda, batch API, SDK clients) still benefit from the orchestrator's short-circuit paths by omitting the flag.
- **Parallel vision dispatch** — Haiku and Sonnet run concurrently in a 2-worker `ThreadPoolExecutor` to keep `/api/detect` end-to-end under the 29 s API Gateway integration timeout (typical end-to-end ~17 s, was ~27 s sequential).
- **SageMaker warmer on sign-in** — successful `/api/session-check` fires an async invocation against the pixel detector to warm the serverless endpoint, hiding cold-start latency on the first upload after sign-in.
- **Content-hash idempotency** (Req 15). Same image never re-runs the cascade within 24 h; the `by-tenant-content-hash` GSI on `ai-detection-results` keys the cache per tenant.
- **Per-user web auth.** Web UI password lives in Secrets Manager (`sample-ai-generated-face-detection/web-ui-password`) as a `{"users": {"<name>": "<password>"}}` map. Server-side verification via the `ai-image-webui-session-check` Lambda issues an HMAC-signed `session` cookie. No browser-side credential check.
- **Bedrock Guardrail** applied to every vision-model invocation.
- **Celebrity deepfake signal** (Req 20). When the cascade flags AI content AND Rekognition matched a public figure, the UI surfaces "may be a deepfake" rather than a generic AI verdict.
- **Structured-region output** (Req 17). Nova / Claude / Opus return a `regions` array per flagged area; the UI renders a thumbnail with bounding-box overlay.
- **Visual evidence cards.** Each cascade signal renders as a row with a tool-type icon, a humanised rationale, and a colour-coded score badge (green < 40%, amber 40–65%, red ≥ 65%) with a thin probability bar — replacing the original flat-text bullet list.
- **Graceful degradation** — every non-essential dependency has a fallback; a single service failing degrades, never crashes, the pipeline.

## Production considerations

This is a sample/reference implementation. The following hardening steps
are intentionally out of scope for the sample and would need to be
addressed before any production use:

- **IAM scoping.** Some CDK-generated policies use wildcards. Production
  deployments should scope every action to specific resource ARNs.
- **Lambda dead-letter queues.** None of the Lambdas are configured with a
  DLQ. Add SQS/SNS DLQs so failed asynchronous invocations are not lost.
- **S3 access logging.** Server access logging is not enabled on the
  intake and web-UI buckets. Enable it (or CloudTrail data events) for an
  audit trail.
- **SNS encryption.** The `ai-detection-alerts` topic uses default
  encryption. Use a customer-managed KMS key for at-rest encryption of
  alert payloads.
- **DynamoDB encryption.** Tables use AWS-managed (`aws/dynamodb`)
  encryption. Switch to a customer-managed CMK if you need key isolation
  and rotation control.
- **KMS key rotation.** The C2PA verification key is an *asymmetric*
  `ECC_NIST_P256` SIGN_VERIFY key. AWS KMS only supports automatic
  rotation for symmetric keys, so `EnableKeyRotation` is not set on it
  (and KMS would reject it). Asymmetric keys must be rotated manually.
  This is a known exception, documented in
  `infrastructure/stacks/pipeline_stack.py`.

## Tests

`pytest tests/unit tests/property` — 418 tests, full suite runs in ~2 min warm.

`pytest tests/integration` — additional moto-backed end-to-end flows.

Property-based tests use Hypothesis; profiles (`fast`, `default`, `ci`) live in `tests/conftest.py`.

## Pointers

| Doc | Scope |
|---|---|
| Doc | Scope |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Cascade decision tree, module boundaries, data flow, failure modes |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | CDK deploy, post-deploy wire-up, smoke tests, rollback |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | Runbook: alarms, common incidents, KMS rotation |
| [docs/SECRETS.md](docs/SECRETS.md) | Web UI password, Secrets Manager pattern, rotation procedure |
| [docs/COST_ANALYSIS.md](docs/COST_ANALYSIS.md) | Per-model cost breakdown and monthly idle baseline |
| [docs/openapi.yaml](docs/openapi.yaml) | REST API spec |
