# Deployment Guide

End-to-end procedure for deploying sample-ai-generated-face-detection to a fresh AWS account. Assumes AWS CLI v2, Python 3.12, Node.js 20 (for CDK), and `uv`/`pip` are installed. The generation pipeline referenced in older deployment notes no longer exists (Req 22 teardown, 2026-05-06) — nothing below deploys Nova Canvas, Titan v2, or the `/api/generate` route.

## 1. Prereqs

- AWS account, region `us-east-1`
- Bedrock cross-region inference profiles enabled for `eu-west-1`: Nova Pro, Claude Haiku 4.5, Claude Sonnet 4.6, Claude Opus 4.7
- Python virtual env:
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -r requirements.txt
  pip install -r infrastructure/requirements.txt
  ```
- CDK bootstrap (one-time per account/region):
  ```bash
  ./scripts/deploy.sh bootstrap
  ```

## 2. Create the Bedrock guardrail

```bash
./scripts/create_guardrail.sh
# Prints the guardrail ID. Copy it.
```

## 3. CDK deploy

```bash
./scripts/deploy.sh deploy
```

Provisions:

- Intake S3 bucket, web-UI S3 bucket
- DynamoDB: `ai-detection-results` (with `by-tenant-content-hash` GSI) + `generation-rate-limits`
- Lambdas: `ai-image-detection`, `ai-image-s3-event`, `ai-image-health`, `ai-image-upload-url`, `ai-image-webui-session-check` (server-side credential verification)
- Lambda@Edge: `ai-image-webui-basic-auth-v2` (HMAC cookie auth)
- API Gateway REST API with `/api/detect`, `/api/detect/batch`, `/api/upload-url`, `/health`
- S3 event notification → detection Lambda
- SNS topic `ai-detection-alerts`
- KMS asymmetric signing key (retained for any historical C2PA-signed image; the live cascade does not call C2PA)
- CloudFront distribution with basic-auth at the edge
- CloudWatch alarms: `DetectionLatencyHigh` (25 s p95), `DetectionErrors`, `S3EventErrors`

## 4. Post-deploy wire-up

### Guardrail ID

```bash
GUARDRAIL_ID=<id_from_create_guardrail.sh>
for fn in ai-image-detection ai-image-s3-event; do
  python3 - <<PY
import json, subprocess
raw = subprocess.check_output([
    "aws", "lambda", "get-function-configuration",
    "--function-name", "$fn",
    "--region", "us-east-1",
    "--query", "Environment.Variables",
    "--output", "json",
])
env = json.loads(raw)
env["BEDROCK_GUARDRAIL_ID"] = "$GUARDRAIL_ID"
subprocess.check_call([
    "aws", "lambda", "update-function-configuration",
    "--function-name", "$fn",
    "--region", "us-east-1",
    "--environment", json.dumps({"Variables": env}),
])
print(f"$fn updated")
PY
done
```

The merge pattern (read current env, mutate in memory, write back) is mandatory because `update-function-configuration` replaces the env block wholesale — a naive `--environment Variables=...` would drop every other key.

### Web-UI CORS origin (`WEB_UI_ALLOWED_ORIGIN`)

The `ai-image-webui-session-check` Lambda only sets
`Access-Control-Allow-Origin` to the value of its
`WEB_UI_ALLOWED_ORIGIN` env var. This sample ships **no hard-coded
domain default**, so you must set it once after the first deploy to
the CloudFront domain printed as the `WebUiUrl` stack output.
Otherwise credentialed cross-origin sign-in requests are refused by
the browser.

```bash
# Take the domain from the WebUiUrl stack output, e.g. https://dXXXX.cloudfront.net/
ORIGIN="https://<your-cloudfront-domain>"
python3 - <<PY
import json, subprocess
raw = subprocess.check_output([
    "aws", "lambda", "get-function-configuration",
    "--function-name", "ai-image-webui-session-check",
    "--region", "us-east-1", "--query", "Environment.Variables", "--output", "json",
])
env = json.loads(raw)
env["WEB_UI_ALLOWED_ORIGIN"] = "$ORIGIN"
subprocess.check_call([
    "aws", "lambda", "update-function-configuration",
    "--function-name", "ai-image-webui-session-check",
    "--region", "us-east-1", "--environment", json.dumps({"Variables": env}),
])
print("WEB_UI_ALLOWED_ORIGIN set")
PY
```

```bash
# Deploy the Organika SDXL detector via the Hugging Face DLC
python3 sagemaker/package_and_deploy.py
```

Endpoint name: `ai-image-detector`. Serverless, `ProvisionedConcurrency=1` so cold starts don't trip the orchestrator's 6 s read-timeout guard.

### SageMaker composite specialist

Currently aliases to `ai-image-detector`. When you're ready to stand up a dedicated deepfake model, deploy it as `ai-composite-specialist` with the same serverless config.

### Bedrock model access

Apply `build/bedrock_invoke_policy.json` to both Lambda roles:

```bash
aws iam put-role-policy \
  --role-name AiImagePipelineStack-DetectionLambdaServiceRoleAEE6-<suffix> \
  --policy-name BedrockAgentVisionInvoke \
  --policy-document file://build/bedrock_invoke_policy.json \
  --region us-east-1

aws iam put-role-policy \
  --role-name AiImagePipelineStack-S3EventLambdaServiceRoleEC1411-<suffix> \
  --policy-name BedrockAgentVisionInvoke \
  --policy-document file://build/bedrock_invoke_policy.json \
  --region us-east-1
```

The policy scopes `bedrock:InvokeModel` + `InvokeModelWithResponseStream` to Nova Pro, Claude Haiku 4.5, Claude Sonnet 4.6, and Claude Opus 4.7 inference profiles (plus foundation-model ARNs) across the nine EU regions, and adds `rekognition:DetectFaces`, `DetectLabels`, `RecognizeCelebrities` with `Resource: "*"`.

### Agent path flag

```bash
for fn in ai-image-detection ai-image-s3-event; do
  python3 - <<PY
import json, subprocess
raw = subprocess.check_output([
    "aws", "lambda", "get-function-configuration",
    "--function-name", "$fn",
    "--region", "us-east-1",
    "--query", "Environment.Variables",
    "--output", "json",
])
env = json.loads(raw)
env["USE_AGENT"] = "true"
# VISION_CANARY_* env vars were retired in May 2026 along with the
# Haiku-vs-Nova canary. The orchestrator now calls Claude Haiku 4.5
# unconditionally on the first vision pass.
subprocess.check_call([
    "aws", "lambda", "update-function-configuration",
    "--function-name", "$fn",
    "--region", "us-east-1",
    "--environment", json.dumps({"Variables": env}),
])
print(f"$fn: USE_AGENT=true")
PY
done
```

### SNS email subscription

```bash
aws sns subscribe \
  --topic-arn arn:aws:sns:us-east-1:$(aws sts get-caller-identity --query Account --output text):ai-detection-alerts \
  --protocol email \
  --notification-endpoint you@example.com
# Confirm the email AWS sends you.
```

## 5. Web bundle deploy

```bash
bash scripts/deploy_web_bundle.sh
```

What it does:

- Pre-flight lint (`scripts/lint_app_js.js`) — catches any call site that references an undefined identifier (e.g. `renderCelebrities` before the function was declared)
- Config guard — rejects uploads when `web/config.js` has an empty `apiBase`
- Stamps `app.{timestamp}.js` + `styles.{timestamp}.css` URLs into `index.html` so every deploy busts CloudFront cache
- Uploads to the web-UI bucket
- Triggers a CloudFront invalidation for `/index.html`, `/app.js`, `/styles.css`

## 5b. Verify sign-in works

Sign-in works immediately after `cdk deploy` and
`scripts/deploy_web_bundle.sh`; there is no manual sync step. The
new `ai-image-webui-session-check` Lambda reads
`sample-ai-generated-face-detection/web-ui-password` from Secrets Manager at request time,
looks up the submitted username in the secret's `users` map (per-user
passwords, May 2026), and issues the same HMAC-signed `session`
cookie the Lambda@Edge verifies.

To confirm:

```bash
# Opens the live UI; sign in with any user/password pair from
# sample-ai-generated-face-detection/web-ui-password (the secret's users map).
open https://<cloudfront-domain>/

# Or hit the endpoint directly (each user has its own password):
curl -sS -X POST https://<cloudfront-domain>/api/session-check \
  -H 'Content-Type: application/json' \
  -d '{"username":"ravi","password":"<ravi-password>"}' \
  -i | head -20
# Expect: HTTP/2 200 + Set-Cookie session=ravi.<token>; HttpOnly; Secure;
# SameSite=Lax; Max-Age=43200; Path=/

# 2. Wrong password → 401, no Set-Cookie. Per-user passwords mean
# the admin password is NOT a valid login as user ravi.
curl -sS -X POST https://<cloudfront-domain>/api/session-check \
  -H 'Content-Type: application/json' \
  -d '{"username":"ravi","password":"<admin-password>"}' \
  -i | head -5
# Expect: HTTP/2 401, no Set-Cookie.

# Cross-user combinations are rejected with 401:
curl -sS -X POST https://<cloudfront-domain>/api/session-check \
  -H 'Content-Type: application/json' \
  -d '{"username":"ravi","password":"<admin-password>"}' \
  -i | head -5
# Expect: HTTP/2 401, no Set-Cookie.
```

Password rotation is documented in [docs/OPERATIONS.md](OPERATIONS.md) "Rotate the web UI password".

## 6. Smoke test

Upload a known public-figure image (e.g. a Wikimedia Commons press photo) to the intake bucket and hit `/api/detect`:

```bash
aws s3 cp ./bezos.jpg s3://ai-images-to-analyze-$(aws sts get-caller-identity --query Account --output text)-us-east-1/smoke/bezos.jpg

API_URL=https://<api-id>.execute-api.us-east-1.amazonaws.com/prod
awscurl --service execute-api --region us-east-1 \
  -X POST "$API_URL/api/detect" \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: smoke" \
  -d '{"s3_bucket": "ai-images-to-analyze-<account>-us-east-1",
       "s3_key": "smoke/bezos.jpg",
       "force_fresh": true,
       "deep_analysis": true,
       "fast_mode": true}'
```

Expected response shape:
- `classification`: `NATURAL` for a genuine photo, `AI_GENERATED` for a deepfake
- `celebrities`: non-empty list with `name`, `confidence`, `bbox`
- `signals_consulted`: includes `rekognition_celebrities`, `exif_check`, `sagemaker_pixel_check`, the vision LLMs (Haiku + Sonnet, dispatched in parallel), and `face_forensics_check`
- Response in 12-22 s (`fast_mode` skips Opus + Phase B/C; full cascade omitted to stay under API Gateway's 29-second integration timeout — see [docs/ARCHITECTURE.md](ARCHITECTURE.md))

## 7. Lambda code updates (without CDK)

`cdk deploy` replaces all Lambda env vars with the CDK-declared defaults, which clobbers post-deploy overrides like `BEDROCK_GUARDRAIL_ID`. Always use targeted updates instead:

```bash
# Stage the code in the CDK asset directory
cp -r src lambda_handlers build/lambda_asset/

# Re-zip and push
cd build/lambda_asset && zip -rq ../detection_update.zip . -x "*.pyc" "*/__pycache__/*" && cd -

aws lambda update-function-code \
  --function-name ai-image-detection \
  --zip-file fileb://build/detection_update.zip \
  --region us-east-1

aws lambda update-function-code \
  --function-name ai-image-s3-event \
  --zip-file fileb://build/detection_update.zip \
  --region us-east-1

aws lambda update-function-code \
  --function-name ai-image-webui-session-check \
  --zip-file fileb://build/detection_update.zip \
  --region us-east-1
```

## 8. Rollback

Every stack resource has `RemovalPolicy.RETAIN`, so `cdk destroy` does NOT delete data. The KMS signing key in particular is retained permanently — kept for any historical C2PA-signed image even though the live cascade no longer calls C2PA.

To roll back a bad Lambda deploy:

```bash
# List versions
aws lambda list-versions-by-function \
  --function-name ai-image-detection \
  --region us-east-1 \
  --query 'Versions[*].[Version,LastModified]' \
  --output table

# Point the alias at a prior version
aws lambda update-alias \
  --function-name ai-image-detection \
  --name live \
  --function-version <prior_version> \
  --region us-east-1
```

For a full teardown (destructive — only do this if you actually want to delete the account):

```bash
# Revoke IAM policies
aws iam delete-role-policy --role-name <...> --policy-name BedrockAgentVisionInvoke

# Empty + delete S3 buckets
aws s3 rm s3://ai-images-to-analyze-<account>-us-east-1 --recursive
aws s3 rb s3://ai-images-to-analyze-<account>-us-east-1

aws s3 rm s3://ai-image-webui-<account>-us-east-1 --recursive
aws s3 rb s3://ai-image-webui-<account>-us-east-1

# Delete DDB tables
aws dynamodb delete-table --table-name ai-detection-results
aws dynamodb delete-table --table-name generation-rate-limits

# Schedule KMS key deletion (30-day window; cancellable)
aws kms schedule-key-deletion --key-id alias/ai-image-c2pa-signing --pending-window-in-days 30

# Finally tear down the CDK stack
cdk destroy AiImagePipelineStack --force
```
