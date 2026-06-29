# Operations Runbook

Day-to-day ops for sample-ai-generated-face-detection. Assumes detection-only pipeline post-Req-22 teardown (2026-05-06). If you find references to `ai-image-generation`, Nova Canvas, or `/api/generate` in a runbook entry, that entry is stale — flag it and send a PR.

## Production inventory

| Resource | Identifier |
|---|---|
| CloudFormation stack | `AiImagePipelineStack` (us-east-1, account <ACCOUNT_ID>) |
| Detection Lambda (API) | `ai-image-detection` |
| Detection Lambda (S3 event) | `ai-image-s3-event` |
| Health Lambda | `ai-image-health` |
| Upload-URL Lambda | `ai-image-upload-url` |
| Session-check Lambda | `ai-image-webui-session-check` (server-side credential verification, reads `sample-ai-generated-face-detection/web-ui-password` from Secrets Manager) |
| Lambda@Edge basic auth | `ai-image-webui-basic-auth-v2` (replaces v1, which is held by edge replicas until ~24h after May 16 detach — manual delete after that) |
| API Gateway | `cw8i4caqti` |
| CloudFront distribution | `<distribution-id>` (`<your-cloudfront-domain>`) |
| Intake bucket | `ai-images-to-analyze-<ACCOUNT_ID>-us-east-1` |
| Web UI bucket | `ai-image-webui-<ACCOUNT_ID>-us-east-1` |
| Detection DDB | `ai-detection-results` + `by-tenant-content-hash` GSI |
| Rate-limit DDB | `generation-rate-limits` (name retained for continuity) |
| SNS topic | `ai-detection-alerts` |
| KMS key (retained, no live use) | `64eab2d2-31a7-42b0-885d-27514270462c` |
| Bedrock guardrail | `3pvy0qymc75r` (eu-west-1) |
| SageMaker endpoints | `ai-image-detector`, `ai-composite-specialist` |

## Alarms

| Alarm | Metric | Threshold | Action |
|---|---|---|---|
| `DetectionLatencyHigh` | `ai-image-detection` p95 duration | > 25 s for 2×5 min | SNS publish |
| `DetectionErrors` | `ai-image-detection` errors | ≥ 5 in 5 min | SNS publish |
| `S3EventErrors` | `ai-image-s3-event` errors | ≥ 5 in 5 min | SNS publish |

Subscribe your email to the `ai-detection-alerts` SNS topic during deploy.

## Common incidents

### Detection Lambda returning HTTP 500

```bash
aws logs tail /aws/lambda/ai-image-detection --region us-east-1 --since 10m --format short
```

Look for the structured `error_code` field:

| error_code | Likely cause | Fix |
|---|---|---|
| `DETECTION_FAILED` | Downstream AWS service error; read `error_message` for details | Usually transient — retry once |
| `AGENT_INVOCATION_FAILED` | AgentCore Runtime path (dormant); should not happen with `AGENTCORE_RUNTIME_ARN` unset | Verify `AGENTCORE_RUNTIME_ARN` is empty |
| `AGENT_TIMEOUT` | Bedrock or SageMaker call exceeded the tool's read timeout | Check CloudWatch for `tool_name="..."` duration_ms spikes; consider raising the tool's `read_timeout` |
| `BEDROCK_THROTTLED` | Bedrock back-pressure on Nova / Claude / Opus | Throttling is recorded as a soft failure — cascade continues. Persistent throttles need an AWS support ticket to raise quotas |
| `GUARDRAIL_VIOLATION` | Bedrock guardrail rejected the vision-model output | Expected on adult / violent content. Not a real error — filter out of alarm metric if it becomes noisy |
| `ENDPOINT_COLD` | SageMaker endpoint cold-started, tripped the 6 s read-timeout | Orchestrator falls through to Nova automatically; verify `ProvisionedConcurrency=1` on `ai-image-detector` |
| `IMAGE_BYTES_MISSING` | Malformed base64 payload | Usually a client bug; inspect the request body |
| `INTERNAL_SERVER_ERROR` | Unhandled Python exception | Read the traceback in CloudWatch |

### Web UI shows "Couldn't analyze this image"

1. Check CloudFront invalidation is done: `aws cloudfront list-invalidations --distribution-id <distribution-id>`
2. Hard refresh the browser (the deploy stamps filenames so this is usually enough)
3. Check the browser console for a 403 — indicates the basic-auth Lambda@Edge is reachable but the credentials are wrong, or `web/config.js` has an empty `apiBase`
4. Check the `/api/detect` call in the browser Network tab. 502/504 → backend issue (see below); 403 → `apiBase` is pointing at CloudFront instead of API Gateway

### "Couldn't analyze this image" → 504 Gateway Timeout

If the browser Network tab shows the failed `/api/detect` request as
`504 Gateway Timeout` with response header
`X-Amzn-Errortype: InternalServerErrorException`, the Lambda exceeded
API Gateway's 29-second integration timeout.

Confirm by tailing the Lambda log for the request id:

```bash
aws logs tail /aws/lambda/ai-image-detection --since 5m --region us-east-1 \
  --format short --filter-pattern "<request-id>"
```

If the `REPORT` line shows `Duration: 29000+ ms`, the call ran past
the API Gateway ceiling. The Lambda completed successfully but the
client never saw the response.

Fix: confirm the UI is sending `fast_mode: true` in the body
(`web/app.js`). If yes and the call still times out, the Phase A
cascade itself is slow — check Bedrock latency in `eu-west-1`, or
file a quota-increase ticket to raise the API Gateway integration
timeout above 29 s (see `docs/ARCHITECTURE.md` "fast_mode" section).

### Cache-hit path returning stale data

Purge via the UI (there's a "Purge cache" button in the admin view) or directly:

```bash
aws dynamodb delete-item \
  --table-name ai-detection-results \
  --key '{"image_id":{"S":"<image_id>"},"tenant_id":{"S":"<tenant>"}}' \
  --region us-east-1
```

Or bypass the cache on a per-request basis by setting `force_fresh: true` in the POST body. The UI does this automatically on every "Analyze" click.

### Bedrock access denied

```
User: arn:aws:sts::...:assumed-role/AiImagePipelineStack-DetectionLambdaServiceRole...
is not authorized to perform: bedrock:InvokeModel on resource:
arn:aws:bedrock:eu-west-1:...:inference-profile/eu.anthropic.claude-...
```

Re-apply the Bedrock IAM policy:

```bash
aws iam put-role-policy \
  --role-name <detection-lambda-role> \
  --policy-name BedrockAgentVisionInvoke \
  --policy-document file://build/bedrock_invoke_policy.json \
  --region us-east-1
```

## Runbooks

### Rotate the web UI password

The web UI password is the source-of-truth credential for sign-in.
It lives in AWS Secrets Manager (`sample-ai-generated-face-detection/web-ui-password`,
us-east-1) and is read at request time by the regional
`ai-image-webui-session-check` Lambda. Rotating is a one-line
operation:

```bash
aws secretsmanager update-secret \
  --secret-id sample-ai-generated-face-detection/web-ui-password \
  --secret-string '{"users":{"ravi":"<new-ravi-password>","admin":"<new-admin-password>"}}' \
  --region us-east-1
```

That's it. Each username gets its own password (per-user passwords,
May 2026). New logins pick up the change within 300 seconds (the
in-memory cache TTL on the Session_Check_Lambda) — no redeploy, no
script. Existing valid `session` cookies stay valid until their
12-hour `Max-Age` expires; users with active sessions are not signed
out.

To force the change to propagate immediately, bump any environment
variable on the Lambda so the container restarts and the cache
clears:

```bash
aws lambda update-function-configuration \
  --function-name ai-image-webui-session-check \
  --environment 'Variables={ROTATION_TIMESTAMP='"$(date -u +%s)"',...all-other-vars...}' \
  --region us-east-1
```

(In practice the 300-second wait is fine — pre-warn users if you
need a hard cutoff.)

### Rotate the HMAC signing key (`SESSION_SECRET`)

`SESSION_SECRET` (the HMAC seed used to sign the cookie) lives at
`src/auth/session_secret.py` and is bundled into both the regional
Lambda zip and the Lambda@Edge zip. Rotating it requires editing the
constant and running `cdk deploy AiImagePipelineStack`. Both
function versions flip together. Existing cookies signed with the
old value will fail verification on the next navigation, forcing
users to sign in again — coordinate with users before rotating.

### Rotate the KMS signing key

The signing key is retained for any historical C2PA-signed image even though the live cascade no longer calls C2PA. Detection only ever needed `kms:GetPublicKey` / `kms:Verify` on this key, and as of May 2026 even that path is unused — the key sits idle. Rotating doesn't require re-deploying any tooling.

```bash
aws kms enable-key-rotation \
  --key-id 64eab2d2-31a7-42b0-885d-27514270462c \
  --region us-east-1
```

Or manually rotate by creating a new key and updating `KMS_SIGNING_KEY_ARN` in both Lambda env vars. Historical manifests signed with the old key will fail verification afterwards — plan the rotation window accordingly.

### Cost monitoring

Nova Pro + Claude Sonnet + Opus per-invocation costs dominate the monthly bill. Track via Cost Explorer:

```bash
aws ce get-cost-and-usage \
  --time-period Start=$(date -u -v-7d +%Y-%m-%d),End=$(date -u +%Y-%m-%d) \
  --granularity DAILY \
  --metrics UnblendedCost \
  --filter file://<(echo '{"Dimensions":{"Key":"SERVICE","Values":["Amazon Bedrock"]}}')
```

Deep analysis mandatory (Req 21) moved the per-upload Bedrock cost from ~$0.00002 (pixel-only short-circuit) to ~$0.015 (Nova + Sonnet). At low volumes this is invisible; at high volumes it dominates. See [docs/COST_ANALYSIS.md](COST_ANALYSIS.md).

### Emergency: disable the agent path

If the agent path is misbehaving and you need to fall back to the legacy SageMaker pipeline:

```bash
python3 - <<'PY'
import json, subprocess
for fn in ("ai-image-detection", "ai-image-s3-event"):
    raw = subprocess.check_output([
        "aws", "lambda", "get-function-configuration",
        "--function-name", fn, "--region", "us-east-1",
        "--query", "Environment.Variables", "--output", "json",
    ])
    env = json.loads(raw)
    env["USE_AGENT"] = "false"
    subprocess.check_call([
        "aws", "lambda", "update-function-configuration",
        "--function-name", fn, "--region", "us-east-1",
        "--environment", json.dumps({"Variables": env}),
    ])
PY
```

The legacy `DetectionPipeline` (SageMaker pixel detector only, no vision LLMs, no face-forensics) takes over. Verdict quality drops but the pipeline becomes much cheaper and faster.

## Teardown

See the destructive section of `docs/DEPLOYMENT.md`. Do not run it unless you actually want to destroy the deployment.
