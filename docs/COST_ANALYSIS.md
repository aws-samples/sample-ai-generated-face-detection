# Cost Analysis

Detection-only pipeline (post-Req-22 teardown, 2026-05-06). Generation-era costs (Nova Canvas, Titan v2) are excluded because those resources no longer exist.

All figures are us-east-1 on-demand pricing plus eu-west-1 Bedrock pricing at the time of writing. Bedrock dominates — Lambda, S3, DynamoDB, Rekognition, SageMaker Serverless are small contributors.

> Check current prices at [Bedrock pricing](https://aws.amazon.com/bedrock/pricing/), [Rekognition pricing](https://aws.amazon.com/rekognition/pricing/), [SageMaker pricing](https://aws.amazon.com/sagemaker/pricing/), and [Lambda pricing](https://aws.amazon.com/lambda/pricing/) before planning a deployment. Numbers here are illustrative.

## Per-request cost breakdown

### Deep-analysis path (Req 21 — every UI upload)

Every upload runs the full cascade: Rekognition celebs → EXIF → pixel → (Nova/Haiku AND Claude Sonnet, dispatched in parallel) → face_forensics → (optional) Opus → (optional) Phase B/C. C2PA was removed from the cascade on 2026-05-13.

| Line item | Unit price | Per request |
|---|---|---|
| Rekognition `RecognizeCelebrities` | $0.001 | $0.001 |
| Rekognition `DetectFaces` + `DetectLabels` (Phase B, conditional) | $0.001 × 2 | $0.002 (only when Phase B fires) |
| SageMaker Serverless `ai-image-detector` | ~$0.00002 per invoke | ~$0.00002 |
| Bedrock Claude Haiku 4.5 (sole first-pass vision) | ~$0.001 | ~$0.001 |
| Bedrock Claude Sonnet 4.6 | ~$0.008 | $0.008 |
| Bedrock Claude Opus 4.7 (conditional) | ~$0.024 | $0.024 (only ~15-30 % of traffic) |
| Bedrock Guardrail `ApplyGuardrail` | ~$0.001 per invoke | ~$0.001 |
| KMS `Verify` + `GetPublicKey` (cached) | $0.03 / 10k ops | ~$0.00001 |
| S3 GET (intake bucket) | $0.0004 / 1k | ~$0.0000004 |
| DynamoDB write (1 row to detection-results) | $1.25 / M WCU | ~$0.000001 |
| Lambda (3 GB × ~20 s) | $0.0000166667/GB-s | ~$0.001 |
| API Gateway | $3.50 / M requests | ~$0.0000035 |

**Typical upload (no Opus, no Phase B/C): ~$0.014 per request.**
**Worst case (Opus + Phase B + Phase C): ~$0.05 per request.**

### Cache-hit path (Req 15 — within 24 h)

| Line item | Per request |
|---|---|
| S3 GET (intake bucket) | ~$0 |
| DynamoDB Query on content-hash GSI | ~$0 |
| Lambda (3 GB × 0.5 s) | ~$0.000025 |
| API Gateway | ~$0.0000035 |

**~$0.00003 per cache hit.** Three orders of magnitude cheaper than a fresh run.

### Short-circuit path (non-UI callers only)

When a non-UI caller (S3-event Lambda, batch SDK) passes `deep_analysis: false`, the orchestrator short-circuits on the cheapest signal that's confident:

| Short-circuit | Cost |
|---|---|
| EXIF fast-path (recent phone photo) | ~$0.001 (Rekognition celeb) + ~$0 (EXIF) = **~$0.001** |
| Pixel-decisive (<0.15 or >0.85) | ~$0.001 + ~$0 + ~$0.00002 = **~$0.001** |
| Nova-decisive (<0.40 or >0.65) | ~$0.001 + ~$0 + ~$0.00002 + ~$0.004 = **~$0.005** |
| Nova + Claude band | ~$0.005 + ~$0.008 = **~$0.013** |

## Fixed / monthly baseline

| Resource | Monthly cost at idle |
|---|---|
| SageMaker Serverless `ai-image-detector` (ProvisionedConcurrency=1) | ~$10 |
| SageMaker Serverless `ai-composite-specialist` (aliased to `ai-image-detector`; no extra cost) | $0 |
| S3 storage (intake bucket, <1 GB typical) | ~$0.023 |
| DynamoDB (on-demand, 0 ops) | $0 |
| KMS asymmetric key (retained for any historical C2PA-signed image; the live cascade no longer calls C2PA) | $1.00 |
| CloudWatch Logs (30-day retention) | ~$0.50 |
| CloudWatch alarms | $0.10/alarm × 3 = $0.30 |
| CloudFront distribution (low traffic) | ~$1 |
| Lambda@Edge basic auth | ~$0 at low volume |
| **Baseline** | **~$13/month** |

Baseline is dominated by the SageMaker Serverless `ProvisionedConcurrency=1` setting — needed to prevent cold starts from tripping the 6 s read-timeout guard on the pixel detector. Scaling it back to 0 would drop the monthly baseline to ~$3 but at the cost of occasional `ENDPOINT_COLD` short-circuits on low-traffic periods.

## Cost-control levers

1. **Content-hash cache** (`by-tenant-content-hash` GSI on `ai-detection-results`). Re-uploads of the same image within 24 h bypass the entire cascade. Saves ~$0.014 per cached hit.
2. **Turn off deep analysis** on the S3-event path (non-UI). The S3 event already defaults to `deep_analysis: false`, so S3-triggered analyses short-circuit when the pixel detector is confident. UI uploads still pay the full ~$0.014.
3. **Skip Opus** by tightening the uncertain band. Widening the `[0.40, 0.65]` band (e.g. to `[0.30, 0.80]`) reduces Opus invocations — but at the cost of less tiebreaker coverage. Not recommended without a metrics-driven reason.
5. **Scale SageMaker Serverless to zero** (`ProvisionedConcurrency=0`). Saves ~$10/month; costs occasional cold-start fallthroughs to Nova which is ~$0.004 per hit.
6. **Lambda memory tuning**. The detection Lambda runs for 15-25 s on deep-analysis uploads; memory is mostly network idle. Dropping from 3 GB to 2 GB would save ~30 % of Lambda cost with minimal CPU impact.
7. **Bedrock Provisioned Throughput**. Only worth it at sustained >100 uploads/minute; otherwise on-demand wins.

## Example monthly costs

Assuming 100 % Claude Haiku on the first-pass vision model (post-canary), 20 % cache-hit rate, 20 % Opus rate, 10 % Phase B/C rate.

| Scenario | Detections/mo | Bedrock cost | SageMaker cost | Fixed | Est. monthly |
|---|---|---|---|---|---|
| Pilot (internal testing) | 500 | ~$7 | ~$0 | ~$13 | **~$20** |
| Low-traffic prod | 10,000 | ~$140 | ~$0.20 | ~$13 | **~$155** |
| Mid-traffic prod | 100,000 | ~$1,400 | ~$2 | ~$13 | **~$1,420** |
| High-traffic prod | 1,000,000 | ~$14,000 | ~$20 | ~$13 | **~$14,000** |

At high volume, Bedrock is ~99 % of the total. If cost becomes a constraint, the biggest lever is:
- Disable deep-analysis mandatory on the UI (saves ~90 % on short-circuit-eligible uploads)

Both are UX regressions — exercise sparingly.

## Monitoring

```bash
# Last 7 days of Bedrock spend, by day
aws ce get-cost-and-usage \
  --time-period Start=$(date -u -v-7d +%Y-%m-%d),End=$(date -u +%Y-%m-%d) \
  --granularity DAILY \
  --metrics UnblendedCost \
  --filter '{"Dimensions":{"Key":"SERVICE","Values":["Amazon Bedrock"]}}'

# SageMaker Serverless
aws ce get-cost-and-usage \
  --time-period Start=$(date -u -v-7d +%Y-%m-%d),End=$(date -u +%Y-%m-%d) \
  --granularity DAILY \
  --metrics UnblendedCost \
  --filter '{"Dimensions":{"Key":"SERVICE","Values":["Amazon SageMaker"]}}'
```

If in doubt, enable AWS Cost Explorer with a `project=ai-image-pipeline` tag (the CDK stack sets it) and watch the first billing cycle.
