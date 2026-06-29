# Secrets and credentials

This file documents where secrets live, how the deployed system gets
them, and how to rotate them. The committed source contains no real
secrets — `grep -rn "REDACTED"` should turn up nothing outside spec
docs that reference the historical pattern.

![Lambda@Edge HMAC auth flow](diagrams/auth_flow.png)

## Web UI password

| Aspect | Value |
|---|---|
| Source of truth | AWS Secrets Manager: `sample-ai-generated-face-detection/web-ui-password` (us-east-1, account <ACCOUNT_ID>) |
| Format | JSON `{"users": {"<username>": "<password>", ...}}` — per-user passwords (since May 2026). The current value is **not committed to the repo** — read it from Secrets Manager: `aws secretsmanager get-secret-value --secret-id sample-ai-generated-face-detection/web-ui-password --region us-east-1 --query SecretString --output text`. |
| Where it's used at runtime | `ai-image-webui-session-check` Lambda (regional, us-east-1) — reads the secret on cold start, caches in memory for 300s |
| Where it appears in the repo | Nowhere. The committed source has no placeholder, no literal, no copy. |
| Manual sync step | None. Removed in the [server-side-web-auth feature](../.kiro/specs/server-side-web-auth/design.md). |

### How sign-in works today

1. The browser loads `login.html` and submits the form to
   `POST /api/session-check` (a same-origin path proxied through
   CloudFront to the existing API Gateway).
2. `ai-image-webui-session-check` reads `sample-ai-generated-face-detection/web-ui-password`
   from Secrets Manager on cold start, caches the value in memory
   for 300 seconds, looks up the submitted username in the secret's
   `users` map (per-user passwords, May 2026), and validates the
   submitted password with a constant-time `hmac.compare_digest`
   against that user's password.
3. On success the Lambda returns `200` with `Set-Cookie:
   session=<user>.<hex-hmac>; Path=/; Secure; HttpOnly; SameSite=Lax;
   Max-Age=43200`. The cookie format is identical to the one the
   existing Lambda@Edge `ai-image-webui-basic-auth-v2` already
   verifies, so subsequent navigations are forwarded to the S3 web
   bucket without any further check.
4. On bad credentials the Lambda returns `401`. Cross-user
   combinations (e.g. `ravi` with `admin`'s password) are rejected
   the same way as any other wrong password. Ten consecutive
   `401`s from the same source IP within a 60-second window trip a
   per-IP rate limiter (`429 RATE_LIMITED`).

The Lambda@Edge keeps verifying cookies on every navigation but no
longer carries an `ALLOWED_USERS` table — the regional Lambda is the
only thing that can mint cookies, and it enforces the username
allowlist (the keys of the secret's `users` map) at sign-in time.

### Rotating the password

```bash
aws secretsmanager update-secret \
  --secret-id sample-ai-generated-face-detection/web-ui-password \
  --secret-string '{"users":{"ravi":"<new-ravi-password>","admin":"<new-admin-password>"}}' \
  --region us-east-1
```

Add or remove users by editing the `users` map. Each username gets
its own password — there is no shared password and no
`ADDITIONAL_USERNAMES` env var. The handler treats the keys of the
`users` map as the complete allow-list at sign-in time.

That's the whole runbook. New logins pick up the change within 300
seconds (the in-memory cache TTL on the Session_Check_Lambda) without
any redeploy. Existing valid `session` cookies stay valid until their
12-hour `Max-Age` expires (Req 10.3) — no forced sign-out.

If you need the change to propagate immediately, run
`aws lambda update-function-configuration --function-name
ai-image-webui-session-check ... --environment Variables={...}` to
bump any env var (this restarts the function container and clears the
cache; the next request fetches fresh).

### Rotating the HMAC signing key (`SESSION_SECRET`)

`SESSION_SECRET` is a separate concern from the user password. It is
the HMAC seed used to sign the session cookie, lives in
`src/auth/session_secret.py`, and is bundled into both the regional
Lambda zip and the Lambda@Edge zip. Rotating it requires editing the
file and running `cdk deploy AiImagePipelineStack` so both functions
flip together; existing cookies signed with the old value will fail
verification and force users to sign in again.

### IAM scope on Session_Check_Lambda

The Lambda's execution role has exactly one secrets-related
permission, scoped to the single secret ARN (Req 6.7):

```json
{
  "Sid": "ReadWebUiPasswordSecret",
  "Action": "secretsmanager:GetSecretValue",
  "Resource": "arn:aws:secretsmanager:us-east-1:<ACCOUNT_ID>:secret:sample-ai-generated-face-detection/web-ui-password-??????"
}
```

No wildcards, no `secretsmanager:*`, no `Resource: "*"`. If a future
change broadens this, the unit tests in
`tests/unit/test_pipeline_stack_session_check.py` fail.

## Other secrets

Tracked here for completeness; none are committed:

| Secret | Where | Notes |
|---|---|---|
| `BEDROCK_GUARDRAIL_ID` | Lambda env var | Set post-deploy via `aws lambda update-function-configuration` after `aws bedrock create-guardrail`. See [docs/DEPLOYMENT.md](DEPLOYMENT.md) section 3. |
| `KMS_SIGNING_KEY_ARN` | Lambda env var, output of CDK stack | Asymmetric ECC key. Retained for any historical C2PA-signed image; the live cascade no longer calls C2PA at all (removed 2026-05-13). `kms:Sign` was already removed from all IAM (Req 22 teardown). |
| `SESSION_SECRET` (HMAC seed) | `src/auth/session_secret.py`, bundled into both Lambdas | See "Rotating the HMAC signing key" above. |
| AWS API keys / signing credentials | Default AWS credential chain | Use the IAM role attached to whatever's running CDK / scripts. No long-lived access keys committed. |

## Audit and access

- Secrets Manager has CloudTrail logging on every `GetSecretValue`
  call. To see who's read the web UI password recently:
  `aws cloudtrail lookup-events --lookup-attributes
  AttributeKey=ResourceName,AttributeValue=sample-ai-generated-face-detection/web-ui-password
  --region us-east-1`. Routine reads from the
  `ai-image-webui-session-check` Lambda role are expected — at most
  one read per execution environment per 5-minute cache window.
- The `sample-ai-generated-face-detection/web-ui-password` secret has no rotation lambda
  configured. If automatic rotation is desired, attach a rotation
  function and target whatever cadence matches the use case (90-day
  rotation is a typical default).
