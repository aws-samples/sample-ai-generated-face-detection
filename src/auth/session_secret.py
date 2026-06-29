"""Shared HMAC signing key for the web-UI session cookie.

This value is bundled into BOTH the regional ``Session_Check_Lambda``
zip (it issues cookies) AND the Lambda@Edge ``basic_auth`` zip (it
verifies cookies). The two functions MUST stay byte-equivalent at
runtime (Req 3.4) so a cookie issued by the regional Lambda is
accepted by the edge function and vice versa.

Why a literal rather than an environment variable or a Secrets Manager
fetch:

- Lambda@Edge does not support environment variables on viewer-request
  triggers and synchronous Secrets Manager fetches at viewer-request
  time blow the latency budget (Req 3.4 enforces "same value at
  runtime", and a runtime fetch is not feasible at the edge).
- Bundling a single source-of-truth module into both zips keeps the
  rotation contract honest: editing this file and redeploying the
  stack atomically updates both function versions (Req 3.5, 10.4).

Rotation procedure:

1. Edit ``SESSION_SECRET`` below to a fresh long random string.
2. Run ``cdk deploy AiImagePipelineStack``. CDK publishes a new
   immutable Lambda@Edge version and a new regional Lambda version
   from the same synthesised assets, so the edge function and the
   regional function flip together.
3. Existing valid ``session`` cookies on users' browsers were signed
   with the previous value and will fail verification. They will be
   bounced to ``/login.html`` and re-issued with the new value on
   their next sign-in.

The value below is the literal that previously lived in
``infrastructure/edge/basic_auth.py`` (kept byte-equivalent so cookies
issued before this refactor stay valid).
"""

# Rotate every 90 days or on suspected compromise. See module docstring.
SESSION_SECRET: str = "change-me-to-a-long-random-string-rotate-every-90-days"
