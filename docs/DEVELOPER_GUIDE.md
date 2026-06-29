# Developer Guide

## Getting set up

```bash
git clone <repo>
cd <repo>

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install pytest pytest-asyncio pytest-cov hypothesis \
  "moto[s3,dynamodb,sns,kms,sagemaker]"

# Optional — for deploying
pip install -r infrastructure/requirements.txt
```

Run the tests:

```bash
pytest tests/unit tests/property -q
```

Expected: **321 passed** in ~55 s warm. Integration tests (`tests/integration/`) run against moto-mocked AWS and are slower.

## Repository layout

| Path | Purpose |
|---|---|
| `src/` | Detection library — pure Python, no AWS calls at import time |
| `src/agent/` | Agentic detection path (the one that ships today) |
| `src/agent/tools/` | MCP tools the orchestrator calls |
| `lambda_handlers/` | Thin adapters between Lambda/API Gateway events and `src/` |
| `infrastructure/` | AWS CDK stack (Python) |
| `web/` | Static web UI (CloudFront + S3) |
| `scripts/` | Deploy + one-time setup scripts |
| `tests/unit/` | Fast, mocked unit tests |
| `tests/property/` | Hypothesis property tests (100+ iterations each under the `ci` profile) |
| `tests/integration/` | End-to-end flows against moto-mocked AWS |
| `docs/` | Architecture, deployment, ops, API spec, diagrams |
| `.kiro/specs/agentic-image-detection/` | Requirements, design, task list (Req 1-22) |

## Module conventions

- **AWS clients go through `src.aws_clients.AWSClientsFactory`**. Don't call `boto3.client(...)` directly in production code — it breaks the test fixtures. (Tool modules like `src/agent/tools/claude_vision.py` are an exception — they call `boto3.client` locally so per-test `monkeypatch` stays a one-liner; see their module docstrings.)
- **Config is loaded once at import time** from env vars via `src.config.Config`. In tests, use `monkeypatch.setattr(Config, ...)` to override per-test.
- **Exceptions derive from `PipelineException`**. Each carries `http_status` and `error_code`; Lambda handlers convert them to API responses via `to_dict()`.
- **Logging** uses `src.logger.get_logger(__name__)`. Always pass context as `extra={"request_id": ..., "image_id": ..., "tenant_id": ...}` — the JSONFormatter picks these up.
- **MCP tools** are plain Python callables decorated with `@timed("<tool_name>")` from `src/agent/tools/_timing.py`. The decorator adds `tool_name` + `duration_ms` to the return dict, converts raised exceptions into `{error_code: "TOOL_EXCEPTION", ...}`, and enforces a 30 s soft deadline.
- **Tool return shapes** are pinned by JSON schema in `src/agent/tools/_schema.py`. Add a schema when you add a tool; property tests `test_properties_agent_response_schema.py` validate every tool against its schema on every Hypothesis example.

## Adding a new feature

1. Update `.kiro/specs/agentic-image-detection/requirements.md` with a new requirement in EARS format (WHEN… THE system SHALL…).
2. Extend `design.md` with any new module / data-flow / property.
3. If touching the API surface, update `docs/openapi.yaml`.
4. Add tasks to `tasks.md` covering the implementation, tests, and deploy steps.
5. Write a failing test first:
   - Unit test for deterministic logic.
   - Property test (Hypothesis) for universally-quantified behaviour.
   - Integration test for flows that touch multiple AWS services (use the `aws_setup` fixture).
6. Implement until green. `pytest --cov=src` should stay ≥ 80 %.
7. If the change touches infra, update `infrastructure/stacks/pipeline_stack.py` and run `cd infrastructure && python app.py` to synth locally.
8. Deploy via `aws lambda update-function-code` (not `cdk deploy` — it clobbers env vars).

## Adding a new MCP tool

End-to-end walkthrough for wiring a new step into the cascade:

1. Create `src/agent/tools/<tool_name>.py`:
   ```python
   from src.agent.tools._timing import timed

   @timed("<tool_name>")
   def <tool_name>(image_bytes_b64: str, *, request_id: str) -> Dict[str, Any]:
       ...
       return {"my_key": ..., "confidence": ...}
   ```
2. Define the return schema in `src/agent/tools/_schema.py`. Follow the existing shapes (success branch + error branch).
3. Re-export from `src/agent/tools/__init__.py`.
4. Wire the call site in `src/agent/inline_orchestrator.py::invoke` at the appropriate step.
5. Add the new response key to `_ALLOWED_RESPONSE_KEYS` in `src/agent/runtime_client.py` so the AgentCore path (dormant) won't reject it as malformed.
6. If the tool writes anything DynamoDB-side, thread the new field through `src/agent/tools/combine_evidence.py` so it lands on the Evidence_Record.
7. Unit tests: `tests/unit/test_<tool_name>.py`. Follow the pattern in `tests/unit/test_claude_haiku_vision.py` — one test per documented error surface, one for the happy path.
8. Property test (optional but recommended): add a case to `tests/property/test_properties_inline_orchestrator.py` covering the new step in the cascade.
9. IAM: update `build/bedrock_invoke_policy.json` if the tool calls Bedrock or Rekognition. Apply via `aws iam put-role-policy` to both Lambda roles.
10. Deploy the Lambda zip via `aws lambda update-function-code` on `ai-image-detection` AND `ai-image-s3-event`.

## Testing cheatsheet

```bash
# Fast inner loop
pytest tests/unit -q

# Property tests only (default Hypothesis profile = 15 examples; use the `ci` profile for 200)
HYPOTHESIS_PROFILE=ci pytest tests/property -q

# Integration tests (moto-mocked AWS)
pytest tests/integration -q

# Single test by name
pytest tests/ -k test_happy_path -v

# Coverage with missing lines
pytest tests/unit tests/property --cov=src --cov-report=term-missing
```

Useful fixtures (see `tests/conftest.py`):

| Fixture | Use |
|---|---|
| `sample_image` | Deterministic 256×256 RGB PIL image |
| `sample_image_bytes` | Same image as PNG bytes |
| `moto_aws` | Activates the moto AWS mocks |
| `aws_setup` | Full AWS topology: intake bucket, 2 DDB tables, SNS topic |

The `_reset_aws_clients_factory` fixture runs automatically and clears the client singleton so moto mocks actually take effect.

## Common pitfalls

- **"Float types are not supported. Use Decimal types instead."** — DynamoDB rejects Python floats. Use `src.storage._to_dynamodb_safe(item)` or the convenience helper in `src/agent/tools/combine_evidence.py`.
- **`calculate_ttl` returning the wrong number** — always use `src.utils.calculate_ttl`. `datetime.utcnow().timestamp()` adds the local timezone offset because the naive datetime is interpreted as local time; we use a tz-aware UTC datetime instead.
- **Hypothesis health-check error about function-scoped fixtures** — add `suppress_health_check=[HealthCheck.function_scoped_fixture]` to the `@settings(...)` decorator. The project's fixtures are safe to reuse across generated examples.
- **`c2pa` ImportError at Lambda cold start** — the live cascade no longer calls C2PA (the `c2pa_check` MCP tool was deleted in May 2026). The remaining `src/provenance.py` is a stub kept only so the legacy `src/detection.py` SageMaker code path doesn't crash on import. If you see a real C2PA `ImportError` from the legacy path, check the `_C2PA_AVAILABLE` flag in the stub.
- **`cdk deploy` wiped my env vars** — known limitation. Always use targeted `aws lambda update-function-configuration` with the merge-pattern script in `build/canary_env_update.py` to preserve custom keys.
- **Web UI shows stale bundle** — the deploy script stamps `app.{timestamp}.js` / `styles.{timestamp}.css` filenames to bust cache. If you bypass the script and upload `app.js` directly, CloudFront will serve the old version until the TTL expires.
- **`renderCelebrities is not defined` style errors in the browser** — the pre-flight lint (`scripts/lint_app_js.js`) catches these. If you see one in production, someone bypassed the deploy script.

## Web-UI deploy

```bash
bash scripts/deploy_web_bundle.sh
```

Pre-flight checks:
1. `scripts/lint_app_js.js` catches undefined identifier references
2. Config guard rejects empty `apiBase`
3. File stamping busts CloudFront cache

Do NOT upload individual files directly to S3 — the stamping is the only thing preventing cache-collision bugs.

## Building the Lambda zip locally

The CDK asset builder in `infrastructure/stacks/pipeline_stack.py::_build_lambda_asset` stages code + deps into `build/lambda_asset/` without Docker. To trigger it manually:

```bash
python3 - <<'PY'
import os
from infrastructure.stacks.pipeline_stack import _build_lambda_asset
repo_root = os.getcwd()
_build_lambda_asset(repo_root, os.path.join(repo_root, "build", "lambda_asset"))
PY
```

Then re-zip and push as described in `docs/DEPLOYMENT.md` section 7.

## Regenerating the architecture diagrams

```bash
python docs/diagrams/generate_diagrams.py
```

Requires Graphviz (`brew install graphviz` or equivalent). Output lands in `docs/diagrams/*.png` and is committed to git so GitHub / renderers display it in the README.

## Releasing

1. Update requirements / design / tasks docs with any changes.
2. Run the full suite: `pytest tests/unit tests/property --cov=src`.
3. Lint the web bundle: `node scripts/lint_app_js.js web/app.js`.
4. `./scripts/deploy.sh diff` — review the CDK diff.
5. Deploy Lambda code via targeted `update-function-code` (not `cdk deploy`).
6. Deploy web bundle via `scripts/deploy_web_bundle.sh`.
7. Smoke-test (see `docs/DEPLOYMENT.md` section 6).
