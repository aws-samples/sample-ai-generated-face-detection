"""Stub for the deprecated C2PA provenance module (May 2026).

The full ``c2pa-python``-backed implementation was removed when C2PA
was dropped from the live cascade. This stub remains because
``src/detection.py`` (the legacy ensemble pipeline, dormant in
production but still imported by some integration tests) imports
``ProvenanceVerifier`` at module load time.

The stub returns a neutral "no metadata, no signature" result on
every call. No real verification happens. The dormant detection.py
path doesn't run in production — the agent path
(``src.agent.inline_orchestrator``) is what handles real requests
and it has no C2PA dependency.

If you need real C2PA verification back, the path is:
1. Container packaging (Dockerfile.lambda) for c2pa-python
2. Restore a real ProvenanceVerifier implementation here
3. Re-add c2pa_check MCP tool to src/agent/tools/
4. Re-wire it into src/agent/inline_orchestrator
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class ProvenanceVerificationResult:
    """Stub result type — always ``has_metadata=False``."""

    has_metadata: bool = False
    signature_valid: bool = False
    ai_generated_claim: bool = False
    confidence_level: float = 0.0
    error: Optional[str] = "c2pa removed from cascade (May 2026)"


class ProvenanceVerifier:
    """Stub verifier — never finds a manifest."""

    async def verify_provenance(
        self, image, request_id: str
    ) -> ProvenanceVerificationResult:
        return ProvenanceVerificationResult()


__all__ = ["ProvenanceVerifier", "ProvenanceVerificationResult"]
