"""MCP tools exposed by the Detection_Agent.

Phase 1 tools (Req 4-8): exif_check, nova_pro_vision, claude_vision,
combine_evidence — the core EXIF → Nova → Claude → combine decision
tree. The original cascade also had ``c2pa_check`` between EXIF and
the vision LLMs; it was removed in May 2026 because the c2pa-python
library wasn't bundled in the Lambda zip and the practical hit rate
on consumer-uploaded images is effectively zero (WhatsApp / phone
apps strip C2PA manifests).

Phase B / C tools (Req 17): rekognition_regions and
specialist_composite_check — only invoked when Phase A's structured
region output flags a potential composite image.

Pixel-check tool (cascade Layer 3): sagemaker_pixel_check — a cheap
pixel-level classifier that runs before Nova / Claude. Confident
verdicts short-circuit the expensive vision LLMs; uncertain verdicts
fall through to them. Gives us a pixel signal for the cost of a
single SageMaker Serverless invocation.

Face-forensics tool (May 2026): face_forensics_check — Rekognition
DetectFaces + per-face SageMaker classification. Specifically
designed to catch face-swap composites that whole-image classifiers
miss because the surrounding real context drowns out the AI face's
artifacts.

See :class:`~src.agent.inline_orchestrator.InlineAgentOrchestrator`
for how the cascade wires these together.
"""

from __future__ import annotations

from .claude_opus_tiebreaker import claude_opus_tiebreaker as claude_opus_tiebreaker
from .claude_vision import claude_vision as claude_vision
from .combine_evidence import combine_evidence as combine_evidence
from .exif_check import exif_check as exif_check
from .face_forensics_check import face_forensics_check as face_forensics_check
from .nova_pro_vision import nova_pro_vision as nova_pro_vision
from .rekognition_celebrities import (
    rekognition_celebrities as rekognition_celebrities,
)
from .rekognition_regions import rekognition_regions as rekognition_regions
from .sagemaker_pixel_check import sagemaker_pixel_check as sagemaker_pixel_check
from .specialist_composite_check import (
    specialist_composite_check as specialist_composite_check,
)

__all__ = [
    "exif_check",
    "sagemaker_pixel_check",
    "face_forensics_check",
    "nova_pro_vision",
    "claude_vision",
    "claude_opus_tiebreaker",
    "combine_evidence",
    "rekognition_regions",
    "rekognition_celebrities",
    "specialist_composite_check",
]
