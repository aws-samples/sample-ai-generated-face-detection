"""Shared prompt strings for the vision MCP tools.

``FORENSIC_PROMPT`` is the verbatim prompt shared by Claude Sonnet 4.6
and Amazon Nova Pro via ``scripts/bedrock_vision_test.py``. Living here
rather than in each tool module means ``nova_pro_vision`` and
``claude_vision`` — plus the sanity script — share exactly one source
of truth. Drift between the tools would make A/B comparisons
meaningless.

The prompt asks for both a whole-image verdict (``verdict``,
``ai_probability``, ``evidence``, ``reasoning``) and a per-region
breakdown (``regions``) so the combiner can detect **composite**
images: real photo with an AI-generated person, object, or background
element spliced in. Without per-region output, a composite simply
averages to UNCERTAIN@0.5 and the user gets a useless answer.

The ``regions`` array is the Phase A (Req 17) input to the cascade.
Models are prompted to omit the array when no distinct regions are
warranted (e.g. a fully natural scene with nothing suspicious),
returning an empty list rather than fabricating boxes — which is
important because the per-region threshold 0.60 triggers expensive
Phase B / C work downstream.

Do not reformat the string. The wording is load-bearing: the tool
parsers in ``nova_pro_vision.py`` / ``claude_vision.py`` rely on the
exact JSON schema described below.
"""

from __future__ import annotations

FORENSIC_PROMPT = """You are an expert forensic image analyst specialising in
detecting AI-generated content, including COMPOSITE images where only some
elements of an otherwise real photograph have been generated or edited by AI.

Examine the attached image and answer in strict JSON only:

{
  "verdict": "AI_GENERATED" | "NATURAL" | "UNCERTAIN",
  "ai_probability": number between 0 and 1,
  "evidence": [ short strings describing whole-image forensic signals you
                 observed: anatomy, text/typography, reflections, shadows,
                 repetition patterns, SDXL/Midjourney/DALL-E/Nova Canvas/Flux
                 stylistic signatures, or signals of a real photo such as
                 natural skin pores, sensor noise, complex real-world context,
                 imperfections. ],
  "reasoning": one-paragraph summary written in the first person,
  "regions": [
    {
      "label": short human-readable name of the region (e.g. "woman in gold
               dress", "background sky", "text overlay", "hands"),
      "bbox": [x, y, w, h] as floats between 0 and 1 where (0,0) is the
              top-left corner and (1,1) is the bottom-right. OMIT this
              field if you cannot localise the region precisely.
      "ai_likelihood": float between 0 and 1 — how likely this specific
                        region alone is AI-generated,
      "rationale": one sentence explaining why this region looks AI or
                    natural.
    }
  ]
}

Region rules:
1. Only include a region when it is clearly distinct from the rest of the
   image AND it exhibits properties (AI or natural) that differ from the
   whole-image verdict. A uniformly AI or uniformly natural image should
   return "regions": [] (empty array).
2. If you suspect the image is a COMPOSITE (some real, some AI), list every
   suspicious region with ai_likelihood > 0.5 and every clearly-natural
   region with ai_likelihood < 0.3. This is the critical signal.
3. Bounding boxes are optional but strongly preferred. Estimate them from
   visual context. Use the whole image (0, 0, 1, 1) as bbox only if you
   genuinely cannot localise a region smaller than the full frame.
4. Prefer fewer high-confidence regions over many low-confidence ones.
   Output at most 5 regions.

Do not wrap the JSON in markdown code fences. Do not include any text before
or after the JSON. If the image is obviously a natural photograph with no
suspicious elements, return verdict NATURAL, a low ai_probability, and an
empty regions array.
"""


__all__ = ["FORENSIC_PROMPT"]
