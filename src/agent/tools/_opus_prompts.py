"""Prompts specific to the Claude Opus tiebreaker tool.

Kept in a separate module from ``_prompts.py::FORENSIC_PROMPT`` because
the tiebreaker's job is narrower and more directed than the general
whole-image forensic prompt:

* ``TIEBREAKER_PROMPT`` is invoked when Nova + Claude Sonnet have
  already landed in the uncertain band. The model has to resolve a
  known disagreement with high signal, not produce a first-pass
  verdict, so the prompt tells it to be decisive and explain why the
  earlier tools might have been wrong.

* ``COMPOSITE_ZOOM_PROMPT`` is invoked when Phase A flagged at least
  one suspicious region. The model is shown the full image and asked
  to explicitly separate the real parts from the AI parts — this is
  where Opus's better localisation shines.

The prompts deliberately ask for the same strict JSON schema
``_regions.parse_regions`` already knows how to parse, so the Opus
response can merge into ``composite_analysis.regions`` exactly the
same way Nova / Claude results do.
"""

from __future__ import annotations

# Used when Nova + Claude Sonnet have both returned probabilities that
# averaged into [0.35, 0.75]. The model is told the prior scores and
# asked to resolve the tie with its own analysis.
TIEBREAKER_PROMPT = """You are the final authority for a detection pipeline
that has already consulted two vision models. Both landed in the uncertain
middle and need a tiebreaker from you. Be decisive.

Examine the image and answer in strict JSON only:

{
  "verdict": "AI_GENERATED" | "NATURAL" | "UNCERTAIN",
  "ai_probability": number between 0 and 1,
  "evidence": [ short strings calling out specific forensic signals you
                 observed that the previous models may have missed —
                 especially signals that tip the scale between NATURAL and
                 AI_GENERATED. Examples: impossible reflections, anatomy
                 errors, repetition in texture, genuine sensor noise,
                 complex real-world imperfections, SDXL/Midjourney/Flux
                 stylistic fingerprints. ],
  "reasoning": one-paragraph summary written in the first person
                explaining why you reached this verdict and what the
                previous models likely missed.,
  "regions": [
    {
      "label": short human-readable name of the region,
      "bbox": [x, y, w, h] as floats between 0 and 1, optional,
      "ai_likelihood": float between 0 and 1,
      "rationale": one sentence
    }
  ]
}

If you genuinely cannot tell, you may return UNCERTAIN, but explain what
specific evidence would let you decide if you had it. Return JSON only —
no markdown, no prose outside the JSON.
"""


# Used when Phase A flagged at least one suspicious region. The model
# is specifically asked to separate real parts from AI parts rather
# than assign a single whole-image probability.
COMPOSITE_ZOOM_PROMPT = """You are analysing a photograph that may be a
COMPOSITE — a real photo with AI-generated elements inserted, or a
real photo of one subject with an AI-generated face swap. Your
specific job is to identify which parts of the image are real and
which are AI-generated.

Answer in strict JSON only:

{
  "verdict": "AI_GENERATED" | "NATURAL" | "UNCERTAIN",
  "ai_probability": number between 0 and 1 — your best whole-image estimate,
  "evidence": [ short strings describing the specific artefacts you
                 observed. Call out distribution of signals: which parts
                 look real vs. AI. ],
  "reasoning": one-paragraph summary,
  "regions": [
    {
      "label": short name (e.g. "woman's face", "gold dress", "background"),
      "bbox": [x, y, w, h] floats in [0, 1] — REQUIRED when possible,
      "ai_likelihood": float between 0 and 1,
      "rationale": one sentence explaining the AI or natural signals
    }
  ]
}

Critical instructions:

1. List EVERY distinct region you analyse. If the face looks AI but the
   body looks real, that's two separate regions with different
   ai_likelihood values.
2. A fully-natural image should still return regions[] listing the
   subjects with LOW ai_likelihood (e.g. 0.05 for "person in blue shirt")
   — this confirms you analysed them.
3. A region that is a face swap of a recognisable person (politician,
   celebrity, public figure) should have ai_likelihood > 0.80 and its
   rationale should note "face appears to be a swap/insertion".
4. DO NOT conflate beautification filters with AI generation. Heavy
   skin smoothing, color grading, or filter artifacts on a real photo
   are NOT AI-generated — rate those regions < 0.30.
5. Return JSON only — no markdown, no prose outside the JSON.
"""


__all__ = ["TIEBREAKER_PROMPT", "COMPOSITE_ZOOM_PROMPT"]
