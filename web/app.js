/* eslint-env browser */
"use strict";

const cfg = window.APP_CONFIG || {};
const API_BASE = (cfg.apiBase || "").replace(/\/+$/, "");
const TENANT_ID = cfg.tenantId || "web-demo";

// Req 19 (refined): the verdict headline calls out "with some AI
// generated elements in it" when the classification is NATURAL but the
// whole-image probability is strictly greater than this threshold
// (raised from 0.05 to 0.15 in May 2026 — the 5% gate fired too
// readily on real photos and made the demo read as if every image
// had some AI in it). Tuned at the module level so product can
// adjust without touching render logic.
const _AI_PROBABILITY_HEADLINE_THRESHOLD = 0.15;

const $ = (id) => document.getElementById(id);
const fileInput = $("file-input");
const dropZone = $("drop-zone");
const dropLabel = $("drop-label");
const preview = $("preview");
const previewWrap = $("preview-wrap");
const detectBtn = $("detect-btn");
const resultCard = $("result-card");
const verdictEl = $("verdict");
const probabilityEl = $("probability");
const detailsEl = $("details");
const newBtn = $("new-btn");
const reAnalyzeBtn = $("re-analyze-btn");
const errorCard = $("error-card");
const errorTitle = $("error-title");
const errorDetail = $("error-detail");
const errorRetry = $("error-retry");
const uploadCard = $("upload-card");
const probFill = $("prob-fill");
const logoutBtn = $("logout-btn");

if (logoutBtn) {
  logoutBtn.addEventListener("click", () => {
    // Expire the session cookie and go to /login.html.
    document.cookie = "session=; Path=/; Max-Age=0; Secure; SameSite=Lax";
    location.replace("/login.html");
  });
}

let currentFile = null;

// ---------- UI state ----------
function showUpload() {
  uploadCard.hidden = false;
  resultCard.hidden = true;
  errorCard.hidden = true;
}
function showResult() {
  uploadCard.hidden = true;
  resultCard.hidden = false;
  errorCard.hidden = true;
}
function showError(title, detail) {
  uploadCard.hidden = true;
  resultCard.hidden = true;
  errorCard.hidden = false;
  errorTitle.textContent = title;
  errorDetail.textContent = detail || "";
}
function reset() {
  currentFile = null;
  fileInput.value = "";
  preview.removeAttribute("src");
  previewWrap.hidden = true;
  dropLabel.textContent = "Drop an image here, or click to browse";
  detectBtn.disabled = true;
  detectBtn.innerHTML = `
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor"
         stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M12 2l2.2 5.6L20 10l-5.8 2.4L12 18l-2.2-5.6L4 10l5.8-2.4z"/>
    </svg>Analyze image`;
  showUpload();
}

// ---------- File handling ----------
function pickFile(file) {
  if (!file) return;
  if (!["image/png", "image/jpeg", "image/webp"].includes(file.type)) {
    return showError("Unsupported file type",
      "Please choose a PNG, JPEG, or WebP image.");
  }
  if (file.size > 50 * 1024 * 1024) {
    return showError("File too large",
      "Please choose an image smaller than 50 MB.");
  }

  const reader = new FileReader();
  reader.onload = (e) => {
    preview.onload = () => {
      // Only reveal the preview and enable Analyze once the image has decoded.
      currentFile = file;
      dropLabel.textContent = `${file.name} — drop or click to replace`;
      previewWrap.hidden = false;
      detectBtn.disabled = false;
    };
    preview.onerror = () => {
      showError("Could not read that image",
        "The file may be corrupt or use an unsupported encoding.");
    };
    preview.src = e.target.result;
  };
  reader.onerror = () => {
    showError("Could not read that file",
      "Your browser denied access to the file. Try choosing it again.");
  };
  reader.readAsDataURL(file);
}

// Programmatically open the file picker when the drop zone is clicked or
// activated via keyboard. Using <button> + fileInput.click() avoids the
// <label>-opens-picker quirk that was causing double-opens.
function openPicker() {
  fileInput.click();
}

dropZone.addEventListener("click", openPicker);
dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    openPicker();
  }
});

fileInput.addEventListener("change", () => {
  const f = fileInput.files && fileInput.files[0];
  if (f) pickFile(f);
});

// Drag & drop — prevent browser default (navigate to file) everywhere on the page
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());

dropZone.addEventListener("dragenter", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  e.dataTransfer.dropEffect = "copy";
  dropZone.classList.add("dragover");
});
dropZone.addEventListener("dragleave", (e) => {
  if (e.target === dropZone) dropZone.classList.remove("dragover");
});
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  const f = e.dataTransfer.files && e.dataTransfer.files[0];
  if (f) pickFile(f);
});

newBtn.addEventListener("click", reset);
errorRetry.addEventListener("click", reset);

// ---------- Detection flow ----------
async function analyze() {
  if (!currentFile) return;
  detectBtn.disabled = true;
  detectBtn.innerHTML = '<span class="spinner"></span>Requesting upload URL…';

  const t0 = performance.now();
  const timings = {};
  try {
    const tUpStart = performance.now();
    const uploadRes = await fetch(`${API_BASE}/api/upload-url`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Tenant-ID": TENANT_ID },
      body: JSON.stringify({
        filename: currentFile.name,
        content_type: currentFile.type,
      }),
    });
    if (!uploadRes.ok) throw await toError(uploadRes, "Could not request upload URL");
    const { upload_url, s3_bucket, s3_key, image_id } = await uploadRes.json();
    timings.presign_ms = Math.round(performance.now() - tUpStart);

    detectBtn.innerHTML = '<span class="spinner"></span>Uploading to S3…';
    const tPutStart = performance.now();
    const putRes = await fetch(upload_url, {
      method: "PUT",
      headers: { "Content-Type": currentFile.type },
      body: currentFile,
    });
    if (!putRes.ok) throw new Error(`S3 upload failed: HTTP ${putRes.status}`);
    timings.s3_upload_ms = Math.round(performance.now() - tPutStart);

    // Deep analysis is now mandatory on every request (Req 21). The
    // UI toggle was removed — users no longer have to opt in to the
    // full forensic cascade. Trade-off: every upload pays the 15-25 s
    // Nova + Claude latency cost, but no fast-path verdict ever
    // bypasses the vision cross-check.
    detectBtn.innerHTML =
      '<span class="spinner"></span>Analyzing, this could take some time…';
    const tDetStart = performance.now();
    const detectRes = await fetch(`${API_BASE}/api/detect`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Tenant-ID": TENANT_ID },
      // ``force_fresh: true`` bypasses the 24-hour content-hash
      // idempotency cache so every analyze click produces a real
      // pipeline run — no ambiguity between a cache hit from an
      // earlier (possibly broken) run and a live verdict. The
      // combiner still persists the fresh row so repeat uploads
      // without the flag continue to benefit from the cache.
      //
      // ``deep_analysis: true`` is now hard-coded (Req 21). Every
      // image goes through the full Nova + Claude forensic cascade —
      // no UI toggle, no per-request choice. This is a deliberate
      // UX trade: slower but uniformly thorough.
      //
      // ``fast_mode: true`` keeps Phase A (Nova + Claude) running but
      // skips the Opus tiebreaker and Phase B/C composite cascade.
      // The full cascade can take ~30s+ end-to-end, which exceeds API
      // Gateway's 29s integration timeout ceiling on this account.
      // Async S3-event detections leave fast_mode off so the full
      // cascade still runs without a client deadline.
      body: JSON.stringify({
        s3_bucket,
        s3_key,
        image_id,
        force_fresh: true,
        deep_analysis: true,
        fast_mode: true,
      }),
    });
    if (!detectRes.ok) throw await toError(detectRes, "Detection failed");
    const result = await detectRes.json();
    timings.detect_ms = Math.round(performance.now() - tDetStart);
    timings.total_ms = Math.round(performance.now() - t0);
    renderResult(result, timings);
  } catch (err) {
    showError("Couldn't analyze this image", err.message);
    detectBtn.disabled = false;
    detectBtn.innerHTML = `
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor"
           stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <path d="M12 2l2.2 5.6L20 10l-5.8 2.4L12 18l-2.2-5.6L4 10l5.8-2.4z"/>
      </svg>Analyze image`;
  }
}
detectBtn.addEventListener("click", analyze);

async function toError(res, fallback) {
  try {
    const body = await res.json();
    return new Error(body.error_message || body.message || fallback);
  } catch {
    return new Error(`${fallback} (HTTP ${res.status})`);
  }
}

// ---------- Evidence + signals rendering (agent path) ----------

// Format a duration in ms. Returns "—" when the value is not a number so the
// UI renders cleanly even if a signal is missing its duration.
function formatDuration(ms) {
  if (typeof ms !== "number") return "—";
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)}s`;
  return `${ms}ms`;
}

// Map a raw tool name to its human-readable label. Unknown names fall through
// verbatim so a future tool doesn't render as blank.
//
// "Claude" alone is what the combiner emits for the Sonnet bullet (the Haiku
// bullet keeps its raw ``claude_haiku_vision`` prefix because that's what
// ``@timed`` stamps onto the result). Mapping it to "Claude Sonnet vision"
// here keeps the evidence-card row in sync with the signals timeline below.
const SIGNAL_FRIENDLY_NAME = {
  exif_check: "EXIF metadata",
  sagemaker_pixel_check: "Pixel detector",
  face_forensics_check: "Face forensics",
  nova_pro_vision: "Nova Pro vision",
  claude_haiku_vision: "Claude Haiku vision",
  claude_vision: "Claude Sonnet vision",
  Claude: "Claude Sonnet vision",
  "Claude Haiku": "Claude Haiku vision",
  Nova: "Nova Pro vision",
  "Nova Pro": "Nova Pro vision",
  // Combiner shouldn't normally appear in signals_consulted (the combiner
  // omits itself per design), but we map it for safety in case a past
  // response includes it.
  combine_evidence: "Combined verdict",
};

// Inline SVG icons for each signal outcome. All are 14px, currentColor so
// the CSS outcome-color hints come through. Rendered via innerHTML so keep
// the strings tidy.
const SIGNAL_ICONS = {
  success:
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<polyline points="20 6 9 17 4 12"/></svg>',
  error:
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>',
  timeout:
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15 14"/></svg>',
  skipped:
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<line x1="5" y1="12" x2="19" y2="12"/></svg>',
};

function iconFor(outcome) {
  return SIGNAL_ICONS[outcome] || SIGNAL_ICONS.skipped;
}

// ---------- Evidence row parsing (Option 1 redesign, May 2026) ----------
//
// The combiner emits each piece of evidence as a single string in one of a
// handful of formats (see ``src/agent/tools/combine_evidence.py``):
//
//   "EXIF: Apple/iPhone 12, GPS present, age 12d (recent, within 730 days)"
//   "C2PA: not checked (library unavailable)"
//   "Pixel detector: 0.27 AI (rationale...)"
//   "claude_haiku_vision: 0.08 AI (rationale...)"
//   "Claude: 0.08 AI (rationale...)"
//   "Face forensics: 2 face(s) detected, AIGC probability 0.99"
//   "Final: AI_GENERATED via face-forensics specialist (0.99 on the most...)"
//
// This parser walks each string and pulls out:
//   * ``kind`` — drives the icon and color band (exif, vision, pixel,
//                face, c2pa, final, error, unknown)
//   * ``label`` — short heading for the row (e.g. "Claude Haiku vision")
//   * ``score`` — probability in [0, 1] when the bullet carries one,
//                 ``null`` otherwise (EXIF, "Final" line, etc.)
//   * ``detail`` — the rest of the bullet (rationale or context)
//   * ``isFinal`` — true for the "Final: ..." sentinel that the combiner
//                   appends after every other bullet; rendered as a hero
//                   card at the top of the list.
//
// Parsing is deliberately permissive — anything we don't recognise becomes
// a generic ``unknown`` row with the raw text in ``detail``, so a future
// tool format never disappears from the UI.

const EVIDENCE_ICONS = {
  exif:
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<rect x="3" y="6" width="18" height="14" rx="2"/>' +
    '<circle cx="12" cy="13" r="4"/>' +
    '<path d="M8 6l1.5-2h5L16 6"/></svg>',
  vision:
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/>' +
    '<circle cx="12" cy="12" r="3"/></svg>',
  pixel:
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<rect x="3" y="3" width="6" height="6" rx="1"/>' +
    '<rect x="15" y="3" width="6" height="6" rx="1"/>' +
    '<rect x="3" y="15" width="6" height="6" rx="1"/>' +
    '<rect x="15" y="15" width="6" height="6" rx="1"/></svg>',
  face:
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<circle cx="12" cy="12" r="9"/>' +
    '<circle cx="9" cy="10" r=".8" fill="currentColor"/>' +
    '<circle cx="15" cy="10" r=".8" fill="currentColor"/>' +
    '<path d="M9 15c1 1 2 1.5 3 1.5s2-.5 3-1.5"/></svg>',
  c2pa:
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<path d="M12 2l8 4v6c0 5-3.5 9-8 10-4.5-1-8-5-8-10V6l8-4z"/></svg>',
  final:
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<path d="M12 2l2.2 5.6L20 10l-5.8 2.4L12 18l-2.2-5.6L4 10l5.8-2.4z"/></svg>',
  error:
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<circle cx="12" cy="12" r="9"/>' +
    '<line x1="12" y1="8" x2="12" y2="13"/>' +
    '<circle cx="12" cy="16.5" r=".8" fill="currentColor"/></svg>',
  unknown:
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<circle cx="12" cy="12" r="9"/>' +
    '<path d="M9.5 9.5a2.5 2.5 0 0 1 5 0c0 1.5-2.5 2-2.5 3.5"/>' +
    '<circle cx="12" cy="16.5" r=".8" fill="currentColor"/></svg>',
};

function evidenceIconFor(kind) {
  return EVIDENCE_ICONS[kind] || EVIDENCE_ICONS.unknown;
}

// Humanise the raw EXIF detail string the combiner emits.
//
// The combiner produces a compact technical string for the bullet:
//   "Apple/iPhone 12, GPS present, age 12d (recent, within 730 days)"
//   "?/?, GPS absent, age unknown"
//   "Canon/EOS R5, GPS absent, age 5d"
//
// That format is fine for log scraping and idempotency hashing, but it
// reads as jargon in the UI ("?/?, GPS absent, age unknown" doesn't
// tell a user anything useful). We rewrite it client-side so the
// stored bullet stays stable (cache + tests still match) while the
// rendered detail is a clean sentence:
//   "Shot on Apple iPhone 12 · GPS recorded · 12 days old"
//   "No camera metadata in this image"
//   "Shot on Canon EOS R5 · No GPS · 5 days old"
//
// Anything that doesn't match the expected shape passes through
// verbatim so a future EXIF format never disappears from the UI.
function humanizeExifDetail(detail) {
  const text = String(detail || "").trim();
  if (!text) return text;

  // Tear off the optional "(recent, within 730 days)" trailer — we
  // don't show it explicitly; the age-in-days phrase already conveys
  // recency, and an EXIF row with the trailer never reads as
  // "ancient".
  const cleaned = text.replace(/\s*\(recent, within \d+ days\)\s*$/i, "").trim();

  // Match the canonical "<make>/<model>, GPS <present|absent>, age <Nd|unknown>"
  // shape. Built via ``new RegExp`` from a string source so the JS
  // linter doesn't trip on the inline word-paren patterns inside a
  // regex literal (same trick the vision/pixel parsers use).
  const EXIF_RE = new RegExp(
    "^(.+?)/(.+?), GPS (present|absent), age (\\d+d|unknown)$",
    "i"
  );
  const m = cleaned.match(EXIF_RE);
  if (!m) return text;  // unknown shape — leave it alone

  const make = m[1].trim();
  const model = m[2].trim();
  const gps = m[3].toLowerCase();
  const age = m[4].toLowerCase();

  const noMake = make === "?" || !make;
  const noModel = model === "?" || !model;
  const noAge = age === "unknown";

  // No camera, no model, no age → the image truly has no usable EXIF.
  // Most common case for screenshots, AI-generated images, downloads
  // through chat apps that strip metadata, etc. Say so plainly
  // instead of dumping the four-field absence.
  if (noMake && noModel && noAge) {
    return "No camera metadata in this image";
  }

  const parts = [];
  if (!noMake && !noModel) {
    parts.push(`Shot on ${make} ${model}`);
  } else if (!noModel) {
    parts.push(`Shot on ${model}`);
  } else if (!noMake) {
    parts.push(`Shot on ${make}`);
  } else {
    parts.push("Camera unknown");
  }
  parts.push(gps === "present" ? "GPS recorded" : "No GPS");
  if (!noAge) {
    const days = parseInt(age, 10);
    if (Number.isFinite(days)) {
      parts.push(days === 1 ? "1 day old" : `${days} days old`);
    } else {
      parts.push("Age unknown");
    }
  } else {
    parts.push("Age unknown");
  }
  return parts.join(" · ");
}

// Humanise the raw face-forensics detail string. Same intent as
// ``humanizeExifDetail`` — keep the backend bullet stable, polish the
// UI copy.
//
// Backend shapes:
//   "no faces detected (skipped)"
//   "2 face(s) detected, AIGC probability 0.99"
//   "2 face(s) detected, AIGC check failed (TIMEOUT)"
function humanizeFaceDetail(detail) {
  const text = String(detail || "").trim();
  if (!text) return text;
  if (/^no faces detected/i.test(text)) {
    return "No faces detected — face check skipped";
  }
  // Built via ``new RegExp`` so the linter doesn't read the inline
  // ``probability ([0-9.]+)`` group as a call site for the bare-word
  // identifier ``probability``.
  const FACE_OK_RE = new RegExp(
    "^(\\d+) face\\(s\\) detected, AIGC probability ([0-9.]+)$",
    "i"
  );
  const ok = text.match(FACE_OK_RE);
  if (ok) {
    const n = Number(ok[1]);
    const pct = Math.round(Number(ok[2]) * 100);
    const noun = n === 1 ? "face" : "faces";
    return `${n} ${noun} detected · AI-face likelihood ${pct}%`;
  }
  const FACE_FAIL_RE = new RegExp(
    "^(\\d+) face\\(s\\) detected, AIGC check failed \\(([^)]+)\\)$",
    "i"
  );
  const fail = text.match(FACE_FAIL_RE);
  if (fail) {
    const n = Number(fail[1]);
    const noun = n === 1 ? "face" : "faces";
    return `${n} ${noun} detected · AI-face check failed (${fail[2]})`;
  }
  return text;
}

// Convert a numeric score in [0,1] to the severity bucket that drives the
// score-badge colour. Tuned to match the verdict bands the combiner uses
// (NATURAL < 0.40, UNCERTAIN 0.40-0.65, AI ≥ 0.65). Identical thresholds
// here keep "this row says AI" visually consistent with the headline.
function severityForScore(score) {
  if (typeof score !== "number" || Number.isNaN(score)) return "neutral";
  if (score >= 0.65) return "high";
  if (score >= 0.40) return "medium";
  return "low";
}

// Parse one combiner-emitted bullet string into a structured row object.
// Returns ``{ kind, label, score, detail, isFinal, raw }``.
function parseEvidenceEntry(entry) {
  const text = String(entry || "").trim();
  if (!text) return null;

  // 1. "Final: ..." sentinel — special hero card.
  if (/^Final:/i.test(text)) {
    const detail = text.replace(/^Final:\s*/i, "");
    // Pull a probability out of the parenthesised score if present, e.g.
    // "Final: AI_GENERATED via ... (0.99 on the most-suspicious face)".
    const probMatch = detail.match(/\(([0-9]*\.?[0-9]+)\b/);
    const score = probMatch ? Number(probMatch[1]) : null;
    return {
      kind: "final",
      label: "Final verdict",
      score: Number.isFinite(score) && score >= 0 && score <= 1 ? score : null,
      detail,
      isFinal: true,
      raw: text,
    };
  }

  // 2. EXIF row.
  if (/^EXIF:/i.test(text)) {
    const detail = text.replace(/^EXIF:\s*/i, "");
    return {
      kind: "exif",
      label: "EXIF metadata",
      score: null,
      detail: humanizeExifDetail(detail),
      isFinal: false,
      raw: text,
    };
  }

  // 3. C2PA row (kept for any cached responses still on the wire).
  if (/^C2PA:/i.test(text)) {
    const detail = text.replace(/^C2PA:\s*/i, "");
    return { kind: "c2pa", label: "C2PA provenance", score: null, detail, isFinal: false, raw: text };
  }

  // 4. Face-forensics row. Carry the AIGC probability into the score
  //    field when present so the badge + bar still light up.
  if (/^Face forensics:/i.test(text)) {
    const detail = text.replace(/^Face forensics:\s*/i, "");
    const probMatch = detail.match(/AIGC probability\s+([0-9]*\.?[0-9]+)/i);
    const score = probMatch ? Number(probMatch[1]) : null;
    return {
      kind: "face",
      label: "Face forensics",
      score: Number.isFinite(score) && score >= 0 && score <= 1 ? score : null,
      detail: humanizeFaceDetail(detail),
      isFinal: false,
      raw: text,
    };
  }

  // 5. Pixel detector row.
  if (/^Pixel detector:/i.test(text)) {
    const rest = text.replace(/^Pixel detector:\s*/i, "");
    // Built via ``new RegExp`` so the linter doesn't read ``AI(?:`` as
    // a call to ``AI(`` — same reason as the vision regex below.
    const PIXEL_RE = new RegExp(
      "^([0-9]*\\.?[0-9]+)\\s+AI(?:\\s*\\((.*)\\))?\\s*$",
      "i"
    );
    const m = rest.match(PIXEL_RE);
    if (m) {
      return {
        kind: "pixel",
        label: "Pixel detector",
        score: Number(m[1]),
        detail: m[2] || "",
        isFinal: false,
        raw: text,
      };
    }
    return { kind: "pixel", label: "Pixel detector", score: null, detail: rest, isFinal: false, raw: text };
  }

  // 6. Vision LLM rows. The combiner emits these with the tool_name as
  //    the prefix on the haiku side ("claude_haiku_vision: 0.08 AI ...")
  //    and a friendly "Claude:" prefix on the sonnet side. Match both
  //    plus any future "Nova: ..." style.
  //
  //    Built via ``new RegExp`` from a plain-string source so the JS
  //    linter (scripts/lint_app_js.js) doesn't mistake the inline
  //    ``(?: Sonnet)?`` non-capturing group inside a regex literal for
  //    a call to ``Sonnet(`` — the linter strips strings but not regex
  //    literals.
  const VISION_RE = new RegExp(
    "^(claude_haiku_vision|claude_vision|nova_pro_vision|Claude(?: Sonnet)?|Claude Haiku|Nova(?: Pro)?):" +
      "\\s*([0-9]*\\.?[0-9]+)\\s+AI(?:\\s*\\((.*)\\))?\\s*$",
    "i"
  );
  const visionMatch = text.match(VISION_RE);
  if (visionMatch) {
    const rawLabel = visionMatch[1];
    return {
      kind: "vision",
      label: SIGNAL_FRIENDLY_NAME[rawLabel] || rawLabel,
      score: Number(visionMatch[2]),
      detail: visionMatch[3] || "",
      isFinal: false,
      raw: text,
    };
  }

  // 7. Tool-error rows: "<tool>: <ERROR_CODE> - <message>". Show with
  //    the error icon + amber tint so failures are visible, not hidden.
  const errMatch = text.match(/^([a-zA-Z_]+):\s*([A-Z_]+)\s*-\s*(.*)$/);
  if (errMatch) {
    const rawLabel = errMatch[1];
    return {
      kind: "error",
      label: SIGNAL_FRIENDLY_NAME[rawLabel] || rawLabel,
      score: null,
      detail: `${errMatch[2]}: ${errMatch[3]}`,
      isFinal: false,
      raw: text,
    };
  }

  // 8. Anything else falls through verbatim — never drop a bullet.
  return { kind: "unknown", label: "Signal", score: null, detail: text, isFinal: false, raw: text };
}

// Build a single evidence row DOM node from a parsed entry. Layout:
//
//   [icon]  Label                                           [score badge]
//           Detail / rationale                              [▬▬▬▬▬▬▬▬▬▬]
//
// When ``score`` is null, the badge and bar simply don't render. When
// ``isFinal`` is true, the row renders with the ``.evidence-final``
// modifier so it reads as a hero card distinct from the supporting
// signals below it.
function renderEvidenceRow(parsed) {
  const row = document.createElement("li");
  row.className = `evidence-row evidence-${parsed.kind}`;
  if (parsed.isFinal) row.classList.add("evidence-final");

  // Icon column.
  const iconWrap = document.createElement("span");
  iconWrap.className = "evidence-icon";
  iconWrap.innerHTML = evidenceIconFor(parsed.kind);
  row.appendChild(iconWrap);

  // Body column (label + detail).
  const body = document.createElement("div");
  body.className = "evidence-body";
  const labelEl = document.createElement("div");
  labelEl.className = "evidence-label";
  labelEl.textContent = parsed.label;
  body.appendChild(labelEl);
  if (parsed.detail) {
    const detailEl = document.createElement("div");
    detailEl.className = "evidence-detail";
    detailEl.textContent = parsed.detail;
    body.appendChild(detailEl);
  }
  row.appendChild(body);

  // Score column — badge + bar — only when the parsed entry carries a
  // numeric probability. Otherwise the score column is empty so the
  // grid still aligns the row.
  const scoreWrap = document.createElement("div");
  scoreWrap.className = "evidence-score-wrap";
  if (typeof parsed.score === "number" && !Number.isNaN(parsed.score)) {
    const severity = severityForScore(parsed.score);
    const badge = document.createElement("span");
    badge.className = `evidence-score severity-${severity}`;
    badge.textContent = `${(parsed.score * 100).toFixed(0)}%`;
    scoreWrap.appendChild(badge);

    const bar = document.createElement("span");
    bar.className = `evidence-bar severity-${severity}`;
    const fill = document.createElement("span");
    fill.className = "evidence-bar-fill";
    // Animate from 0 -> score on insert. Use the next frame so the
    // CSS transition catches.
    fill.style.width = "0%";
    bar.appendChild(fill);
    scoreWrap.appendChild(bar);
    requestAnimationFrame(() => {
      fill.style.width = `${Math.max(0, Math.min(100, parsed.score * 100)).toFixed(1)}%`;
    });
  }
  row.appendChild(scoreWrap);

  return row;
}

// Build (or replace) the evidence card and insert it right after the
// timing badge. Falls back to inserting after the probability bar if the
// timing badge isn't present on the card yet.
//
// May 2026 redesign (Option 1): rows replace flat-text bullets. Each row
// is an icon + label + detail + score badge + thin probability bar. The
// "Final" sentinel renders as a hero card at the top, supporting signals
// follow below.
function renderEvidenceList(resultCard, evidence) {
  const prev = resultCard.querySelector(".evidence-card");
  if (prev) prev.remove();

  const section = document.createElement("section");
  section.className = "evidence-card";
  const heading = document.createElement("h3");
  heading.textContent = "Evidence";
  section.appendChild(heading);

  // Parse every bullet, then sort: Final first, then everything else in
  // the order the combiner emitted it. The combiner's order already
  // reflects the cascade flow (EXIF → vision → pixel → face → final),
  // which matches the chronological signals timeline below — so the
  // user reads two views of the same story without contradiction.
  const parsed = [];
  for (const entry of evidence) {
    const p = parseEvidenceEntry(entry);
    if (p) parsed.push(p);
  }
  parsed.sort((a, b) => {
    if (a.isFinal && !b.isFinal) return -1;
    if (!a.isFinal && b.isFinal) return 1;
    return 0;
  });

  const list = document.createElement("ul");
  list.className = "evidence-list";
  for (const p of parsed) {
    list.appendChild(renderEvidenceRow(p));
  }
  section.appendChild(list);

  // Anchor: timing badge if present, otherwise the prob bar.
  const anchor =
    resultCard.querySelector(".timing-badge") ||
    resultCard.querySelector(".prob-bar");
  if (anchor) anchor.after(section);
  else resultCard.appendChild(section);
}

// Build the chronological signals-consulted timeline. Insert right after
// the evidence card.
function renderSignalsTimeline(resultCard, signals) {
  const prev = resultCard.querySelector(".signals-timeline");
  if (prev) prev.remove();

  const section = document.createElement("section");
  section.className = "signals-timeline";
  const heading = document.createElement("h3");
  heading.textContent = "Signals consulted";
  section.appendChild(heading);

  const list = document.createElement("ol");
  list.className = "signals-list";
  for (const sig of signals) {
    const outcome = sig && typeof sig.outcome === "string" ? sig.outcome : "unknown";
    const toolKey = sig && typeof sig.tool === "string" ? sig.tool : "";
    const friendly = SIGNAL_FRIENDLY_NAME[toolKey] || toolKey || "Unknown signal";
    const duration = sig ? sig.duration_ms : undefined;

    const li = document.createElement("li");
    li.className = `signal signal-${outcome}`;

    const iconSpan = document.createElement("span");
    iconSpan.className = "signal-icon";
    iconSpan.innerHTML = iconFor(outcome);
    li.appendChild(iconSpan);

    const nameSpan = document.createElement("span");
    nameSpan.className = "signal-name";
    nameSpan.textContent = friendly;
    li.appendChild(nameSpan);

    const durationSpan = document.createElement("span");
    durationSpan.className = "signal-duration";
    durationSpan.textContent = formatDuration(duration);
    li.appendChild(durationSpan);

    list.appendChild(li);
  }
  section.appendChild(list);

  const anchor =
    resultCard.querySelector(".evidence-card") ||
    resultCard.querySelector(".timing-badge") ||
    resultCard.querySelector(".prob-bar");
  if (anchor) anchor.after(section);
  else resultCard.appendChild(section);
}

// Render a "Celebrities detected" card (Req 20) when Rekognition
// matched one or more public figures in the image. Placed between
// the evidence list and the signals timeline so it reads as a
// first-class finding rather than buried metadata.
//
// When the verdict is AI_GENERATED (or composite_analysis flagged
// a region), the card lead-in hints that this may be a deepfake —
// that's the high-value forensic angle for celebrity recognition.
function renderCelebrities(resultCard, celebrities, classification, composite) {
  // Always replace — this function is called on every renderResult
  // so a re-analyze click clears a prior render cleanly.
  const prev = resultCard.querySelector(".celebrities-card");
  if (prev) prev.remove();

  if (!Array.isArray(celebrities) || celebrities.length === 0) return;

  const section = document.createElement("section");
  section.className = "celebrities-card";
  const heading = document.createElement("h3");
  heading.textContent = "Celebrities detected";
  section.appendChild(heading);

  // Context note: if the cascade flagged this as AI or as a
  // composite, say so. Raises the signal-to-noise on deepfake
  // cases without being alarmist on a genuine celeb photo.
  const isAi = classification === "AI_GENERATED";
  const isComposite =
    composite && composite.has_composite_elements === true;
  const note = document.createElement("p");
  note.className = "celebrities-note";
  if (isAi || isComposite) {
    note.textContent =
      "The cascade flagged AI content in this image. " +
      "This may be a deepfake or composite of the person below.";
    note.classList.add("warn");
  } else {
    note.textContent =
      "Amazon Rekognition identified the following public " +
      "figure(s). Celebrity matches are informational — they " +
      "don't change the AI-vs-real verdict above.";
  }
  section.appendChild(note);

  const list = document.createElement("ul");
  list.className = "celebrities-list";
  for (const celeb of celebrities) {
    const li = document.createElement("li");
    li.className = "celebrity";

    const nameSpan = document.createElement("span");
    nameSpan.className = "celebrity-name";
    nameSpan.textContent = celeb.name || "Unknown";
    li.appendChild(nameSpan);

    const conf = typeof celeb.confidence === "number" ? celeb.confidence : 0;
    const confSpan = document.createElement("span");
    confSpan.className = "celebrity-confidence";
    confSpan.textContent = `${Math.round(conf * 100)}% match`;
    li.appendChild(confSpan);

    list.appendChild(li);
  }
  section.appendChild(list);

  const anchor =
    resultCard.querySelector(".signals-timeline") ||
    resultCard.querySelector(".evidence-card") ||
    resultCard.querySelector(".timing-badge") ||
    resultCard.querySelector(".prob-bar");
  if (anchor) anchor.after(section);
  else resultCard.appendChild(section);
}

function renderResult(r, timings) {
  const classification = r?.layer2_result?.classification || "UNCERTAIN";
  const prob = r?.layer2_result?.probability_score ?? 0;
  const l1 = r?.layer1_result || {};
  const l2 = r?.layer2_result || {};
  const rec = r?.recommendation || "REVIEW";

  // Presence of an evidence array means the agent owns this verdict. Use
  // that flag to pick between the agent UI (evidence + signals) and the
  // legacy SageMaker UI (per-model breakdown).
  const hasAgentEvidence = Array.isArray(l2.evidence) && l2.evidence.length > 0;

  const cls = {
    AI_GENERATED: { text: "This looks AI-generated", key: "ai" },
    NATURAL: { text: "This looks like a real photo", key: "natural" },
    UNCERTAIN: { text: "Unclear — human review suggested", key: "uncertain" },
  }[classification] || { text: "Unclear", key: "uncertain" };

  // UNCERTAIN copy refined (May 2026): reviewer-facing demos prefer
  // a directional verdict with an honest confidence number to a
  // hard "Unclear" that reads like the system gave up. We still
  // keep the amber styling so the user sees this is the low-
  // confidence band — just stop hiding which way the probability
  // pointed. The confidence number is the distance from 50%
  // (chance) rescaled to 0-100% so a probability of 0.50 reads
  // "0% confident" and a probability of 0.40 or 0.60 reads
  // "20% confident". It's a UI signal, not a calibrated
  // statistical confidence — labelled as such in the helper
  // tooltip on the prob bar.
  if (classification === "UNCERTAIN" && typeof prob === "number") {
    const direction = prob >= 0.5 ? "AI-generated" : "real";
    const confidencePct = Math.abs(prob - 0.5) * 200;
    cls.text = `Likely ${direction} (${confidencePct.toFixed(0)}% confident)`;
  }

  // Req 19 (refined again): nuanced NATURAL copy, gated on the
  // whole-image probability score.
  //
  // History of earlier variants:
  //   1. "any region flagged" (has_composite_elements=true) — fired on
  //      a single retouched logo or one stylised background patch.
  //      Signal-to-noise too low.
  //   2. "more than 5 regions with ai_likelihood > 0.60" — structurally
  //      correct but users don't have an intuition for "regions count".
  //      And the whole-image probability the UI *already* shows right
  //      underneath the verdict is the number they'd use to judge it
  //      themselves anyway.
  //
  // Current rule: escalate the headline when the classification is
  // NATURAL but the probability that was bubbled up is strictly greater
  // than ``_AI_PROBABILITY_HEADLINE_THRESHOLD`` (raised from 0.05 to
  // 0.15 in May 2026 — the 5% gate fired too readily on real photos
  // and made the demo read as if every image had some AI in it). The
  // threshold lines up with the probability percentage rendered
  // immediately below the verdict — so a user reading "This looks like
  // a real photo with some AI generated elements in it" followed by
  // "AI-generated probability: 17.3%" gets a coherent narrative, not a
  // hidden counter to reason about.
  const escalateOnProbability =
    classification === "NATURAL" &&
    typeof prob === "number" &&
    prob > _AI_PROBABILITY_HEADLINE_THRESHOLD;
  if (escalateOnProbability) {
    cls.text = "This looks like a real photo with some AI generated elements in it";
  }

  // Face-swap composite variant (May 2026): when face_forensics
  // flagged an AI-generated face but the whole-image cascade said
  // real, the honest verdict is "real photo with an AI-generated
  // face" rather than "AI-generated". This conjunction only happens
  // for face-swap composites — synthetic face dropped into an
  // otherwise-real photo. The combiner pre-computes the flag in
  // ``composite_signal.has_ai_face_with_real_context`` so the UI
  // doesn't need to know the cascade's internal thresholds.
  //
  // Renders with the dedicated ``.verdict.composite`` (amber/orange)
  // styling so it's visually distinct from the green NATURAL band
  // and the red AI_GENERATED band — communicates "mixed: partly
  // real, partly fake."
  const compositeSignal = l2.composite_signal || {};
  if (compositeSignal.has_ai_face_with_real_context) {
    const faceCount = Number(compositeSignal.face_count) || 1;
    cls.text =
      faceCount > 1
        ? "Real photo with AI-generated faces"
        : "Real photo with an AI-generated face";
    cls.key = "composite";
  }

  verdictEl.textContent = cls.text;
  verdictEl.className = `verdict ${cls.key}`;
  probabilityEl.textContent = `AI-generated probability: ${(prob * 100).toFixed(1)}%`;

  // Animate the probability bar from 0 -> prob%.
  if (probFill) {
    probFill.style.width = "0%";
    requestAnimationFrame(() => {
      probFill.style.width = `${Math.max(0, Math.min(100, prob * 100)).toFixed(1)}%`;
    });
  }

  // Remove any timing badge from a prior analysis, then add the new one.
  const prevTiming = resultCard.querySelector(".timing-badge");
  if (prevTiming) prevTiming.remove();
  if (timings && typeof timings.total_ms === "number") {
    const fmt = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${ms}ms`);
    const badge = document.createElement("p");
    badge.className = "timing-badge";
    badge.innerHTML =
      `<span class="timing-total">Analyzed in ${fmt(timings.total_ms)}</span>` +
      `<span class="timing-breakdown">` +
      `presign ${fmt(timings.presign_ms)} · upload ${fmt(timings.s3_upload_ms)} · detect ${fmt(timings.detect_ms)}` +
      `</span>`;
    probabilityEl.after(badge);
  }

  // Agent-owned verdicts get the evidence + signals sections. Legacy paths
  // fall through to the classic per-model breakdown below. When we switch
  // modes between successive analyses on the same card, tear down the
  // other mode's DOM so it doesn't leak into the new render.
  if (hasAgentEvidence) {
    renderEvidenceList(resultCard, l2.evidence);
    renderSignalsTimeline(
      resultCard,
      Array.isArray(l2.signals_consulted) ? l2.signals_consulted : []
    );
    // Req 20 — celebrities card. Always renders when matches were
    // returned; the function itself decides whether to show it by
    // inspecting the list length and quietly does nothing on empty.
    renderCelebrities(
      resultCard,
      Array.isArray(l2.celebrities) ? l2.celebrities : [],
      classification,
      l2.composite_analysis
    );
  } else {
    resultCard.querySelector(".evidence-card")?.remove();
    resultCard.querySelector(".signals-timeline")?.remove();
    resultCard.querySelector(".celebrities-card")?.remove();
  }

  detailsEl.innerHTML = "";
  addDetail("Classification", classification);
  addDetail("Recommendation", rec);
  if (typeof r.overall_confidence === "number") {
    addDetail("Overall confidence", `${(r.overall_confidence * 100).toFixed(1)}%`);
  }

  // Per-model breakdown is SageMaker-ensemble-only — keep it out of the
  // agent view to avoid competing narratives.
  if (!hasAgentEvidence) {
    const modelScores = r?.layer2_result?.model_scores;
    if (modelScores && typeof modelScores === "object") {
      const entries = Object.entries(modelScores);
      if (entries.length) {
        const friendlyName = (ep) => ({
          "ai-image-detector":    "Organika SDXL detector",
          "ai-image-detector-v2": "umm-maybe AI detector",
        }[ep] || ep);
        for (const [ep, score] of entries) {
          addDetail(friendlyName(ep), `${(score * 100).toFixed(1)}% AI`);
        }
        const strategy = r?.layer2_result?.combine_strategy;
        if (strategy && strategy !== "primary_only") {
          const label = {
            agree: "both detectors agreed",
            disagree: "detectors disagreed — averaged",
            strong_natural: "one detector was confident it's natural",
            all_failed: "all detectors failed",
          }[strategy] || strategy;
          addDetail("Combined", label);
        }
      }
    }
  }

  if (r.image_id) addDetail("Image ID", r.image_id);

  // Honesty note about model scope so users understand negatives.
  // Remove any previous note from a prior analysis first.
  const prevNote = resultCard.querySelector(".detector-note");
  if (prevNote) prevNote.remove();
  const note = document.createElement("p");
  note.className = "detector-note";
  if (hasAgentEvidence) {
    const modelsUsed = Array.isArray(l2.model_ids_used) && l2.model_ids_used.length
      ? l2.model_ids_used.join(", ")
      : "no vision models were called";
    note.textContent =
      `Verdict produced by a Bedrock agent. EXIF, pixel detector, and face ` +
      `forensics ran first; vision models (${modelsUsed}) were consulted as ` +
      `needed.`;
  } else {
    note.textContent =
      "Note: detection uses two public models (Organika/sdxl-detector + " +
      "umm-maybe/AI-image-detector). They're trained primarily on SDXL, " +
      "Midjourney, and DALL·E outputs. Newer models like Amazon Nova Canvas, " +
      "or heavily post-processed images (JPEG, screenshots, filters), may " +
      "not be reliably flagged.";
  }
  detailsEl.after(note);

  showResult();
}

function addDetail(label, value) {
  const dt = document.createElement("dt");
  dt.textContent = label;
  const dd = document.createElement("dd");
  dd.textContent = value;
  detailsEl.append(dt, dd);
}
