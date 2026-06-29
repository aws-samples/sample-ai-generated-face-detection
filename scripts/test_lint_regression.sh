#!/usr/bin/env bash
# Self-test for scripts/lint_app_js.js.
#
# We briefly corrupt web/app.js by stripping the toError function
# definition, run the linter, and assert it fails. Then we restore
# the original file. If the linter does NOT fail on the corrupted
# file, the whole guard is worthless — fail the script loudly so
# CI / deploy can refuse to proceed.
#
# The corruption is done in a temp copy rather than the real file so
# a crash in this script cannot leave web/app.js in a broken state.

set -euo pipefail

APP_JS="web/app.js"
TMP_COPY="$(mktemp -t ai_face_detect_app_js_XXXXXX).js"
trap 'rm -f "${TMP_COPY}"' EXIT

cp "${APP_JS}" "${TMP_COPY}"

# Remove the entire ``async function toError(...) { ... }`` block.
# Uses a Python helper to do a robust brace-matched delete — sed
# would need a multi-line trick that's fragile against format
# changes.
python3 - <<'PY' "${TMP_COPY}"
import pathlib, re, sys
path = pathlib.Path(sys.argv[1])
src = path.read_text()
# Match "async function toError(" then consume balanced braces.
m = re.search(r"async function toError\s*\([^)]*\)\s*\{", src)
if m is None:
    raise SystemExit("could not locate toError declaration to remove")
start = m.start()
depth = 0
i = m.end() - 1  # index of the opening `{`
while i < len(src):
    ch = src[i]
    if ch == "{":
        depth += 1
    elif ch == "}":
        depth -= 1
        if depth == 0:
            end = i + 1
            break
    i += 1
else:
    raise SystemExit("unbalanced braces in toError block")
# Splice the declaration out.
path.write_text(src[:start] + "// (toError removed for lint self-test)\n" + src[end:])
PY

# Run the linter against the corrupted copy. It MUST fail.
if node scripts/lint_app_js.js "${TMP_COPY}"; then
    echo "FAIL: linter should have detected missing toError but did not." >&2
    exit 1
fi

echo "OK: linter correctly flagged the missing toError declaration."
