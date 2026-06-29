#!/usr/bin/env bash
# Deploy the web UI bundle with cache-busted asset URLs.
#
# Problem this fixes: browsers (especially mobile) aggressively cache
# ``app.js`` and ``styles.css`` at the exact URLs they first loaded.
# A fresh deploy can land in S3 and CloudFront can be invalidated,
# but the browser still serves its stale copy from its own disk
# cache for hours. That's why users keep seeing the old UI after
# we deploy.
#
# Fix: version-stamp the asset filenames with a timestamp so each
# deploy produces new URLs the browser has never seen before. The
# browser has no choice but to fetch the new bytes.
#
# We upload both the stamped versions (e.g. ``app.20260504T134500.js``)
# AND a rewritten ``index.html`` that references those stamped names.
# The plain ``app.js`` / ``styles.css`` also get uploaded, unmodified,
# so anything hard-coded to those URLs keeps working.
#
# Usage: bash scripts/deploy_web_bundle.sh
# Required env:
#   AWS_ACCOUNT_ID      12-digit account ID (used to construct the web-UI bucket name).
#   CLOUDFRONT_DIST_ID  the CloudFront distribution ID to invalidate.
# Optional env:
#   WEB_UI_BUCKET       override the constructed bucket name directly.
# AWS credentials come from the default chain.

set -euo pipefail

: "${AWS_ACCOUNT_ID:?AWS_ACCOUNT_ID env var is required (12-digit account ID, or set WEB_UI_BUCKET to bypass)}"
: "${CLOUDFRONT_DIST_ID:?CLOUDFRONT_DIST_ID env var is required (your CloudFront distribution ID)}"
BUCKET="${WEB_UI_BUCKET:-ai-image-webui-${AWS_ACCOUNT_ID}-us-east-1}"
REGION="us-east-1"
DISTRIBUTION_ID="${CLOUDFRONT_DIST_ID}"
STAMP="$(date -u +%Y%m%dT%H%M%S)"

# Pre-flight lint. Refuse to deploy a bundle whose JS calls a
# function that doesn't exist in the file. This is the guard for
# the "toError is not defined" class of bug — previously, a silent
# function deletion shipped to prod and hit users on every non-2xx
# response from the API. The linter has its own self-test
# (scripts/test_lint_regression.sh) to verify it actually catches
# the bug class it claims to.
echo "Lint-checking web/app.js..."
node scripts/lint_app_js.js web/app.js
echo "Lint OK."

# Pre-flight: config.js must have a non-empty ``apiBase`` pointing at
# the API Gateway. The browser cannot reach /api/* through CloudFront
# (the distribution is static-asset only and rejects POST with 403),
# so an empty apiBase breaks every upload. Previously we shipped an
# empty config.js and hit exactly that 403 in the user's face.
if ! grep -qE 'apiBase:\s*"https://.*(execute-api|lambda-url)' web/config.js; then
    echo "FAIL: web/config.js has no valid apiBase URL" >&2
    echo "Expected: apiBase: \"https://<api-id>.execute-api.<region>.amazonaws.com/prod\" or lambda-url" >&2
    exit 1
fi
echo "Config OK."

# Work inside a scratch dir so we don't modify the repo's ``web/``
# files. Trap cleans up on any exit path, including Ctrl+C.
STAGE="$(mktemp -d)"
trap 'rm -rf "${STAGE}"' EXIT
cp web/index.html web/app.js web/styles.css web/config.js web/login.html web/login.js web/login.css "${STAGE}/" 2>/dev/null || true

# Rewrite index.html to reference the stamped filenames. Using sed
# rather than a templating engine because the substitution is
# mechanical and the file is small. Matches the self-closing
# ``<link ... href="styles.css" />`` and the final ``<script src="app.js"></script>``
# emitted by the current index.html.
sed -E -i.bak \
    -e "s|href=\"styles\.css\"|href=\"styles.${STAMP}.css\"|g" \
    -e "s|src=\"app\.js\"|src=\"app.${STAMP}.js\"|g" \
    "${STAGE}/index.html"
rm -f "${STAGE}/index.html.bak"

cp "${STAGE}/app.js" "${STAGE}/app.${STAMP}.js"
cp "${STAGE}/styles.css" "${STAGE}/styles.${STAMP}.css"

echo "Uploading to s3://${BUCKET} with stamp ${STAMP}..."

# Stamped assets get a one-year immutable cache header — they're
# content-addressed via the stamp, so the browser can cache them
# aggressively with zero risk of staleness.
aws s3 cp "${STAGE}/app.${STAMP}.js" "s3://${BUCKET}/app.${STAMP}.js" \
    --content-type "application/javascript" \
    --cache-control "public, max-age=31536000, immutable" \
    --region "${REGION}" --only-show-errors
aws s3 cp "${STAGE}/styles.${STAMP}.css" "s3://${BUCKET}/styles.${STAMP}.css" \
    --content-type "text/css" \
    --cache-control "public, max-age=31536000, immutable" \
    --region "${REGION}" --only-show-errors

# index.html gets ``no-cache`` so the HTML (which references the
# stamped names) is always fresh on each navigation. This is the
# standard hash-in-filename pattern used by every webpack/vite app.
aws s3 cp "${STAGE}/index.html" "s3://${BUCKET}/index.html" \
    --content-type "text/html" \
    --cache-control "no-cache, no-store, must-revalidate" \
    --region "${REGION}" --only-show-errors

# Legacy filenames ``app.js`` / ``styles.css`` — keep them in sync as
# a safety net. Anyone linking or deep-linking to these gets the
# same content; ``no-cache`` prevents stale-browser issues if a new
# deploy changes them but the timestamped URLs are what index.html
# actually loads.
aws s3 cp "${STAGE}/app.js" "s3://${BUCKET}/app.js" \
    --content-type "application/javascript" \
    --cache-control "no-cache, no-store, must-revalidate" \
    --region "${REGION}" --only-show-errors
aws s3 cp "${STAGE}/styles.css" "s3://${BUCKET}/styles.css" \
    --content-type "text/css" \
    --cache-control "no-cache, no-store, must-revalidate" \
    --region "${REGION}" --only-show-errors

# Login assets are unchanged; upload defensively in case they drift.
for f in login.html login.js login.css config.js; do
    if [ -f "${STAGE}/${f}" ]; then
        case "${f}" in
            *.html) CT="text/html" ;;
            *.js)   CT="application/javascript" ;;
            *.css)  CT="text/css" ;;
        esac
        aws s3 cp "${STAGE}/${f}" "s3://${BUCKET}/${f}" \
            --content-type "${CT}" \
            --cache-control "no-cache, no-store, must-revalidate" \
            --region "${REGION}" --only-show-errors
    fi
done

# Invalidate HTML + legacy asset URLs only. The stamped URLs are new
# — they've never been cached, so invalidation would be a no-op and
# just waste the monthly invalidation budget.
INV_ID="$(aws cloudfront create-invalidation \
    --distribution-id "${DISTRIBUTION_ID}" \
    --paths "/index.html" "/app.js" "/styles.css" "/login.html" "/login.js" "/login.css" "/config.js" \
    --query "Invalidation.Id" --output text)"

echo "Deploy complete."
echo "  Stamp:           ${STAMP}"
echo "  Index references: app.${STAMP}.js, styles.${STAMP}.css"
echo "  CloudFront inv:  ${INV_ID}"
