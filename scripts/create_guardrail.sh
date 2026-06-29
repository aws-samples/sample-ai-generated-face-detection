#!/usr/bin/env bash
# One-time setup: create the Bedrock guardrail and print its ID.
# The CDK stack doesn't provision this because the content policy is a
# business decision, not infra.
set -euo pipefail

REGION="${AWS_REGION:-us-east-1}"

GUARDRAIL_ID=$(aws bedrock create-guardrail \
  --region "${REGION}" \
  --name "ai-image-gen-input-guardrail" \
  --description "Input content filter for the AI image generation pipeline" \
  --blocked-input-messaging "Your prompt violates our content policy." \
  --blocked-outputs-messaging "Generated output blocked by policy." \
  --content-policy-config '{
    "filtersConfig": [
      {"type": "SEXUAL",   "inputStrength": "HIGH", "outputStrength": "NONE"},
      {"type": "VIOLENCE", "inputStrength": "HIGH", "outputStrength": "NONE"},
      {"type": "HATE",     "inputStrength": "HIGH", "outputStrength": "NONE"},
      {"type": "INSULTS",  "inputStrength": "HIGH", "outputStrength": "NONE"}
    ]
  }' \
  --sensitive-information-policy-config '{
    "piiEntitiesConfig": [
      {"type": "EMAIL",                    "action": "BLOCK"},
      {"type": "PHONE",                    "action": "BLOCK"},
      {"type": "CREDIT_DEBIT_CARD_NUMBER", "action": "BLOCK"}
    ]
  }' \
  --query 'guardrailId' --output text)

echo "Guardrail created: ${GUARDRAIL_ID}"
echo
echo "Next step — set it on each Lambda:"
echo "  for fn in ai-image-generation ai-image-detection ai-image-s3-event ai-image-health; do"
echo "    aws lambda update-function-configuration --region ${REGION} \\"
echo "      --function-name \$fn \\"
echo "      --environment \"Variables={BEDROCK_GUARDRAIL_ID=${GUARDRAIL_ID}}\""
echo "  done"
