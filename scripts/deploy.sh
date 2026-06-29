#!/usr/bin/env bash
#
# End-to-end deployment script for the AI Image Generation and Detection Pipeline.
# Assumes AWS CLI and CDK CLI are installed and credentials are configured.
#
# Usage:
#   ./scripts/deploy.sh            # full deploy
#   ./scripts/deploy.sh bootstrap  # one-time CDK bootstrap
#   ./scripts/deploy.sh synth      # just synthesize (no deploy)
#   ./scripts/deploy.sh destroy    # tear down the stack
#
set -euo pipefail

REGION="${AWS_REGION:-us-east-1}"
STACK="AiImagePipelineStack"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
INFRA_DIR="${ROOT_DIR}/infrastructure"

VENV="${ROOT_DIR}/.venv"
if [ ! -d "${VENV}" ]; then
  echo ">> Creating venv"
  python3 -m venv "${VENV}"
fi

# shellcheck disable=SC1091
source "${VENV}/bin/activate"

echo ">> Installing CDK deps"
pip install --quiet -r "${INFRA_DIR}/requirements.txt"

cd "${INFRA_DIR}"

case "${1:-deploy}" in
  bootstrap)
    cdk bootstrap "aws://$(aws sts get-caller-identity --query Account --output text)/${REGION}"
    ;;
  synth)
    cdk synth
    ;;
  diff)
    cdk diff
    ;;
  destroy)
    cdk destroy "${STACK}" --force
    ;;
  deploy|*)
    cdk deploy "${STACK}" --require-approval never
    ;;
esac
