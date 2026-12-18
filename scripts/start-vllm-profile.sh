#!/usr/bin/env bash
set -euo pipefail
: "${EKS_CLUSTER_NAME:?Set EKS_CLUSTER_NAME before running this script}"
: "${NAMESPACE:?Set NAMESPACE before running this script}"
DEPLOYMENT=${1:?Pass the vLLM deployment name, for example qwen36-vllm-g7-2xl-nvfp4-8k-batch-seq32-marlin}
PREFIX=$(date -u +%Y%m%dT%H%M%SZ)
# Arm the vLLM torch profiler, which starts at the first engine step, so only once requests arrive,
# and stops after the recipe's step cap or at stop_profile.
echo "==> Arming the vLLM profiler on $DEPLOYMENT"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/"$DEPLOYMENT" \
  --container vllm \
  -- curl -sS --fail -w '\n' -X POST localhost:8000/start_profile \
  -H 'Content-Type: application/json' -d "{\"profile_prefix\": \"$PREFIX\", \"delay_iterations\": 1}"
# Record this capture's prefix on the server, where stop-vllm-profile.sh reads it.
echo "==> Recording capture $PREFIX on $DEPLOYMENT"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/"$DEPLOYMENT" \
  --container vllm \
  -- sh -c "echo $PREFIX > /models/vllm-profile-prefix"
