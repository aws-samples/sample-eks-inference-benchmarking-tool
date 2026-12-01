#!/usr/bin/env bash
set -euo pipefail
: "${EKS_CLUSTER_NAME:?Set EKS_CLUSTER_NAME before running this script}"
: "${NAMESPACE:?Set NAMESPACE before running this script}"
PROFILE=${1:?Pass the prompt profile as the first argument}
shift
POD=$(kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" get pods \
  -l app=qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer-mtp4 \
  --field-selector=status.phase=Running \
  -o jsonpath='{.items[0].metadata.name}')
test -n "$POD"
echo "==> Running the corpus benchmark with profile $PROFILE"
eks-bench measure \
  --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
  --service qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer-mtp4 \
  --protocol corpus --profile "$PROFILE" \
  --instance g7.48xlarge --model-tag qwen3.6-35b-a3b \
  --config nvfp4-fp8kv-8k-dp8-textonly-flashinfer-mtp4 --quant nvfp4 \
  --model-id qwen3.6-35b-a3b \
  --tokenizer nvidia/Qwen3.6-35B-A3B-NVFP4 \
  --pod "$POD" \
  --out-dir docs/results \
  --reps 1 \
  "$@"
