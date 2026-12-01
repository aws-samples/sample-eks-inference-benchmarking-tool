#!/usr/bin/env bash
set -euo pipefail
: "${EKS_CLUSTER_NAME:?Set EKS_CLUSTER_NAME before running this script}"
: "${NAMESPACE:?Set NAMESPACE before running this script}"
PROFILE=${1:?Pass the prompt profile}
POD=${2:?Pass one Qwen3.6 MTP4 pod name for provenance}
shift 2
echo "==> Running the Qwen3.6 MTP4 open-loop test for $PROFILE"
eks-bench measure \
  --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
  --service qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer-mtp4 \
  --protocol server_qps --profile "$PROFILE" \
  --instance g7.48xlarge --model-tag qwen3.6-35b-a3b \
  --config nvfp4-fp8kv-8k-dp8-textonly-flashinfer-mtp4 --quant nvfp4 \
  --model-id qwen3.6-35b-a3b \
  --tokenizer nvidia/Qwen3.6-35B-A3B-NVFP4 \
  --ttft-target 500 --tpot-target 50 \
  --qps-levels 1,2,3,4,5,6,8,16 \
  --pod "$POD" \
  --out-dir docs/results \
  --reps 1 \
  "$@"
