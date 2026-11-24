#!/usr/bin/env bash
set -euo pipefail
: "${EKS_CLUSTER_NAME:?Set EKS_CLUSTER_NAME before running this script}"
: "${NAMESPACE:?Set NAMESPACE before running this script}"
: "${AWS_REGION:?Set AWS_REGION before running this script}"
# Run the thinking-off open-loop capacity test with Poisson arrivals.
echo "==> Running thinking-off open-loop capacity (TTFT p99 <= 3000 ms, TPOT p99 <= 40 ms)"
eks-bench measure \
  --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
  --service qwen38-flash-next-vllm-g7e-12xl-nvfp4-thinkoff \
  --protocol server_qps --profile rag_document \
  --ttft-target 3000 --tpot-target 40 \
  --instance g7e.12xlarge --model-tag qwen3.8-flash-next \
  --config g7e-12xl-nvfp4-thinkoff --quant nvfp4 \
  --model-id qwen3.8-flash-next \
  --tokenizer Qwen/Qwen3.8-Flash-Next-FP8 \
  --out-dir docs/results \
  --reps 1 \
  "$@"
