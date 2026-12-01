#!/usr/bin/env bash
set -euo pipefail
: "${EKS_CLUSTER_NAME:?Set EKS_CLUSTER_NAME before running this script}"
: "${NAMESPACE:?Set NAMESPACE before running this script}"
: "${AWS_REGION:?Set AWS_REGION before running this script}"
POD=$(kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" get pods \
  -l app=qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer-mtp4 \
  -o jsonpath='{.items[0].metadata.name}')
test -n "$POD"
# Run the open-loop server_qps capacity test against the Qwen3.6 MTP4 server. Poisson arrivals sweep
# static request rates for Profile B; the harness reports TTFT, TPOT, and end-to-end latency. Pass
# --dry-run to render the Job without creating it. Any extra arguments are forwarded to eks-bench,
# so the dry-run step and the real run share this one script.
echo "==> Running the open-loop server_qps capacity test (TTFT p99 <= 500 ms, TPOT p99 <= 50 ms)"
eks-bench measure \
  --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
  --service qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer-mtp4 \
  --protocol server_qps --profile education_unit_deep_dive2500_2500 \
  --instance g7.48xlarge --model-tag qwen3.6-35b-a3b \
  --config nvfp4-fp8kv-8k-dp8-textonly-flashinfer-mtp4 --quant nvfp4 \
  --model-id qwen3.6-35b-a3b \
  --tokenizer nvidia/Qwen3.6-35B-A3B-NVFP4 \
  --pod "$POD" \
  --out-dir docs/results \
  --reps 1 \
  "$@"
