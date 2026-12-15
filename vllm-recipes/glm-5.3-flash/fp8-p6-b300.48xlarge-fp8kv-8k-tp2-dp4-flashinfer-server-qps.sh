#!/usr/bin/env bash
set -euo pipefail
: "${EKS_CLUSTER_NAME:?Set EKS_CLUSTER_NAME before running this script}"
: "${NAMESPACE:?Set NAMESPACE before running this script}"
: "${AWS_REGION:?Set AWS_REGION before running this script}"
POD=$(kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" get pods \
  -l app=glm53-vllm-b300-fp8kv-8k-tp2-dp4-flashinfer \
  -o jsonpath='{.items[0].metadata.name}')
test -n "$POD"
# Run the exploratory Service-routed open-loop curve against the four replicas.
echo "==> Running the GLM-5.3-Flash exploratory Service-routed QPS curve"
eks-bench measure \
  --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
  --service glm53-vllm-b300-fp8kv-8k-tp2-dp4-flashinfer \
  --protocol server_qps --profile medium_context_concise \
  --qps-levels 8.00,9.92,14.00,18.84,23.56,28.24,37.68 \
  --instance p6-b300.48xlarge --model-tag glm-5.3-flash \
  --config fp8kv-8k-tp2-dp4-flashinfer --quant fp8 \
  --model-id glm-5.3-flash \
  --pod "$POD" \
  --tokenizer zai-org/GLM-5.3-Flash \
  --out-dir docs/results \
  --reps 1 \
  "$@"
