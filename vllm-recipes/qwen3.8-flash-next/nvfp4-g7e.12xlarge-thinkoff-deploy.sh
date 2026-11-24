#!/usr/bin/env bash
set -euo pipefail
: "${EKS_CLUSTER_NAME:?Set EKS_CLUSTER_NAME before running this script}"
: "${NAMESPACE:?Set NAMESPACE before running this script}"
: "${AWS_REGION:?Set AWS_REGION before running this script}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
WEIGHTS_BUCKET="qwen3-8-flash-next-model-weights-$(aws sts get-caller-identity --query Account --output text)-${AWS_REGION}"
# Apply the qwen3-8-flash-next-bench ServiceAccount the server runs as.
echo "==> Applying ServiceAccount qwen3-8-flash-next-bench"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" create serviceaccount qwen3-8-flash-next-bench \
  --dry-run=client -o yaml \
  | kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" apply -f -
# Deploy the thinking-off Qwen3.8-Flash-Next server with the weights bucket and region filled in.
echo "==> Deploying Qwen3.8-Flash-Next NVFP4 with thinking off"
sed -e "s|value: qwen3-8-flash-next-model-weights-012345678901-us-east-1|value: ${WEIGHTS_BUCKET}|" \
  -e "/name: AWS_REGION/{n;s|value: .*|value: \"${AWS_REGION}\"|;}" \
  "$SCRIPT_DIR/nvfp4-g7e.12xlarge-thinkoff.yaml" \
  | kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" apply -f -
# Wait for the weights to stage and the server to start.
echo "==> Waiting for the thinking-off Qwen3.8-Flash-Next server"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" rollout status \
  deployment/qwen38-flash-next-vllm-g7e-12xl-nvfp4-thinkoff \
  --timeout=7200s
# Confirm the expected model is served.
echo "==> Checking the served model"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen38-flash-next-vllm-g7e-12xl-nvfp4-thinkoff \
  --container vllm \
  -- curl -s -w '\n' localhost:8000/v1/models
# Record the live KV-cache allocation.
echo "==> Reading the KV-cache configuration"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen38-flash-next-vllm-g7e-12xl-nvfp4-thinkoff \
  --container vllm \
  -- sh -c "curl -s localhost:8000/metrics | grep 'vllm:cache_config_info'"
# Validate the serving manifest.
echo "==> Validating the thinking-off Qwen3.8-Flash-Next serving manifest"
eks-bench validate-manifests \
  qwen3.8-flash-next/nvfp4-g7e.12xlarge-thinkoff.yaml
