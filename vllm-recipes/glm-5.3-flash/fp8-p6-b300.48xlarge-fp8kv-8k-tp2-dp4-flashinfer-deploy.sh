#!/usr/bin/env bash
set -euo pipefail
: "${EKS_CLUSTER_NAME:?Set EKS_CLUSTER_NAME before running this script}"
: "${NAMESPACE:?Set NAMESPACE before running this script}"
: "${AWS_REGION:?Set AWS_REGION before running this script}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
WEIGHTS_BUCKET="glm-5-3-flash-model-weights-$(aws sts get-caller-identity --query Account --output text)-${AWS_REGION}"
# Apply the glm-5-3-flash-bench ServiceAccount the server runs as.
echo "==> Applying ServiceAccount glm-5-3-flash-bench"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" create serviceaccount glm-5-3-flash-bench \
  --dry-run=client -o yaml \
  | kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" apply -f -
# Deploy the GLM-5.3-Flash server with the weights bucket and its region filled in.
echo "==> Deploying GLM-5.3-Flash FP8 on p6-b300.48xlarge"
sed -e "s|value: glm-5-3-flash-model-weights-012345678901-us-east-1|value: ${WEIGHTS_BUCKET}|" \
  -e "/name: AWS_REGION/{n;s|value: .*|value: \"${AWS_REGION}\"|;}" \
  "$SCRIPT_DIR/fp8-p6-b300.48xlarge-fp8kv-8k-tp2-dp4-flashinfer.yaml" \
  | kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" apply -f -
# Wait for the weights to stage and all four server replicas to start.
echo "==> Waiting for the GLM-5.3-Flash server"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" rollout status \
  deployment/glm53-vllm-b300-fp8kv-8k-tp2-dp4-flashinfer \
  --timeout=3600s
# Confirm the expected model is served.
echo "==> Checking the served model"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/glm53-vllm-b300-fp8kv-8k-tp2-dp4-flashinfer \
  --container vllm \
  -- curl -s -w '\n' localhost:8000/v1/models
# Record the live KV-cache allocation.
echo "==> Reading the KV-cache configuration"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/glm53-vllm-b300-fp8kv-8k-tp2-dp4-flashinfer \
  --container vllm \
  -- sh -c "curl -s localhost:8000/metrics | grep 'vllm:cache_config_info'"
# Print the attention backend the server selected.
echo "==> Confirming the attention backend is FLASHINFER_MLA_SPARSE"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" logs \
  deployment/glm53-vllm-b300-fp8kv-8k-tp2-dp4-flashinfer \
  --container vllm \
  | grep -F "FLASHINFER_MLA_SPARSE [kv_cache=fp8]"
# Validate the serving manifest.
echo "==> Validating the GLM-5.3-Flash serving manifest"
eks-bench validate-manifests \
  glm-5.3-flash/fp8-p6-b300.48xlarge-fp8kv-8k-tp2-dp4-flashinfer.yaml
