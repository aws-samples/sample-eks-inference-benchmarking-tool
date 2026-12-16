#!/usr/bin/env bash
set -euo pipefail
: "${EKS_CLUSTER_NAME:?Set EKS_CLUSTER_NAME before running this script}"
: "${NAMESPACE:?Set NAMESPACE before running this script}"
: "${AWS_REGION:?Set AWS_REGION before running this script}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
WEIGHTS_BUCKET="glm-5-2-model-weights-$(aws sts get-caller-identity --query Account --output text)-${AWS_REGION}"
# Apply the glm-5-2-bench ServiceAccount the server runs as.
echo "==> Applying ServiceAccount glm-5-2-bench"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" create serviceaccount glm-5-2-bench \
  --dry-run=client -o yaml \
  | kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" apply -f -
# Deploy the GLM-5.2 server with the weights bucket and its region filled in.
echo "==> Deploying GLM-5.2 NVFP4 on p6-b300.48xlarge"
sed -e "s|value: glm-5-2-model-weights-012345678901-us-east-1|value: ${WEIGHTS_BUCKET}|" \
  -e "/name: AWS_REGION/{n;s|value: .*|value: \"${AWS_REGION}\"|;}" \
  "$SCRIPT_DIR/nvfp4-p6-b300.48xlarge.yaml" \
  | kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" apply -f -
# Wait for the weights to stage and both server replicas to start.
echo "==> Waiting for the GLM-5.2 server"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" rollout status \
  deployment/glm-52-b300-nvfp4 \
  --timeout=3600s
# Confirm the expected model is served.
echo "==> Checking the served model"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/glm-52-b300-nvfp4 \
  --container vllm \
  -- curl -s -w '\n' localhost:8000/v1/models
# Record the live KV-cache allocation.
echo "==> Reading the KV-cache configuration"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/glm-52-b300-nvfp4 \
  --container vllm \
  -- sh -c "curl -s localhost:8000/metrics | grep 'vllm:cache_config_info'"
# Print the attention backend the server selected.
echo "==> Confirming the attention backend is FLASHINFER_MLA_SPARSE"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" logs \
  deployment/glm-52-b300-nvfp4 \
  --container vllm \
  | grep -F "FLASHINFER_MLA_SPARSE [kv_cache=fp8]"
# Validate the serving manifest.
echo "==> Validating the GLM-5.2 serving manifest"
eks-bench validate-manifests \
  glm-5.2/nvfp4-p6-b300.48xlarge.yaml
