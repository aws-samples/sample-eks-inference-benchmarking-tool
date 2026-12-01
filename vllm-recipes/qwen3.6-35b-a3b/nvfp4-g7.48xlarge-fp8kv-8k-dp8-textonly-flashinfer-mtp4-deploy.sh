#!/usr/bin/env bash
set -euo pipefail
: "${EKS_CLUSTER_NAME:?Set EKS_CLUSTER_NAME before running this script}"
: "${NAMESPACE:?Set NAMESPACE before running this script}"
: "${AWS_REGION:?Set AWS_REGION before running this script}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
WEIGHTS_BUCKET="qwen3-6-35b-a3b-model-weights-$(aws sts get-caller-identity --query Account --output text)-${AWS_REGION}"
# Apply the qwen3-6-35b-a3b-bench ServiceAccount the server runs as.
echo "==> Applying ServiceAccount qwen3-6-35b-a3b-bench"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" create serviceaccount qwen3-6-35b-a3b-bench \
  --dry-run=client -o yaml \
  | kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" apply -f -
# Deploy the Qwen3.6-35B-A3B MTP4 server with the weights bucket and its region filled in.
echo "==> Deploying Qwen3.6-35B-A3B NVFP4 MTP4 on g7.48xlarge"
sed -e "s|value: qwen3-6-35b-a3b-model-weights-012345678901-us-east-1|value: ${WEIGHTS_BUCKET}|" \
  -e "/name: AWS_REGION/{n;s|value: .*|value: \"${AWS_REGION}\"|;}" \
  "$SCRIPT_DIR/nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-flashinfer-mtp4.yaml" \
  | kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" apply -f -
# Wait for the weights to stage and all eight server replicas to start.
echo "==> Waiting for the Qwen3.6-35B-A3B MTP4 server"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" rollout status \
  deployment/qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer-mtp4 \
  --timeout=3600s
# Confirm the expected model is served.
echo "==> Checking the served model"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer-mtp4 \
  --container vllm \
  -- curl -fsS -w '\n' localhost:8000/v1/models \
  | grep 'qwen3.6-35b-a3b'
# Confirm model storage is on the node's NVMe array instead of its EBS root volume.
echo "==> Confirming /models is on NVMe RAID0"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer-mtp4 \
  --container vllm \
  -- sh -c 'model_source=$(df -P /models | awk '\''NR==2 {print $1}'\''); root_source=$(df -P / | awk '\''NR==2 {print $1}'\''); available_gib=$(df -Pk /models | awk '\''NR==2 {print int($4/1048576)}'\''); echo "/models=$model_source root=$root_source free=${available_gib}GiB"; test "$model_source" != "$root_source"; test "$available_gib" -ge 100'
# Record the live KV-cache allocation.
echo "==> Reading the KV-cache configuration"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer-mtp4 \
  --container vllm \
  -- sh -c "curl -fsS localhost:8000/metrics | grep 'vllm:cache_config_info'"
# Confirm the attention backend is FlashInfer.
echo "==> Confirming the attention backend is FLASHINFER"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" logs \
  deployment/qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer-mtp4 \
  --container vllm \
  | grep "Using AttentionBackendEnum.FLASHINFER backend"
# Confirm the runtime selected ModelOpt FP4 quantization.
echo "==> Confirming ModelOpt FP4 quantization"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" logs \
  deployment/qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer-mtp4 \
  --container vllm \
  | grep -iE 'modelopt[_ -]?fp4|ModelOptFp4Config'
# Confirm the runtime selected a Marlin MoE backend.
echo "==> Confirming the Marlin MoE backend"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" logs \
  deployment/qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer-mtp4 \
  --container vllm \
  | grep -iE 'marlin.*moe|moe.*marlin'
# Confirm FlashInfer selected XQA decode on SM120.
echo "==> Confirming FlashInfer XQA decode on SM120"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" logs \
  deployment/qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer-mtp4 \
  --container vllm \
  | grep -E 'FlashInfer resolved query dtypes:.*decode_backend=xqa.*arch=sm120'
# Run one local chat completion through prefill and decode.
echo "==> Checking SM120 prefill and decode"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer-mtp4 \
  --container vllm \
  -- curl -fsS localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6-35b-a3b","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":1}' \
  | grep -E '"model"[[:space:]]*:[[:space:]]*"qwen3\.6-35b-a3b"'
# Drive one request and require speculative-decoding metrics.
echo "==> Confirming MTP speculative decoding is active"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer-mtp4 \
  --container vllm \
  -- sh -c "curl -fsS localhost:8000/v1/completions -H 'Content-Type: application/json' -d '{\"model\":\"qwen3.6-35b-a3b\",\"prompt\":\"A strong lesson plan begins with\",\"max_tokens\":32}' >/dev/null && curl -fsS localhost:8000/metrics | grep 'vllm:spec_decode_num_accepted_tokens'"
# Validate the serving manifest.
echo "==> Validating the Qwen3.6-35B-A3B MTP4 serving manifest"
eks-bench validate-manifests \
  qwen3.6-35b-a3b/nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-flashinfer-mtp4.yaml
