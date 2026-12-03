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
# Deploy the Qwen3.6-35B-A3B Marlin batch server with the weights bucket and its region filled in.
echo "==> Deploying Qwen3.6-35B-A3B NVFP4 Marlin batch server on g7.48xlarge"
sed -e "s|value: qwen3-6-35b-a3b-model-weights-012345678901-us-east-1|value: ${WEIGHTS_BUCKET}|" \
  -e "/name: AWS_REGION/{n;s|value: .*|value: \"${AWS_REGION}\"|;}" \
  "$SCRIPT_DIR/nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-batch-seq46-marlin.yaml" \
  | kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" apply -f -
# Wait for the weights to stage and all eight server replicas to start.
echo "==> Waiting for the Qwen3.6-35B-A3B Marlin batch server"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" rollout status \
  deployment/qwen36-vllm-g7-nvfp4-8k-dp8-batch-seq46-marlin \
  --timeout=3600s
# Confirm the expected model is served.
echo "==> Checking the served model"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen36-vllm-g7-nvfp4-8k-dp8-batch-seq46-marlin \
  --container vllm \
  -- curl -fsS -w '\n' localhost:8000/v1/models \
  | grep 'qwen3.6-35b-a3b'
# Confirm model storage is on the node's NVMe array instead of its EBS root volume.
echo "==> Confirming /models is on NVMe RAID0"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen36-vllm-g7-nvfp4-8k-dp8-batch-seq46-marlin \
  --container vllm \
  -- sh -c 'model_source=$(df -P /models | awk '\''NR==2 {print $1}'\''); root_source=$(df -P / | awk '\''NR==2 {print $1}'\''); available_gib=$(df -Pk /models | awk '\''NR==2 {print int($4/1048576)}'\''); echo "/models=$model_source root=$root_source free=${available_gib}GiB"; test "$model_source" != "$root_source"; test "$available_gib" -ge 100'
# Record the live KV-cache allocation.
echo "==> Reading the KV-cache configuration"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen36-vllm-g7-nvfp4-8k-dp8-batch-seq46-marlin \
  --container vllm \
  -- sh -c "curl -fsS localhost:8000/metrics | grep 'vllm:cache_config_info'"
# Confirm the KV cache is FP8 and prefix caching is off.
echo "==> Confirming FP8 KV cache with prefix caching disabled"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen36-vllm-g7-nvfp4-8k-dp8-batch-seq46-marlin \
  --container vllm \
  -- sh -c "curl -fsS localhost:8000/metrics | grep 'vllm:cache_config_info'" \
  | grep 'cache_dtype="fp8"' \
  | grep 'enable_prefix_caching="False"'
# Confirm the KV pool holds all 46 sequences at the full 8,192-token context.
echo "==> Confirming KV max concurrency at 8,192 tokens is at least 46"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen36-vllm-g7-nvfp4-8k-dp8-batch-seq46-marlin \
  --container vllm \
  -- sh -c "curl -fsS localhost:8000/metrics | grep 'vllm:cache_config_info'" \
  | grep -oE 'kv_cache_max_concurrency="[0-9.]+"' \
  | awk -F'"' '{print; exit !($2 >= 46)}'
# Confirm the attention backend is FlashInfer.
echo "==> Confirming the attention backend is FLASHINFER"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" logs \
  deployment/qwen36-vllm-g7-nvfp4-8k-dp8-batch-seq46-marlin \
  --container vllm \
  | grep "Using AttentionBackendEnum.FLASHINFER backend"
# Confirm FlashInfer selected XQA decode on SM120.
echo "==> Confirming FlashInfer XQA decode on SM120"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" logs \
  deployment/qwen36-vllm-g7-nvfp4-8k-dp8-batch-seq46-marlin \
  --container vllm \
  | grep -E 'FlashInfer resolved query dtypes:.*decode_backend=xqa.*arch=sm120'
# Confirm the runtime selected the Marlin NVFP4 MoE backend.
echo "==> Confirming the MARLIN NvFp4 MoE backend"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" logs \
  deployment/qwen36-vllm-g7-nvfp4-8k-dp8-batch-seq46-marlin \
  --container vllm \
  | grep "Using MARLIN NvFp4 MoE backend"
# Send one chat request with a tool schema and require a parsed tool call.
echo "==> Checking qwen3_coder tool-call parsing"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen36-vllm-g7-nvfp4-8k-dp8-batch-seq46-marlin \
  --container vllm \
  -- curl -fsS localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6-35b-a3b","messages":[{"role":"user","content":"Look up the grade 5 math standard 5.NF.1 with the lookup_standard tool."}],"tools":[{"type":"function","function":{"name":"lookup_standard","description":"Look up an education standard by its code.","parameters":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"]}}}],"tool_choice":"auto","max_tokens":256,"temperature":0}' \
  | grep -E '"tool_calls"[[:space:]]*:[[:space:]]*\[[[:space:]]*\{.*"name"[[:space:]]*:[[:space:]]*"lookup_standard"'
# Run one local chat completion through prefill and decode.
echo "==> Checking SM120 prefill and decode"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen36-vllm-g7-nvfp4-8k-dp8-batch-seq46-marlin \
  --container vllm \
  -- curl -fsS localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6-35b-a3b","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":1}' \
  | grep -E '"model"[[:space:]]*:[[:space:]]*"qwen3\.6-35b-a3b"'
# Validate the serving manifest.
echo "==> Validating the Qwen3.6-35B-A3B Marlin batch serving manifest"
eks-bench validate-manifests \
  qwen3.6-35b-a3b/nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-batch-seq46-marlin.yaml
