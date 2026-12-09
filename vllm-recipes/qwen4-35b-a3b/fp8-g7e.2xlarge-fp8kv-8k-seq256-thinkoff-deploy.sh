#!/usr/bin/env bash
set -euo pipefail
: "${EKS_CLUSTER_NAME:?Set EKS_CLUSTER_NAME before running this script}"
: "${NAMESPACE:?Set NAMESPACE before running this script}"
: "${AWS_REGION:?Set AWS_REGION before running this script}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
WEIGHTS_BUCKET="qwen4-35b-a3b-model-weights-$(aws sts get-caller-identity --query Account --output text)-${AWS_REGION}"
# Apply the qwen4-35b-a3b-bench ServiceAccount the server runs as.
echo "==> Applying ServiceAccount qwen4-35b-a3b-bench"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" create serviceaccount qwen4-35b-a3b-bench \
  --dry-run=client -o yaml \
  | kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" apply -f -
# Deploy the Qwen4-35B-A3B server with the weights bucket and its region filled in.
echo "==> Deploying Qwen4-35B-A3B FP8 on g7e.2xlarge"
sed -e "s|value: qwen4-35b-a3b-model-weights-012345678901-us-east-1|value: ${WEIGHTS_BUCKET}|" \
  -e "/name: AWS_REGION/{n;s|value: .*|value: \"${AWS_REGION}\"|;}" \
  "$SCRIPT_DIR/fp8-g7e.2xlarge-fp8kv-8k-seq256-thinkoff.yaml" \
  | kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" apply -f -
# Wait for the weights to stage and the server to start.
echo "==> Waiting for the Qwen4-35B-A3B server"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" rollout status \
  deployment/qwen4-vllm-g7e-2xl-fp8-8k-thinkoff \
  --timeout=3600s
# Confirm the expected model is served.
echo "==> Checking the served model"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen4-vllm-g7e-2xl-fp8-8k-thinkoff \
  --container vllm \
  -- curl -fsS -w '\n' localhost:8000/v1/models \
  | grep 'qwen4-35b-a3b'
# Confirm the Rust frontend launched instead of the Python API server.
echo "==> Confirming the Rust frontend is serving"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" logs \
  deployment/qwen4-vllm-g7e-2xl-fp8-8k-thinkoff \
  --container vllm \
  | grep -F 'Launching Rust frontend:'
# Confirm model storage is on the node's NVMe array instead of its EBS root volume.
echo "==> Confirming /models is on NVMe RAID0"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen4-vllm-g7e-2xl-fp8-8k-thinkoff \
  --container vllm \
  -- sh -c 'model_source=$(df -P /models | awk '\''NR==2 {print $1}'\''); root_source=$(df -P / | awk '\''NR==2 {print $1}'\''); available_gib=$(df -Pk /models | awk '\''NR==2 {print int($4/1048576)}'\''); echo "/models=$model_source root=$root_source free=${available_gib}GiB"; test "$model_source" != "$root_source"; test "$available_gib" -ge 100'
# Record the live KV-cache allocation.
echo "==> Reading the KV-cache configuration"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen4-vllm-g7e-2xl-fp8-8k-thinkoff \
  --container vllm \
  -- sh -c "curl -fsS localhost:8000/metrics | grep 'vllm:cache_config_info'"
# Confirm the KV cache is FP8, prefix caching is off, and the memory fraction is 0.95.
echo "==> Confirming FP8 KV cache, prefix caching disabled, and memory fraction 0.95"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen4-vllm-g7e-2xl-fp8-8k-thinkoff \
  --container vllm \
  -- sh -c "curl -fsS localhost:8000/metrics | grep 'vllm:cache_config_info'" \
  | grep -E '[{,]cache_dtype="fp8"' \
  | grep -E '[{,]enable_prefix_caching="False"' \
  | grep -E '[{,]gpu_memory_utilization="0.95"'
# Confirm the KV pool holds all 256 sequences at the full 8,192-token context.
echo "==> Confirming KV max concurrency at 8,192 tokens is at least 256"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen4-vllm-g7e-2xl-fp8-8k-thinkoff \
  --container vllm \
  -- sh -c "curl -fsS localhost:8000/metrics | grep 'vllm:cache_config_info'" \
  | grep -oE 'kv_cache_max_concurrency="[0-9.]+"' \
  | awk -F'"' '{print; exit !($2 >= 256)}'
# Confirm decode CUDA graphs cover all 256 sequences.
echo "==> Confirming decode CUDA graphs up to 256 requests"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" logs \
  deployment/qwen4-vllm-g7e-2xl-fp8-8k-thinkoff \
  --container vllm \
  | grep -oE "'decode_cudagraph_capture_request_sizes': \[[0-9, ]*\], 'max_decode_cudagraph_capture_requests': 256[,}]"
# Confirm the scheduler chunks prefill at 16,384 tokens per step.
echo "==> Confirming chunked prefill at 16,384 batched tokens"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" logs \
  deployment/qwen4-vllm-g7e-2xl-fp8-8k-thinkoff \
  --container vllm \
  | grep -F 'Chunked prefill is enabled with max_num_batched_tokens=16384.'
# Confirm the Rust frontend was launched with a stream interval of 10 tokens.
echo "==> Confirming the stream interval is 10 tokens"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" logs \
  deployment/qwen4-vllm-g7e-2xl-fp8-8k-thinkoff \
  --container vllm \
  | grep -F 'Launching Rust frontend:' \
  | grep -oE '"stream_interval": 10[,}]'
# Confirm the n-gram embedding table stayed in host memory: the GPU load must stay under 45 GiB.
echo "==> Confirming the model load is under 45 GiB"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" logs \
  deployment/qwen4-vllm-g7e-2xl-fp8-8k-thinkoff \
  --container vllm \
  | grep -oE 'Model loading took [0-9.]+ GiB' \
  | awk '{print; exit !($4 < 45)}'
# Send one chat request and require no reasoning text in the reply.
echo "==> Confirming the reply carries no reasoning text"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen4-vllm-g7e-2xl-fp8-8k-thinkoff \
  --container vllm \
  -- curl -fsS localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":32,"temperature":0}' \
  | awk '{print} /"reasoning(_content)?"[[:space:]]*:[[:space:]]*"[^"]/ {found=1} END {exit found}'
# Send one chat request and require that no think tag leaked into the answer.
echo "==> Confirming no <think> tag in the answer"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen4-vllm-g7e-2xl-fp8-8k-thinkoff \
  --container vllm \
  -- curl -fsS localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Name three primary colours."}],"max_tokens":64,"temperature":0}' \
  | awk '{print} /<\/?think>/ {found=1} END {exit found}'
# Send the same prompt with and without a 512x384 PNG, and require 180-200 image tokens.
echo "==> Measuring the prompt tokens of one 512x384 image"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/qwen4-vllm-g7e-2xl-fp8-8k-thinkoff \
  --container vllm \
  -- sh -c "text=\$(curl -fsS localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Describe the image.\"}]}],\"max_tokens\":1}' | grep -oE '\"prompt_tokens\"[[:space:]]*:[[:space:]]*[0-9]+' | grep -oE '[0-9]+\$'); image=\$(curl -fsS localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAgAAAAGACAAAAAD+S4VjAAACjUlEQVR42u3SAQ0AAAzCMKQjHRtP3klYmup1sQAAASAABIAAEAACQAAIAAEgAASAABAAAkAACAABIAAEgAAQAAJAAAgAASAABIAAEAACQAAIAAEgAASAABAAAkAACAABIAAEgAAQAAJAAAgAASAABIAAEAACQAAIAAEgAASAABAAAkAACAABIAAEgAAQAAJAAAgAASAABIAAEAACQAAIAAEgAASAAADAAgAEgAAQAAJAAAgAASAABIAAEAACQAAIAAEgAASAABAAAkAACAABIAAEgAAQAAJAAAgAASAABIAAEAACQAAIAAEgAASAABAAAkAACAABIAAEgAAQAAJAAAgAASAABIAAEAACQAAIAAEgAASAABAAAkAACAABIAAEgAAQAAJAAAgAASAABIAAEAACAAALABAAAkAACAABIAAEgAAQAAJAAAgAASAABIAAEAACQAAIAAEgAASAABAAAkAACAABIAAEgAAQAAJAAAgAASAABIAAEAACQAAIAAEgAASAABAAAkAACAABIAAEgAAQAAJAAAgAASAABIAAEAACQAAIAAEgAASAABAAAkAACAABIAAEgAAQAAJAAAgAACwAQAAIAAEgAASAABAAAkAACAABIAAEgAAQAAJAAAgAASAABIAAEAACQAAIAAEgAASAABAAAkAACAABIAAEgAAQAAJAAAgAASAABIAAEAACQAAIAAEgAASAABAAAkAACAABIAAEgAAQAAJAAAgAASAABIAAEAACQAAIAAEgAASAABAAAkAACAABIAAAsAAAASAABIAAEAACQAAIAAEgAASAABAAAkAACAABIAAEgAAQAAJAAAgAASAABIAAEAACQAAIAAEgAASAABAAutQA3PsWgR+hMfcAAAAASUVORK5CYII=\"}},{\"type\":\"text\",\"text\":\"Describe the image.\"}]}],\"max_tokens\":1}' | grep -oE '\"prompt_tokens\"[[:space:]]*:[[:space:]]*[0-9]+' | grep -oE '[0-9]+\$'); echo \"image prompt tokens: \$((image - text))\"" \
  | awk '{print; exit !($4 >= 180 && $4 <= 200)}'
# Validate the serving manifest.
echo "==> Validating the Qwen4-35B-A3B serving manifest"
eks-bench validate-manifests \
  qwen4-35b-a3b/fp8-g7e.2xlarge-fp8kv-8k-seq256-thinkoff.yaml
