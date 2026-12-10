#!/usr/bin/env bash
set -euo pipefail
: "${EKS_CLUSTER_NAME:?Set EKS_CLUSTER_NAME before running this script}"
: "${NAMESPACE:?Set NAMESPACE before running this script}"
: "${AWS_REGION:?Set AWS_REGION before running this script}"
# Run the open-loop server_qps capacity test against the Qwen4-35B-A3B FP8 MTP server. Poisson arrivals
# sweep five static request rates with rag_document. TTFT 4,000 ms plus 511 tokens at 50 ms
# approximates a 30 s end-to-end bound for 512 output tokens. The harness reports end-to-end
# latency but does not gate on it. Pass --dry-run to render the Job without creating it. Any extra
# arguments are forwarded to eks-bench, so the dry-run step and the real run share this one script.
echo "==> Running the open-loop server_qps capacity test (TTFT p99 <= 4,000 ms, TPOT p99 <= 50 ms)"
eks-bench measure \
  --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
  --service qwen4-vllm-g7e-2xl-fp8-8k-thinkoff \
  --protocol server_qps --profile rag_document \
  --instance g7e.2xlarge --model-tag qwen4-35b-a3b \
  --config fp8-fp8kv-8k-seq93-mtp3-thinkoff --quant fp8 \
  --model-id qwen4-35b-a3b \
  --tokenizer Qwen/Qwen4-35B-A3B-FP8 \
  --ttft-target 4000 --tpot-target 50 \
  --qps-levels 0.5,1,1.5,2,3 \
  --out-dir docs/results \
  --reps 1 \
  "$@"
