#!/usr/bin/env bash
set -euo pipefail
: "${EKS_CLUSTER_NAME:?Set EKS_CLUSTER_NAME before running this script}"
: "${NAMESPACE:?Set NAMESPACE before running this script}"
: "${AWS_REGION:?Set AWS_REGION before running this script}"
DEPLOYMENT=${1:?Pass the vLLM deployment name, for example qwen36-vllm-g7-2xl-nvfp4-8k-batch-seq32-marlin}
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
TRACE_DIR="$SCRIPT_DIR/../docs/results/traces/$DEPLOYMENT"
# Read the capture prefix start-vllm-profile.sh recorded, which fails if the profiler was not started.
echo "==> Reading the capture prefix on $DEPLOYMENT"
PREFIX=$(kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/"$DEPLOYMENT" \
  --container vllm \
  -- cat /models/vllm-profile-prefix)
# Stop the profiler, which returns once the traces are written.
echo "==> Stopping the vLLM profiler and writing the $PREFIX traces"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/"$DEPLOYMENT" \
  --container vllm \
  -- curl -sS --fail -w '\n' -X POST localhost:8000/stop_profile
# Read the weights bucket the server stages from, which also holds its profiler traces.
echo "==> Reading the weights bucket of $DEPLOYMENT"
WEIGHTS_BUCKET=$(kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" get deployment "$DEPLOYMENT" \
  -o jsonpath='{.spec.template.spec.initContainers[?(@.name=="fetch-weights")].env[?(@.name=="WEIGHTS_BUCKET")].value}')
# Upload this capture's traces from the server to S3 with the server's own credentials.
echo "==> Uploading the $PREFIX traces to s3://$WEIGHTS_BUCKET/profiles/$DEPLOYMENT/"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/"$DEPLOYMENT" \
  --container vllm \
  -- python3 -c 'import boto3, glob, os, sys; s3 = boto3.client("s3"); [(s3.upload_file(f, sys.argv[1], f"profiles/{sys.argv[2]}/{os.path.basename(f)}"), print(f)) for f in glob.glob(f"/models/vllm-profile/{sys.argv[3]}*")]' \
  "$WEIGHTS_BUCKET" "$DEPLOYMENT" "$PREFIX"
# Download this capture's traces to the gitignored traces directory.
echo "==> Downloading the $PREFIX traces to $TRACE_DIR"
aws s3 cp "s3://$WEIGHTS_BUCKET/profiles/$DEPLOYMENT/" "$TRACE_DIR/" --region "$AWS_REGION" \
  --recursive --exclude "*" --include "$PREFIX*"
# Remove the capture prefix, so eks-bench measure runs without -profiled again.
echo "==> Removing the capture prefix on $DEPLOYMENT"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec \
  deployment/"$DEPLOYMENT" \
  --container vllm \
  -- rm /models/vllm-profile-prefix
# Confirm this capture wrote the GPU worker's trace, and print its path from the repository root.
echo "==> Checking for the rank0 GPU trace, which opens in https://ui.perfetto.dev/; no trace means the profiler saw no load"
cd "$SCRIPT_DIR/.."
ls docs/results/traces/"$DEPLOYMENT"/"$PREFIX"*rank0*.pt.trace.json.gz
# Print this capture's rank0 kernel summary.
echo "==> Printing the rank0 kernel summary"
ls docs/results/traces/"$DEPLOYMENT"/"$PREFIX"*rank0*.profiler_out.txt
# Print the DCGM and vLLM metrics file of the newest profiled benchmark run.
echo "==> Printing the DCGM and vLLM metrics file of the profiled benchmark run"
ls -t docs/results/metrics-*-profiled-*.txt | grep -v superseded | head -1
