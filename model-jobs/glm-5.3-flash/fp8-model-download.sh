#!/usr/bin/env bash
set -euo pipefail
: "${EKS_CLUSTER_NAME:?Set EKS_CLUSTER_NAME before running this script}"
: "${NAMESPACE:?Set NAMESPACE before running this script}"
: "${AWS_REGION:?Set AWS_REGION before running this script}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
WEIGHTS_BUCKET="glm-5-3-flash-model-weights-$(aws sts get-caller-identity --query Account --output text)-${AWS_REGION}"
# Create the model's weights bucket if it does not exist.
echo "==> Creating bucket $WEIGHTS_BUCKET"
aws s3api head-bucket --bucket "$WEIGHTS_BUCKET" >/dev/null 2>&1 \
  || aws s3 mb "s3://$WEIGHTS_BUCKET" --region "$AWS_REGION"
# Keep all four S3 Block Public Access settings enabled.
echo "==> Blocking public access to $WEIGHTS_BUCKET"
aws s3api put-public-access-block --bucket "$WEIGHTS_BUCKET" --region "$AWS_REGION" \
  --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
# Apply the glm-5-3-flash-bench ServiceAccount the staging Job runs as.
echo "==> Applying ServiceAccount glm-5-3-flash-bench"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" create serviceaccount glm-5-3-flash-bench \
  --dry-run=client -o yaml \
  | kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" apply -f -
# Start the Job that stages the published checkpoint from Hugging Face to S3.
echo "==> Staging the GLM-5.3-Flash FP8 checkpoint to s3://$WEIGHTS_BUCKET/glm-5.3-flash-fp8/"
sed -e "s|value: glm-5-3-flash-model-weights-012345678901-us-east-1|value: ${WEIGHTS_BUCKET}|" \
  -e "/name: AWS_REGION/{n;s|value: .*|value: ${AWS_REGION}|;}" \
  "$SCRIPT_DIR/fp8-model-download.yaml" \
  | kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" apply -f -
# Wait for the Job, which fails on a revision, shard-count, partial-file, or size mismatch.
echo "==> Waiting for the staging Job"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" wait \
  --for=condition=complete job/glm-5-3-flash-fp8-hf-to-s3 \
  --timeout=24h
# Confirm S3 holds all 62 shards and their exact object bytes.
echo "==> Checking the shard count and bytes in S3"
aws s3api list-objects-v2 --bucket "$WEIGHTS_BUCKET" --prefix glm-5.3-flash-fp8/ \
  --region "$AWS_REGION" --output json \
  | python3 -c 'import json,sys; o=json.load(sys.stdin).get("Contents",[]); s=[x for x in o if x["Key"].endswith(".safetensors")]; p=[x for x in o if ".part" in x["Key"] or ".incomplete" in x["Key"]]; print(len(s),sum(x["Size"] for x in s),len(p))' \
  | grep -x '62 328337455672 0'
# Confirm S3 records the exact published checkpoint revision.
echo "==> Checking the checkpoint revision in S3"
aws s3 cp "s3://${WEIGHTS_BUCKET}/glm-5.3-flash-fp8/.checkpoint-revision" - \
  --region "$AWS_REGION" | grep -x '04c4e9e95c5da8862dced7e5056455116f83a7e0'
