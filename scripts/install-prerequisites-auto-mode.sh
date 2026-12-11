#!/usr/bin/env bash
set -euo pipefail

: "${AWS_REGION:?Set AWS_REGION before running this script}"
: "${EKS_CLUSTER_NAME:?Set EKS_CLUSTER_NAME before running this script}"
: "${HUGGING_FACE_HUB_TOKEN:?Set HUGGING_FACE_HUB_TOKEN before running this script}"
: "${NAMESPACE:?Set NAMESPACE before running this script}"

# Configure kubectl with a context named after the EKS cluster.
echo "==> Configuring kubeconfig context $EKS_CLUSTER_NAME"
aws eks update-kubeconfig \
  --name "$EKS_CLUSTER_NAME" \
  --region "$AWS_REGION" \
  --alias "$EKS_CLUSTER_NAME"

# Confirm the cluster runs EKS Auto Mode compute, which supplies the NVIDIA device plugin this script does not install.
echo "==> Confirming $EKS_CLUSTER_NAME runs EKS Auto Mode compute"
aws eks describe-cluster --name "$EKS_CLUSTER_NAME" --region "$AWS_REGION" \
  --query cluster.computeConfig.enabled --output text \
  | grep -x True

# Create the namespace used by benchmark workloads.
echo "==> Creating namespace $NAMESPACE"
kubectl --context "$EKS_CLUSTER_NAME" create namespace "$NAMESPACE" \
  --dry-run=client -o yaml \
  | kubectl --context "$EKS_CLUSTER_NAME" apply -f -

# Create or update the Hugging Face token Secret used by model downloads.
echo "==> Applying Secret $NAMESPACE/hf-token"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
  create secret generic hf-token \
  --from-literal=token="$HUGGING_FACE_HUB_TOKEN" \
  --dry-run=client -o yaml \
  | kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" apply -f -

# Confirm the Hugging Face token secret exists.
echo "==> Confirming secret $NAMESPACE/hf-token"
kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" get secret hf-token
