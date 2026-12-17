#!/usr/bin/env bash
set -euo pipefail
: "${EKS_CLUSTER_NAME:?Set EKS_CLUSTER_NAME before running this script}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Add NVIDIA's DCGM Exporter Helm repository.
echo "==> Adding the NVIDIA DCGM Exporter Helm repository"
helm repo add gpu-helm-charts https://nvidia.github.io/dcgm-exporter/helm-charts --force-update
# Refresh the local DCGM Exporter chart metadata.
echo "==> Updating the NVIDIA DCGM Exporter Helm repository"
helm repo update gpu-helm-charts
# Install the pinned NVIDIA DCGM Exporter on the GPU nodes.
echo "==> Installing NVIDIA DCGM Exporter chart 4.10.0"
helm upgrade --install dcgm-exporter gpu-helm-charts/dcgm-exporter \
  --version 4.10.0 \
  --namespace dcgm-exporter \
  --create-namespace \
  --values "$SCRIPT_DIR/../k8s/examples/dcgm-exporter-values.yaml" \
  --kube-context "$EKS_CLUSTER_NAME" \
  --atomic \
  --wait \
  --timeout 5m
# Wait for the DCGM Exporter DaemonSet, which runs one pod on each GPU node.
echo "==> Waiting for the DCGM Exporter DaemonSet"
kubectl --context "$EKS_CLUSTER_NAME" --namespace dcgm-exporter rollout status \
  daemonset/dcgm-exporter \
  --timeout=300s
