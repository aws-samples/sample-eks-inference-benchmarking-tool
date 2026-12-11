#!/usr/bin/env bash
set -euo pipefail
: "${AWS_REGION:?Set AWS_REGION before running this script}"
: "${EKS_CLUSTER_NAME:?Set EKS_CLUSTER_NAME before running this script}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# Discover the region's standard availability zones so the cluster spans them all. This guarantees a
# Capacity Block in any of the region's zones has a subnet in its AZ for Auto Mode to launch into.
# Local zones and opt-in zones are excluded, since the EKS control plane does not run in them.
echo "==> Discovering standard availability zones in $AWS_REGION"
AZS=$(aws ec2 describe-availability-zones --region "$AWS_REGION" \
  --filters "Name=zone-type,Values=availability-zone" "Name=opt-in-status,Values=opt-in-not-required" \
  --query 'AvailabilityZones[].ZoneName' --output text)
AZ_LIST="[$(printf '%s' "$AZS" | tr '[:space:]' '\n' | grep -v '^$' | sort | paste -sd, -)]"
echo "    availability zones: $AZ_LIST"
# Create the Auto Mode cluster if it does not exist, filling the name, region and AZs from the environment.
echo "==> Creating EKS Auto Mode cluster $EKS_CLUSTER_NAME in $AWS_REGION"
eksctl get cluster --name "$EKS_CLUSTER_NAME" --region "$AWS_REGION" >/dev/null 2>&1 \
  || sed -e "s|CLUSTER_NAME|${EKS_CLUSTER_NAME}|g" -e "s|region: AWS_REGION|region: ${AWS_REGION}|" \
    -e "s|availabilityZones: AVAILABILITY_ZONES|availabilityZones: ${AZ_LIST}|" \
    "$SCRIPT_DIR/../k8s/examples/eksctl-auto-mode-cluster.yaml" \
    | eksctl create cluster -f -
# Point kubectl at the cluster under a context named exactly $EKS_CLUSTER_NAME, which the steps below
# and every runbook use via --context. Runs on a rerun too, so the context exists even when the
# cluster already did.
echo "==> Writing kubeconfig context $EKS_CLUSTER_NAME"
aws eks update-kubeconfig --name "$EKS_CLUSTER_NAME" --region "$AWS_REGION" --alias "$EKS_CLUSTER_NAME"
# Confirm Auto Mode manages compute, block storage and load balancing.
echo "==> Confirming Auto Mode compute, block storage and load balancing"
aws eks describe-cluster --name "$EKS_CLUSTER_NAME" --region "$AWS_REGION" \
  --query '[cluster.computeConfig.enabled,cluster.storageConfig.blockStorage.enabled,cluster.kubernetesNetworkConfig.elasticLoadBalancing.enabled]' \
  --output text | tr '\t' ' ' | grep -x 'True True True'
# Apply the standing CPU NodePool that every benchmark client Job runs on, off the serving node. The
# NodeClass reuses the Auto Mode node role eksctl created and the cluster security group.
echo "==> Applying the benchmark-client CPU NodePool"
NODE_ROLE_ARN=$(aws eks describe-cluster --name "$EKS_CLUSTER_NAME" --region "$AWS_REGION" \
  --query cluster.computeConfig.nodeRoleArn --output text)
CLUSTER_SG=$(aws eks describe-cluster --name "$EKS_CLUSTER_NAME" --region "$AWS_REGION" \
  --query cluster.resourcesVpcConfig.clusterSecurityGroupId --output text)
sed -e "s|NODE_ROLE|${NODE_ROLE_ARN##*/}|g" -e "s|CLUSTER_SECURITY_GROUP|${CLUSTER_SG}|g" \
  -e "s|CLUSTER_NAME|${EKS_CLUSTER_NAME}|g" \
  "$SCRIPT_DIR/../k8s/examples/auto-mode-cpu-nodepool.yaml" \
  | kubectl --context "$EKS_CLUSTER_NAME" apply -f -
# Apply the large-NVMe CPU NodePool that huge-checkpoint HF-to-S3 staging Jobs run on.
echo "==> Applying the large-NVMe CPU staging NodePool"
sed -e "s|NODE_ROLE|${NODE_ROLE_ARN##*/}|g" -e "s|CLUSTER_SECURITY_GROUP|${CLUSTER_SG}|g" \
  -e "s|CLUSTER_NAME|${EKS_CLUSTER_NAME}|g" \
  "$SCRIPT_DIR/../k8s/examples/auto-mode-cpu-nvme-nodepool.yaml" \
  | kubectl --context "$EKS_CLUSTER_NAME" apply -f -
# Wait for both NodePools to resolve their role, subnets and security group.
echo "==> Waiting for the CPU NodePools to become ready"
kubectl --context "$EKS_CLUSTER_NAME" wait --for=condition=Ready \
  nodepool/bench-cpu nodepool/bench-cpu-nvme --timeout=5m
# Show the cluster.
echo "==> Showing cluster $EKS_CLUSTER_NAME"
eksctl get cluster --name "$EKS_CLUSTER_NAME" --region "$AWS_REGION"
