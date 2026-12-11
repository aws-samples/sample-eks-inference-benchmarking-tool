#!/usr/bin/env bash
set -euo pipefail
: "${AWS_REGION:?Set AWS_REGION before running this script}"
: "${EKS_CLUSTER_NAME:?Set EKS_CLUSTER_NAME before running this script}"
INSTANCE_TYPE=${1:?Pass the instance type, for example p5en.48xlarge}
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# On-demand by default, so a Spot reclaim cannot corrupt a benchmark; set CAPACITY_TYPE=spot to override.
CAPACITY_TYPE="${CAPACITY_TYPE:-on-demand}"
# A Karpenter resource name cannot contain dots, so the node pool name uses dashes.
NODE_NAME="bench-${INSTANCE_TYPE//./-}"
# The Auto Mode node role eksctl created, and the cluster security group the NodeClass attaches.
NODE_ROLE_ARN=$(aws eks describe-cluster --name "$EKS_CLUSTER_NAME" --region "$AWS_REGION" \
  --query cluster.computeConfig.nodeRoleArn --output text)
CLUSTER_SG=$(aws eks describe-cluster --name "$EKS_CLUSTER_NAME" --region "$AWS_REGION" \
  --query cluster.resourcesVpcConfig.clusterSecurityGroupId --output text)
# One node's GPU count caps the pool at a single benchmark node.
GPU_LIMIT=$(aws ec2 describe-instance-types --instance-types "$INSTANCE_TYPE" --region "$AWS_REGION" \
  --query 'InstanceTypes[0].GpuInfo.Gpus[0].Count' --output text)
# Apply the NodeClass and NodePool with the cluster, instance type and capacity type filled in.
echo "==> Applying NodePool $NODE_NAME ($INSTANCE_TYPE, $CAPACITY_TYPE, $GPU_LIMIT GPUs, NVMe ephemeral storage)"
sed -e "s|NODE_NAME|${NODE_NAME}|g" \
  -e "s|NODE_ROLE|${NODE_ROLE_ARN##*/}|g" \
  -e "s|CLUSTER_SECURITY_GROUP|${CLUSTER_SG}|g" \
  -e "s|CLUSTER_NAME|${EKS_CLUSTER_NAME}|g" \
  -e "s|INSTANCE_TYPE|${INSTANCE_TYPE}|g" \
  -e "s|CAPACITY_TYPE|${CAPACITY_TYPE}|g" \
  -e "s|GPU_LIMIT|${GPU_LIMIT}|g" \
  "$SCRIPT_DIR/../k8s/examples/auto-mode-gpu-nodepool.yaml" \
  | kubectl --context "$EKS_CLUSTER_NAME" apply -f -
# Wait for the NodePool to resolve its role, subnets and security group. No node launches until a
# benchmark pod needs one, and it scales to zero when idle.
echo "==> Waiting for NodePool $NODE_NAME to become ready"
kubectl --context "$EKS_CLUSTER_NAME" wait --for=condition=Ready nodepool/"$NODE_NAME" --timeout=5m
