#!/usr/bin/env bash
set -euo pipefail
: "${AWS_REGION:?Set AWS_REGION before running this script}"
: "${EKS_CLUSTER_NAME:?Set EKS_CLUSTER_NAME before running this script}"
INSTANCE_TYPE=${1:?Pass the instance type, for example p5en.48xlarge}
RESERVATION_ID=${2:?Pass a Capacity Block or ODCR reservation id (e.g. cr-0123456789abcdef0). To find one, run: aws ec2 describe-capacity-block-offerings --instance-type <type> --instance-count <n> --capacity-duration-hours <h>. This script never purchases a reservation.}
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# A Karpenter resource name cannot contain dots, so the node pool name uses dashes.
NODE_NAME="bench-cb-${INSTANCE_TYPE//./-}"
# The Auto Mode node role eksctl created, and the cluster security group the NodeClass attaches.
NODE_ROLE_ARN=$(aws eks describe-cluster --name "$EKS_CLUSTER_NAME" --region "$AWS_REGION" \
  --query cluster.computeConfig.nodeRoleArn --output text)
CLUSTER_SG=$(aws eks describe-cluster --name "$EKS_CLUSTER_NAME" --region "$AWS_REGION" \
  --query cluster.resourcesVpcConfig.clusterSecurityGroupId --output text)
# One node's GPU count caps the pool at a single benchmark node.
GPU_LIMIT=$(aws ec2 describe-instance-types --instance-types "$INSTANCE_TYPE" --region "$AWS_REGION" \
  --query 'InstanceTypes[0].GpuInfo.Gpus[0].Count' --output text)
# Apply the NodeClass and NodePool with the cluster, instance type and reservation filled in.
echo "==> Applying Capacity Block NodePool $NODE_NAME ($INSTANCE_TYPE, $RESERVATION_ID, $GPU_LIMIT GPUs, NVMe ephemeral storage)"
sed -e "s|NODE_NAME|${NODE_NAME}|g" \
  -e "s|NODE_ROLE|${NODE_ROLE_ARN##*/}|g" \
  -e "s|CLUSTER_SECURITY_GROUP|${CLUSTER_SG}|g" \
  -e "s|CLUSTER_NAME|${EKS_CLUSTER_NAME}|g" \
  -e "s|INSTANCE_TYPE|${INSTANCE_TYPE}|g" \
  -e "s|RESERVATION_ID|${RESERVATION_ID}|g" \
  -e "s|GPU_LIMIT|${GPU_LIMIT}|g" \
  "$SCRIPT_DIR/../k8s/examples/auto-mode-capacity-block-nodepool.yaml" \
  | kubectl --context "$EKS_CLUSTER_NAME" apply -f -
# Wait for the NodePool to resolve its role, subnets, security group and reservation. A node launches
# only while the reservation is active and a benchmark pod needs one.
echo "==> Waiting for NodePool $NODE_NAME to become ready"
kubectl --context "$EKS_CLUSTER_NAME" wait --for=condition=Ready nodepool/"$NODE_NAME" --timeout=5m
