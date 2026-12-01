#!/usr/bin/env bash
set -euo pipefail
: "${EKS_CLUSTER_NAME:?Set EKS_CLUSTER_NAME before running this script}"
: "${NAMESPACE:?Set NAMESPACE before running this script}"
ACTION=${1:?Pass before or after}
case "$ACTION" in
  before|after) ;;
  *) echo "error: action must be before or after" >&2; exit 2 ;;
esac
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SNAPSHOT_ROOT=${TMPDIR:-/tmp}/qwen36-mtp4-spec-decode
SNAPSHOT_DIR=$SNAPSHOT_ROOT/$ACTION
mkdir -p "$SNAPSHOT_DIR"
rm -f "$SNAPSHOT_DIR"/*.prom
PODS=$(kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" get pods \
  -l app=qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer-mtp4 -o name)
test -n "$PODS"
echo "==> Capturing the Qwen3.6 MTP4 $ACTION speculative-decoding counters"
while IFS= read -r pod; do
  kubectl --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" exec "$pod" \
    --container vllm -- sh -c "curl -fsS localhost:8000/metrics | grep 'vllm:spec_decode_'" \
    > "$SNAPSHOT_DIR/${pod#pod/}.prom"
done <<< "$PODS"
if [[ "$ACTION" == after ]]; then
  python3 "$SCRIPT_DIR/../../scripts/spec-decode-delta.py" \
    "$SNAPSHOT_ROOT/before" "$SNAPSHOT_ROOT/after"
fi
