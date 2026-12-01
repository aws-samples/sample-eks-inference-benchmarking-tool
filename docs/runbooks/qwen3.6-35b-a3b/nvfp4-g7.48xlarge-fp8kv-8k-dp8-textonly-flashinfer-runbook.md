# Qwen3.6-35B-A3B NVFP4 with an FP8 KV cache on g7.48xlarge, eight text-only replicas

Serves [`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4) as eight independent single-GPU replicas behind one Service using [`nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-flashinfer.yaml`](../../../vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-flashinfer.yaml).

## Capacity sizing

The recipe assigns one complete model to each 32 GiB GPU and admits eight active sequences per replica. Sixty evenly routed requests require 7.5 active sequences per GPU. The checkpoint, full-attention FP8 KV cache, and lower-bound recurrent state estimate use about 22.94 GiB per GPU at eight full-context sequences. Runtime recurrent state, CUDA graphs, activations, and allocator overhead remain unmeasured.

| Property | Value | Source |
|---|---|---|
| Checkpoint | `nvidia/Qwen3.6-35B-A3B-NVFP4` at `1355db6a052410cfd62085d94b58866fd0f2c3c5` | `MODEL_REPO`, `MODEL_REVISION` |
| Checkpoint storage | 23-24 billion bytes, 3 shards | staging and init-container checks |
| Instance | `g7.48xlarge`, 8 GPUs at 32 GiB | `nodeSelector`, `replicas`, GPU limit |
| Serving layout | 8 replicas, TP1, one GPU each | `replicas`, `--tensor-parallel-size`, GPU limit |
| Weight precision | ModelOpt NVFP4 | `--quantization modelopt_fp4` |
| KV cache precision | FP8 | `--kv-cache-dtype fp8` |
| Attention | FlashInfer with XQA decode on SM120 and a successful local prefill-and-decode request | `--attention-backend`, `--attention-config`; deploy checks `decode_backend=xqa`, `arch=sm120`, and `/v1/chat/completions` |
| Context length | 8,192 | `--max-model-len` |
| Max sequences | 8 per replica | `--max-num-seqs` |
| Memory fraction | 0.85 | `--gpu-memory-utilization` |
| Thinking | Disabled | `--default-chat-template-kwargs` |
| Prefix caching | Disabled | `--no-enable-prefix-caching` |

## Before you begin

- [Create an EKS cluster with Karpenter using `./scripts/create-cluster.sh`](../../../scripts/create-cluster.sh)

## Quickstart

1. Set environment variables.
   ```bash
   export AWS_REGION=<your-cluster-region>
   export EKS_CLUSTER_NAME=<your-cluster-name>
   export HUGGING_FACE_HUB_TOKEN=<your-hf-token>
   export NAMESPACE=<your-namespace>
   export INSTANCE_TYPE=g7.48xlarge
   ```

2. Install the `eks-bench` CLI into a Python virtual environment.
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e '.[tokenizer]'
   ```

3. Configure the EKS context and namespace, install the NVIDIA device plugin, create the `hf-token` secret, and grant ECR push permissions.
   ```bash
   ./scripts/install-prerequisites.sh
   ```

4. Install the Pod Identity Agent and grant the `qwen3-6-35b-a3b-bench` ServiceAccount S3 access.
   ```bash
   ./scripts/setup-pod-identity.sh qwen3-6-35b-a3b-bench
   ```

5. Copy the published checkpoint from Hugging Face to your S3 bucket.
   ```bash
   ./model-jobs/qwen3.6-35b-a3b/nvfp4-model-download.sh
   ```

6. Provision a GPU node pool with NVMe RAID0 for the instance type.
   ```bash
   ./scripts/provision-capacity.sh "$INSTANCE_TYPE"
   ```

## Throughput test

1. Deploy eight vLLM inference server replicas and confirm they serve the model.
   ```bash
   ./vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-flashinfer-deploy.sh
   ```

2. Confirm `/models` is on the NVMe RAID0 array, not the EBS root volume.
   ```bash
   POD=$(kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" get pods \
       -l app=qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer \
       -o jsonpath='{.items[0].metadata.name}')
   kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" exec "$POD" -c vllm -- df -h /models
   ```

3. Confirm the KV cache is FP8 and record the KV pool size.
   ```bash
   kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" exec "$POD" -c vllm -- \
       sh -c "curl -fsS localhost:8000/metrics | grep 'vllm:cache_config_info'"
   ```

4. Generate the accuracy gate (.JSON) that the benchmark checks against.
   ```bash
   eks-bench capture-reference \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer \
       --mode fingerprint \
       --model-tag qwen3.6-35b-a3b --config nvfp4-fp8kv-8k-dp8-textonly-flashinfer \
       --model-id qwen3.6-35b-a3b \
       --out-dir docs/results
   ```

5. Dry-run the exact in-cluster benchmark.
   ```bash
   for PROFILE in education_outline500_1500 education_unit_deep_dive2500_2500 education_year_plan1000_4000; do
     eks-bench measure \
         --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
         --service qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer \
         --protocol corpus --profile "$PROFILE" \
         --instance g7.48xlarge --model-tag qwen3.6-35b-a3b \
         --config nvfp4-fp8kv-8k-dp8-textonly-flashinfer --quant nvfp4 \
         --model-id qwen3.6-35b-a3b \
         --tokenizer nvidia/Qwen3.6-35B-A3B-NVFP4 \
         --pod "$POD" --out-dir docs/results --reps 1 --dry-run
   done
   ```

6. Run the benchmark in-cluster. If needed, repeat per protocol, changing `--protocol` and `--profile`. For CLI configurations, see [`docs/guides/REFERENCE.md`](../../guides/REFERENCE.md#measure-flags).
   ```bash
   for PROFILE in education_outline500_1500 education_unit_deep_dive2500_2500 education_year_plan1000_4000; do
     eks-bench measure \
         --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
         --service qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer \
         --protocol corpus --profile "$PROFILE" \
         --instance g7.48xlarge --model-tag qwen3.6-35b-a3b \
         --config nvfp4-fp8kv-8k-dp8-textonly-flashinfer --quant nvfp4 \
         --model-id qwen3.6-35b-a3b \
         --tokenizer nvidia/Qwen3.6-35B-A3B-NVFP4 \
         --pod "$POD" --out-dir docs/results --reps 1
   done
   ```

## Latency test

1. (Optional) Dry-run the open-loop latency test.
   ```bash
   for PROFILE in education_outline500_1500 education_unit_deep_dive2500_2500 education_year_plan1000_4000; do
     ./vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-flashinfer-server-qps.sh \
         "$PROFILE" "$POD" --dry-run
   done
   ```

2. (Optional) Run the open-loop latency test.
   ```bash
   for PROFILE in education_outline500_1500 education_unit_deep_dive2500_2500 education_year_plan1000_4000; do
     ./vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-flashinfer-server-qps.sh \
         "$PROFILE" "$POD"
   done
   ```

## Tear down

```bash
kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" delete \
    -f vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-flashinfer.yaml --ignore-not-found
kubectl --context "$EKS_CLUSTER_NAME" delete \
    nodepool/bench-g7-48xlarge ec2nodeclass/bench-g7-48xlarge --ignore-not-found
```

## Settings

- The deploy script checks the pinned image for FlashInfer, XQA decode on SM120, and a successful local prefill-and-decode request before measurement.
- Keep `--attention-backend flashinfer` and `--attention-config '{"use_trtllm_attention":true}'`; the runtime must report `decode_backend=xqa` and `arch=sm120`.
- Use this text-only, thinking-disabled configuration only after confirming production sends no image or video input and does not require thinking.
- Profiles A and B represent the chained production flow; Profile C is a separately reported one-shot stress workload.
- The open-loop harness gates TTFT and TPOT and reports end-to-end latency.
- Prove traffic balance from per-pod request and token counters at peak load; a Kubernetes Service balances TCP connections rather than request cost.
- Capture speculation counters only in the MTP4 runbook and calculate acceptance from counter deltas.
- Tear down the deployment and Karpenter resources immediately after measurement.
