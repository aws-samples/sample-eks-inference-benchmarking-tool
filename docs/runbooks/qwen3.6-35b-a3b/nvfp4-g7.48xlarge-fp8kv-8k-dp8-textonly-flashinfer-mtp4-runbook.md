# Qwen3.6-35B-A3B NVFP4 with MTP4 on g7.48xlarge, eight text-only replicas

Serves [`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4) as eight independent single-GPU replicas behind one Service using [`nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-flashinfer-mtp4.yaml`](../../../vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-flashinfer-mtp4.yaml).

## Capacity sizing

The recipe assigns one complete model to each 32 GiB GPU and admits eight active sequences per replica. Sixty evenly routed requests require 7.5 active sequences per GPU. MTP proposes four tokens with the checkpoint's native prediction layer. Its draft pass and speculative buffers can reduce available memory, so this arm must independently prove eight-sequence fit and report its live KV pool.

| Property | Value | Source |
|---|---|---|
| Checkpoint | `nvidia/Qwen3.6-35B-A3B-NVFP4` at `1355db6a052410cfd62085d94b58866fd0f2c3c5` | `MODEL_REPO`, `MODEL_REVISION` |
| Checkpoint storage | 23-24 billion bytes, 3 shards | staging and init-container checks |
| Instance | `g7.48xlarge`, 8 GPUs at 32 GiB | `nodeSelector`, `replicas`, GPU limit |
| Serving layout | 8 replicas, TP1, one GPU each | `replicas`, `--tensor-parallel-size`, GPU limit |
| Speculative decoding | Native MTP, 4 proposed tokens | `--speculative-config` |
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
   ./vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-flashinfer-mtp4-deploy.sh
   ```

2. Generate the accuracy gate (.JSON) that the benchmark checks against.
   ```bash
   eks-bench capture-reference \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer-mtp4 \
       --mode fingerprint \
       --model-tag qwen3.6-35b-a3b --config nvfp4-fp8kv-8k-dp8-textonly-flashinfer-mtp4 \
       --model-id qwen3.6-35b-a3b \
       --out-dir docs/results
   ```

3. Dry-run the exact in-cluster benchmark.
   ```bash
   eks-bench measure \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer-mtp4 \
       --protocol corpus --profile education_unit_deep_dive2500_2500 \
       --instance g7.48xlarge --model-tag qwen3.6-35b-a3b \
       --config nvfp4-fp8kv-8k-dp8-textonly-flashinfer-mtp4 --quant nvfp4 \
       --model-id qwen3.6-35b-a3b \
       --tokenizer nvidia/Qwen3.6-35B-A3B-NVFP4 \
       --pod "$(kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" get pods \
           -l app=qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer-mtp4 -o jsonpath='{.items[0].metadata.name}')" \
       --out-dir docs/results \
       --reps 1 \
       --dry-run
   ```

4. Run the benchmark in-cluster. If needed, repeat per protocol, changing `--protocol` and `--profile`. For CLI configurations, see [`docs/guides/REFERENCE.md`](../../guides/REFERENCE.md#measure-flags).
   ```bash
   ./vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-flashinfer-mtp4-spec-decode-delta.sh before
   eks-bench measure \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer-mtp4 \
       --protocol corpus --profile education_unit_deep_dive2500_2500 \
       --instance g7.48xlarge --model-tag qwen3.6-35b-a3b \
       --config nvfp4-fp8kv-8k-dp8-textonly-flashinfer-mtp4 --quant nvfp4 \
       --model-id qwen3.6-35b-a3b \
       --tokenizer nvidia/Qwen3.6-35B-A3B-NVFP4 \
       --pod "$(kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" get pods \
           -l app=qwen36-vllm-g7-nvfp4-fp8kv-8k-dp8-flashinfer-mtp4 -o jsonpath='{.items[0].metadata.name}')" \
       --out-dir docs/results \
       --reps 1
   ./vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-flashinfer-mtp4-spec-decode-delta.sh after
   ```

## Latency test

1. (Optional) Dry-run the open-loop latency test.
   ```bash
   ./vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-flashinfer-mtp4-server-qps.sh --dry-run
   ```

2. (Optional) Run the open-loop latency test.
   ```bash
   ./vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-flashinfer-mtp4-server-qps.sh
   ```

## Tear down

```bash
kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" delete \
    -f vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-flashinfer-mtp4.yaml --ignore-not-found
kubectl --context "$EKS_CLUSTER_NAME" delete \
    nodepool/bench-g7-48xlarge ec2nodeclass/bench-g7-48xlarge --ignore-not-found
```

## Settings

- The deploy script records the live KV-cache allocation and checks FlashInfer, XQA decode on SM120, a successful local prefill-and-decode request, and active MTP metrics before measurement.
- Keep `--attention-backend flashinfer` and `--attention-config '{"use_trtllm_attention":true}'`; the runtime must report `decode_backend=xqa` and `arch=sm120`.
- Use this text-only, thinking-disabled configuration only after confirming production sends no image or video input and does not require thinking.
- Profile A, `education_outline500_1500`, is the production yearly-outline call with a 500-token input target and 1,500-token output cap.
- Profile B, `education_unit_deep_dive2500_2500`, is the primary production chained unit expansion with a 2,500-token input target and 2,500-token output cap.
- Profile C, `education_year_plan1000_4000`, is the optional one-shot yearly-plan stress workload with a 1,000-token input target and 4,000-token output cap.
- The open-loop Profile B test uses static 500 ms TTFT, 50 ms TPOT, and `1,2,3,4,5,6,8,16` QPS targets, and reports end-to-end latency.
- The benchmark and open-loop helper record one explicit serving pod for DP8 provenance.
- The MTP4 delta helper snapshots every replica before and after the measured run, rejects missing or reset counters, and reports accepted and drafted token deltas plus acceptance.
- Prove traffic balance from per-pod request and token counters at peak load; a Kubernetes Service balances TCP connections rather than request cost.
- Tear down the deployment and Karpenter resources immediately after measurement.
