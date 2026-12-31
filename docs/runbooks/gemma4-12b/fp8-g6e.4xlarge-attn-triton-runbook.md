# Gemma 4 12B FP8 with a BF16 KV cache on g6e.4xlarge, Triton attention

Serves a locally quantized ModelOpt FP8 build of [`google/gemma-4-12B-it`](https://huggingface.co/google/gemma-4-12B-it) with a BF16 KV cache and the attention backend pinned to `TRITON_ATTN`, using [`fp8-g6e.4xlarge-attn-triton.yaml`](../../../vllm-recipes/gemma4-12b/fp8-g6e.4xlarge-attn-triton.yaml). The server runs with `--language-model-only`, so it accepts text input only.

## Capacity sizing

The recipe runs at `--gpu-memory-utilization 0.90`. Read `KV capacity from` and `KV full-ctx seqs` in the result file's provenance block for the allocation in force.

FP8 weights are 12.13 GiB: 10.15 GiB of linear weights at one byte per parameter, plus 1.97 GiB that stays BF16 (the token embedding and the vision and audio projections). vLLM's hybrid cache splits the 40 sliding layers into five groups and puts the 8 full layers in a sixth, and each group allocates its own 4 MiB blocks. A sliding block holds 64 tokens at 8,192 bytes per token per layer, and a full block holds 256 tokens at 2,048 bytes, counting a key and a value at 2 bytes each. A `chat_terse` request of about 130 tokens therefore takes 16 blocks, 64 MiB, and an 8,192-token sequence takes 117 blocks, 468 MiB. The 0.90 budget is 39.96 GiB of the 44.4 GiB CUDA reports. With 16,384 batched tokens and the vision and audio encoders loaded, the weights, non-torch memory, the activation peak and CUDA graphs take about 18.58 GiB on the g7.2xlarge recipe; if they take the same here, they leave an estimated 5,473 blocks (21.38 GiB) for the KV cache. That pool holds about 342 `chat_terse` requests, just above the `MAX_NUM_SEQS=340` cap, and about 46 sequences at the full 8,192 tokens. `MAX_NUM_BATCHED_TOKENS=4096` and `--language-model-only` shrink the activation peak and skip the encoders, so the pool in force should be larger. vLLM does not reserve `max-num-seqs` times the context. The customer has not confirmed real lengths or peak concurrency.

| Property | Value | Source |
|---|---|---|
| **Parameters** | 11.95B | Model card |
| **Layers** | 48, of which 8 full attention and 40 sliding at window 1024 | `config.json`, `text_config.layer_types` |
| **KV heads, head dimension** | 8 sliding, 1 full; 256 sliding, 512 full attention | `config.json`, `num_key_value_heads`, `num_global_key_value_heads`, `head_dim`, `global_head_dim` |
| **Instance** | g6e.4xlarge, 1x L40S at 48 GB, sm_89 | 16 vCPU, 128 GiB host RAM, 600 GB NVMe |
| **Weight precision** | FP8 E4M3 per-channel, dynamic per-token input scales | `quantize.py`, `FP8_PER_CHANNEL_PER_TOKEN_CFG` |
| **KV cache precision** | BF16, the model dtype; the checkpoint has no KV-cache scales | `KV_CACHE_DTYPE=auto`, `DTYPE=bfloat16` |
| **Attention backend** | `TRITON_ATTN` | `--attention-backend`, from `ATTENTION_BACKEND` |
| **Modality** | Text only | `--language-model-only` |
| **Context length** | 8,192 | `MAX_MODEL_LEN` |
| **Max sequences** | 340 | `MAX_NUM_SEQS` |
| **Batched tokens per step** | 4,096 | `MAX_NUM_BATCHED_TOKENS` |
| **Memory fraction** | 0.90 | `GPU_MEM_UTIL` |

## Create a cluster

If you do not already have a cluster, choose one of the following options to create one:

- [Create an EKS cluster with **self-managed Karpenter** using `./scripts/create-cluster.sh`](../../../scripts/create-cluster.sh)
- [Create an EKS **Auto Mode** cluster using `./scripts/create-auto-mode-cluster.sh`](../../../scripts/create-auto-mode-cluster.sh)

## Quickstart

1. Set environment variables.
   ```bash
   export AWS_REGION=<your-cluster-region>
   export AWS_ACCOUNT_ID=<your-account-id>
   export EKS_CLUSTER_NAME=<your-cluster-name>
   export HUGGING_FACE_HUB_TOKEN=<your-hf-token>
   export NAMESPACE=vb-gemma4-12b-triton-g6e-4xlarge
   export INSTANCE_TYPE=g6e.4xlarge
   ```

2. Install the `eks-bench` CLI into a Python virtual environment.
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e '.[tokenizer]'
   ```

3. Configure the EKS context and namespace, install the NVIDIA device plugin, create the `hf-token` secret, and grant ECR push permissions. **Note:** If you created an EKS Auto Mode cluster, run `./scripts/install-prerequisites-auto-mode.sh` instead.
   ```bash
   ./scripts/install-prerequisites.sh
   ```

4. Provision a GPU node pool with NVMe RAID0 for the instance type. **Note:** If you created your cluster with EKS Auto Mode, run `./scripts/provision-auto-mode-capacity.sh "$INSTANCE_TYPE"` instead.
   ```bash
   ./scripts/provision-capacity.sh "$INSTANCE_TYPE"
   ```

5. Build the quantizer tool image in-cluster with kaniko, create the ECR repository, and push it. This step takes several minutes to complete. Alternatively, to build locally on x86 Docker, run `./scripts/push-image.sh`.
   ```bash
   ./scripts/push-image-kaniko.sh
   ```

## Throughput test

1. Deploy the inference server, whose init container quantizes Gemma 4 12B to FP8 on NVMe on first start, and confirm it serves the model.
   ```bash
   ./vllm-recipes/gemma4-12b/fp8-g6e.4xlarge-attn-triton-deploy.sh
   ```

2. Generate the accuracy gate (.JSON) that the benchmark checks against.
   ```bash
   eks-bench capture-reference \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service gemma4-12b-vllm-g6e-4xl-triton \
       --mode fingerprint \
       --model-tag gemma4-12b --config attn-triton \
       --model-id /models/quantized/gemma-4-12B-it-fp8_pc_pt \
       --out-dir docs/results
   ```

3. Dry-run the exact in-cluster benchmark.
   ```bash
   eks-bench measure \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service gemma4-12b-vllm-g6e-4xl-triton \
       --protocol corpus --profile chat_terse \
       --instance g6e.4xlarge --model-tag gemma4-12b \
       --config attn-triton --quant fp8 \
       --model-id /models/quantized/gemma-4-12B-it-fp8_pc_pt \
       --tokenizer google/gemma-4-12B-it \
       --out-dir docs/results \
       --reps 1 \
       --dry-run
   ```

4. Run the benchmark in-cluster. If needed, repeat per protocol, changing `--protocol` and `--profile`. Each rep takes about an hour, so use `--reps 1` to run faster. For CLI configurations, see [`docs/guides/REFERENCE.md`](../../guides/REFERENCE.md#measure-flags).
   ```bash
   eks-bench measure \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service gemma4-12b-vllm-g6e-4xl-triton \
       --protocol corpus --profile chat_terse \
       --instance g6e.4xlarge --model-tag gemma4-12b \
       --config attn-triton --quant fp8 \
       --model-id /models/quantized/gemma-4-12B-it-fp8_pc_pt \
       --tokenizer google/gemma-4-12B-it \
       --out-dir docs/results \
       --reps 1
   ```

## Latency test

Open-loop (Poisson arrivals) capacity: the request rate the server sustains within the SLA (TTFT p99 and TPOT p99 gates). Not comparable to the closed-loop `corpus` sweep in the throughput test. Requires the server from the throughput test to be running. Uses the `chat_terse` profile; read the achieved request-rate curve, not just the pass/fail line.

1. (Optional) Dry-run the open-loop latency test.
   ```bash
   ./vllm-recipes/gemma4-12b/fp8-g6e.4xlarge-attn-triton-server-qps.sh --dry-run
   ```

2. (Optional) Run the open-loop latency test.
   ```bash
   ./vllm-recipes/gemma4-12b/fp8-g6e.4xlarge-attn-triton-server-qps.sh
   ```

## Tear down

```bash
# If using self-managed Karpenter
kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" delete \
    -f vllm-recipes/gemma4-12b/fp8-g6e.4xlarge-attn-triton.yaml --ignore-not-found
kubectl --context "$EKS_CLUSTER_NAME" delete \
    nodepool/bench-g6e-4xlarge ec2nodeclass/bench-g6e-4xlarge --ignore-not-found

# If using EKS Auto Mode
kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" delete \
    -f vllm-recipes/gemma4-12b/fp8-g6e.4xlarge-attn-triton.yaml --ignore-not-found
kubectl --context "$EKS_CLUSTER_NAME" delete \
    nodepool/bench-g6e-4xlarge nodeclass/bench-g6e-4xlarge --ignore-not-found
```

Deleting the server leaves the node empty, and Karpenter scales it to zero.
