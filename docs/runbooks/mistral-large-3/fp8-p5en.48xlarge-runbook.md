# Mistral Large 3 FP8 on p5en.48xlarge, tensor parallel 8, FlashAttention MLA

Serves the published FP8 checkpoint of [`mistralai/Mistral-Large-3-675B-Instruct-2512`](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512) as one copy split across all eight H200 GPUs of a p5en.48xlarge, using [`fp8-p5en.48xlarge.yaml`](../../../vllm-recipes/mistral-large-3/fp8-p5en.48xlarge.yaml).

## Capacity sizing

Mistral Large 3 is a mixture-of-experts model with multi-head latent attention (MLA). Every expert stays resident, so the ~635 GiB FP8 checkpoint needs the whole node: about 79 GiB of weights on each 141 GB H200. MLA caches one 576-element latent per token per layer instead of full keys and values, which is 1,152 bytes at 16 bits, or about 68.6 KiB per token across 61 layers. Under tensor parallelism every GPU holds the full latent cache. At a 0.90 memory fraction that leaves roughly 34 GiB per GPU, room for about 520,000 tokens, or about 15 full 32,768-token sequences. Read `GPU KV cache size` in the server log for the allocation in force.

`chat_typical` sends about 1,245 wire input tokens and asks for up to 1,024 output tokens, so a request occupies about 2,300 tokens. About 225 such requests fit at once, just under the 256-sequence cap, so KV memory and the cap bound the batch together for this workload.

| Property | Value | Source |
|---|---|---|
| **Parameters** | 675B total, ~41B active per token; 128 routed experts, 4 active, 1 shared; first 3 layers dense | `params.json`, `moe` |
| **Layers** | 61 | `params.json`, `n_layers` |
| **MLA latent per token per layer** | 512 + 64 = 576 elements | `params.json`, `kv_lora_rank` + `qk_rope_head_dim` |
| **KV cache per token, 16-bit** | ~68.6 KiB, replicated on every GPU | `576 x 2 bytes x 61 layers` |
| **Checkpoint size, FP8** | ~635 GiB, 272 `consolidated-*.safetensors` shards | `fetch-weights` init container checks |
| **Instance** | p5en.48xlarge, 8x H200 at 141 GB, sm_90, NVLink | `nvidia.com/gpu: "8"` |
| **Tensor parallel size** | 8 | `--tensor-parallel-size 8` |
| **Weight precision** | FP8, compressed-tensors export, block-scaled | `params.json` `quantization_config`; no `--quantization` flag |
| **KV cache precision** | 16-bit | `KV_CACHE_DTYPE` |
| **Attention backend** | `FLASH_ATTN_MLA` | `ATTENTION_BACKEND` |
| **Context length** | 32,768 | `MAX_MODEL_LEN` |
| **Max sequences** | 256 | `MAX_NUM_SEQS` |
| **Max batched tokens** | 32,768 | `MAX_NUM_BATCHED_TOKENS` |
| **Memory fraction** | 0.90 | `GPU_MEM_UTIL` |
| **Stream interval** | 10 tokens | `STREAM_INTERVAL` |

## Create a cluster

If you do not already have a cluster, choose one of the following options to create one:

- [Create an EKS cluster with **self-managed Karpenter** using `./scripts/create-cluster.sh`](../../../scripts/create-cluster.sh)
- [Create an EKS **Auto Mode** cluster using `./scripts/create-auto-mode-cluster.sh`](../../../scripts/create-auto-mode-cluster.sh)

## Quickstart

1. Set environment variables.
   ```bash
   export AWS_REGION=<your-cluster-region>
   export EKS_CLUSTER_NAME=<your-cluster-name>
   export HUGGING_FACE_HUB_TOKEN=<your-hf-token>
   export NAMESPACE=vb-mistral-large-3-fp8-p5en-48xlarge
   export INSTANCE_TYPE=p5en.48xlarge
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

5. Install the Pod Identity Agent and grant the `mistral-large-3-bench` ServiceAccount S3 access. **Note:** EKS Auto Mode already includes the Pod Identity Agent, so on an Auto Mode cluster this script only creates the IAM role, S3 grant and ServiceAccount association.
   ```bash
   ./scripts/setup-pod-identity.sh mistral-large-3-bench
   ```

6. Copy the published checkpoint from Hugging Face to your S3 bucket.
   ```bash
   ./model-jobs/mistral-large-3/fp8-model-download.sh
   ```

## Throughput test

1. Deploy the inference server and confirm it serves the model.
   ```bash
   ./vllm-recipes/mistral-large-3/fp8-p5en.48xlarge-deploy.sh
   ```

2. Warm up the server with one unrecorded benchmark run, saved outside `docs/results`.
   ```bash
   eks-bench measure \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service mistral-large-3-vllm-p5en \
       --protocol corpus --profile chat_typical \
       --instance p5en.48xlarge --model-tag mistral-large-3 \
       --config fp8 --quant fp8 \
       --model-id mistral-large-3 \
       --tokenizer mistralai/Mistral-Large-3-675B-Instruct-2512 \
       --skip-accuracy --no-latency --no-provenance \
       --out-dir /tmp/mistral-large-3-warmup \
       --reps 1
   ```

3. Generate the accuracy gate (.JSON) that the benchmark checks against.
   ```bash
   eks-bench capture-reference \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service mistral-large-3-vllm-p5en \
       --mode fingerprint \
       --model-tag mistral-large-3 --config fp8 \
       --model-id mistral-large-3 \
       --out-dir docs/results
   ```

4. Dry-run the exact in-cluster benchmark.
   ```bash
   eks-bench measure \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service mistral-large-3-vllm-p5en \
       --protocol corpus --profile chat_typical \
       --instance p5en.48xlarge --model-tag mistral-large-3 \
       --config fp8 --quant fp8 \
       --model-id mistral-large-3 \
       --tokenizer mistralai/Mistral-Large-3-675B-Instruct-2512 \
       --out-dir docs/results \
       --reps 1 \
       --dry-run
   ```

5. Run the benchmark in-cluster. If needed, repeat per protocol, changing `--protocol` and `--profile`. Each rep takes about an hour, so use `--reps 1` to run faster. For CLI configurations, see [`docs/guides/REFERENCE.md`](../../guides/REFERENCE.md#measure-flags).
   ```bash
   eks-bench measure \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service mistral-large-3-vllm-p5en \
       --protocol corpus --profile chat_typical \
       --instance p5en.48xlarge --model-tag mistral-large-3 \
       --config fp8 --quant fp8 \
       --model-id mistral-large-3 \
       --tokenizer mistralai/Mistral-Large-3-675B-Instruct-2512 \
       --out-dir docs/results \
       --reps 1
   ```

## Latency test

Open-loop (Poisson arrivals) capacity: the request rate the server sustains within the SLA (TTFT p99 and TPOT p99 gates). Not comparable to the closed-loop `corpus` sweep in the throughput test. Requires the server from the throughput test to be running. Uses the `chat_typical` profile; read the achieved request-rate curve, not just the pass/fail line.

1. (Optional) Dry-run the open-loop latency test.
   ```bash
   ./vllm-recipes/mistral-large-3/fp8-p5en.48xlarge-server-qps.sh --dry-run
   ```

2. (Optional) Run the open-loop latency test.
   ```bash
   ./vllm-recipes/mistral-large-3/fp8-p5en.48xlarge-server-qps.sh
   ```

## Tear down

```bash
# If using self-managed Karpenter
kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" delete \
    -f vllm-recipes/mistral-large-3/fp8-p5en.48xlarge.yaml --ignore-not-found
kubectl --context "$EKS_CLUSTER_NAME" delete \
    nodepool/bench-p5en-48xlarge ec2nodeclass/bench-p5en-48xlarge --ignore-not-found

# If using EKS Auto Mode
kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" delete \
    -f vllm-recipes/mistral-large-3/fp8-p5en.48xlarge.yaml --ignore-not-found
kubectl --context "$EKS_CLUSTER_NAME" delete \
    nodepool/bench-p5en-48xlarge nodeclass/bench-p5en-48xlarge --ignore-not-found
```

Deleting the server leaves the node empty, and Karpenter scales it to zero. The checkpoint in S3 survives, so a later run skips weights staging in previous steps.
