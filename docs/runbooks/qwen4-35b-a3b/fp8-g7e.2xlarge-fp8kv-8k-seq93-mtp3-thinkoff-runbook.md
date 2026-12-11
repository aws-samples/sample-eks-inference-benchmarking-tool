# Qwen4-35B-A3B FP8 with an FP8 KV cache on g7e.2xlarge, one batch replica, 93 sequences, MTP speculative decoding, thinking off

Serves [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) for batch-offline reply drafting, text plus one image per request, as one single-GPU replica behind one Service, using [`fp8-g7e.2xlarge-fp8kv-8k-seq93-mtp3-thinkoff.yaml`](../../../vllm-recipes/qwen4-35b-a3b/fp8-g7e.2xlarge-fp8kv-8k-seq93-mtp3-thinkoff.yaml). The replica runs a vLLM main-branch nightly (0.35.0rc1.dev597) with the Rust frontend on Qwen's published block-wise FP8 checkpoint. It admits 93 sequences, schedules up to 16,384 tokens per step, streams output every 10 tokens, and drafts 3 tokens per step with the checkpoint's MTP layer for speculative decoding. Instead of generating one token per pass, MTP guesses up to 3 upcoming tokens and checks them in the same pass, so a request needs fewer passes when the GPU has spare compute. The gain shrinks as concurrency climbs and the GPU runs out of spare compute. The MTP layer also reduces the KV cache, which is why this recipe admits 93 sequences instead of 256. 

## Capacity sizing

The recipe assigns one complete model to the instance's single 96 GiB GPU and admits 93 active sequences. The `rag_document` benchmark profile fits the 8,192-token context with about 4,300 input tokens plus 512 output. vLLM keeps the checkpoint's 20.5 GB n-gram embedding table in pinned host memory, so the GPU holds about 37 GiB of weights and the rest of the memory fraction goes to the KV pool. The deploy script fails unless vLLM reports `kv_cache_max_concurrency` of at least 93 at that context, so every admitted sequence can hold a full-context KV cache and recurrent state without preemption. With MTP enabled the pool holds fewer full-context sequences than the 256 of the recipe without MTP, so this recipe admits 93. Read `KV capacity from` and `KV full-ctx seqs` in the result file's provenance block for the allocation in force.

| Property | Value | Source |
|---|---|---|
| Checkpoint | `Qwen/Qwen4-35B-A3B-FP8` at `96ea0a8503cae69ab63ba4710bce595e50d2998e` | `MODEL_REPO`, `MODEL_REVISION` |
| Checkpoint storage | 60.1-60.3 billion bytes, 33 shards | staging and init-container checks |
| License | Apache-2.0, per the model card | model card |
| Weight precision | FP8 with 128x128 block scales and dynamic activation scales; BF16 embeddings, `lm_head` and vision tower | checkpoint `quantization_config` |
| Image | `vllm/vllm-openai:nightly-2ef14f90f01ff9db39141c957f6935e6480ea898@sha256:2b0f027f0f18b1fe2c3ac6347d15e07d097fce95f00d3d9303efe3a35f8b7a03` | `image` |
| Frontend | Rust HTTP and tokenization frontend | `VLLM_USE_RUST_FRONTEND`; deploy checks the `Launching Rust frontend:` log line |
| Instance | `g7e.2xlarge`, 1 NVIDIA RTX PRO 6000 Blackwell Server Edition GPU at 96 GiB, 8 vCPUs, 64 GiB host memory | `nodeSelector`, GPU limit |
| Serving layout | 1 replica, TP1 | `replicas`, `--tensor-parallel-size`, GPU limit |
| Host memory | 32 GiB request, 56 GiB limit | `resources` |
| N-gram embedding table | In host memory | deploy checks the model load is under 45 GiB |
| KV cache precision | FP8, including the sparse-attention indexer | `--kv-cache-dtype fp8`, `--attention-config` `indexer_kv_dtype`; deploy checks `cache_dtype="fp8"` |
| Context length | 8,192 | `--max-model-len` |
| Max sequences | 93 | `--max-num-seqs`; deploy checks `kv_cache_max_concurrency` is at least 93 |
| Decode CUDA graphs | Up to 93 requests | `--compilation-config` `max_decode_cudagraph_capture_requests`; deploy checks the engine config reports 93 |
| Batched tokens per step | 16,384 | `--max-num-batched-tokens`; deploy checks the chunked-prefill log line |
| Stream interval | 10 tokens | `--stream-interval`; deploy checks the Rust frontend launch line reports 10 |
| Memory fraction | 0.95 | `--gpu-memory-utilization`; deploy checks `gpu_memory_utilization="0.95"` |
| Images | 1 per request, at most 192 image tokens | `--limit-mm-per-prompt`, `--mm-processor-kwargs`; deploy checks one 512x384 image request adds 180-200 prompt tokens |
| Speculative decoding | MTP, 3 tokens, indices shared across MTP iterations | `--speculative-config` `index_share_for_mtp_iteration`; deploy checks the parsed config and spec_decode acceptance |
| Thinking | Disabled | `--default-chat-template-kwargs`; deploy checks the reply has no reasoning text and no `<think>` tag |
| Prefix caching | Disabled | `--no-enable-prefix-caching`; deploy checks `enable_prefix_caching="False"` |

## Create a cluster

If you do not already have a cluster, choose one of the following options to create one:

- [Create an EKS cluster with **self-managed Karpenter** using `./scripts/create-cluster.sh`](../../../scripts/create-cluster.sh)
- [Create an EKS **Auto Mode** cluster using `./scripts/create-auto-mode-cluster.sh`](../../../scripts/create-auto-mode-cluster.sh)

## Before you begin

- [Create a g7e.2xlarge On-Demand Capacity Reservation or Capacity Block](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/capacity-reservations-create.html)
- [Request an On-Demand G and VT quota of at least 8 vCPUs](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-resource-limits.html)

## Quickstart

1. Set environment variables.

   ```bash
   export AWS_REGION=<your-cluster-region>
   export EKS_CLUSTER_NAME=<your-cluster-name>
   export HUGGING_FACE_HUB_TOKEN=<your-hf-token>
   export NAMESPACE=qwen4-35b-a3b-fp8-g7e-2xl-thinkoff
   export INSTANCE_TYPE=g7e.2xlarge
   export RESERVATION_ID=<your-capacity-reservation-id>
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

4. Install the Pod Identity Agent and grant the `qwen4-35b-a3b-bench` ServiceAccount S3 access. **Note:** EKS Auto Mode already includes the Pod Identity Agent, so on an Auto Mode cluster this script only creates the IAM role, S3 grant and ServiceAccount association.

   ```bash
   ./scripts/setup-pod-identity.sh qwen4-35b-a3b-bench
   ```

5. Copy the published checkpoint from Hugging Face to your S3 bucket.
   ```bash
   ./model-jobs/qwen4-35b-a3b/fp8-model-download.sh
   ```

6. Provision a Capacity Block GPU node pool with NVMe RAID0 for the instance type. **Note:** If you created your cluster with EKS Auto Mode, run `./scripts/provision-auto-mode-capacity-block.sh "$INSTANCE_TYPE" "$RESERVATION_ID"` instead.

   ```bash
   ./scripts/provision-capacity-block.sh "$INSTANCE_TYPE" "$RESERVATION_ID"
   ```

## Throughput test

1. Deploy the inference server and confirm it serves the model.

   ```bash
   ./vllm-recipes/qwen4-35b-a3b/fp8-g7e.2xlarge-fp8kv-8k-seq93-mtp3-thinkoff-deploy.sh
   ```

2. Generate the accuracy gate (.JSON) that the benchmark checks against.

   ```bash
   eks-bench capture-reference \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service qwen4-vllm-g7e-2xl-fp8-8k-thinkoff \
       --mode fingerprint \
       --model-tag qwen4-35b-a3b --config fp8-fp8kv-8k-seq93-mtp3-thinkoff \
       --model-id qwen4-35b-a3b \
       --thinking off \
       --out-dir docs/results
   ```

3. Dry-run the exact in-cluster benchmark.

   ```bash
   eks-bench measure \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service qwen4-vllm-g7e-2xl-fp8-8k-thinkoff \
       --protocol corpus --profile rag_document \
       --instance g7e.2xlarge --model-tag qwen4-35b-a3b \
       --config fp8-fp8kv-8k-seq93-mtp3-thinkoff --quant fp8 \
       --model-id qwen4-35b-a3b \
       --tokenizer Qwen/Qwen4-35B-A3B-FP8 \
       --out-dir docs/results \
       --no-latency \
       --reps 1 \
       --dry-run
   ```

4. Run the benchmark in-cluster. If needed, repeat per protocol, changing `--protocol` and `--profile`. For CLI configurations, see [`docs/guides/REFERENCE.md`](../../guides/REFERENCE.md#measure-flags).

   ```bash
   eks-bench measure \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service qwen4-vllm-g7e-2xl-fp8-8k-thinkoff \
       --protocol corpus --profile rag_document \
       --instance g7e.2xlarge --model-tag qwen4-35b-a3b \
       --config fp8-fp8kv-8k-seq93-mtp3-thinkoff --quant fp8 \
       --model-id qwen4-35b-a3b \
       --tokenizer Qwen/Qwen4-35B-A3B-FP8 \
       --out-dir docs/results \
       --no-latency \
       --reps 1
   ```

## Latency test

Open-loop (Poisson arrivals) capacity: the request rate one replica sustains at 0.5, 1, 1.5, 2 and 3 requests per second. The TTFT p99 target of 4,000 ms and TPOT p99 target of 50 ms approximate a 30-second end-to-end bound for 512 output tokens. The tool reports `e2e_p50_ms` and `e2e_p99_ms` per level but does not gate on them, so read the highest level whose `e2e_p99_ms` is at or under 30,000. Not comparable to the closed-loop `corpus` sweep in the throughput test. Requires the server from the throughput test to be running.

1. (Optional) Dry-run the open-loop latency test.

   ```bash
   ./vllm-recipes/qwen4-35b-a3b/fp8-g7e.2xlarge-fp8kv-8k-seq93-mtp3-thinkoff-server-qps.sh --dry-run
   ```

2. (Optional) Run the open-loop latency test.

   ```bash
   ./vllm-recipes/qwen4-35b-a3b/fp8-g7e.2xlarge-fp8kv-8k-seq93-mtp3-thinkoff-server-qps.sh
   ```

## Tear down

```bash
# If using self-managed Karpenter
kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" delete \
    -f vllm-recipes/qwen4-35b-a3b/fp8-g7e.2xlarge-fp8kv-8k-seq93-mtp3-thinkoff.yaml --ignore-not-found
kubectl --context "$EKS_CLUSTER_NAME" delete \
    nodepool/bench-cb-g7e-2xlarge ec2nodeclass/bench-cb-g7e-2xlarge --ignore-not-found

# If using EKS Auto Mode
kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" delete \
    -f vllm-recipes/qwen4-35b-a3b/fp8-g7e.2xlarge-fp8kv-8k-seq93-mtp3-thinkoff.yaml --ignore-not-found
kubectl --context "$EKS_CLUSTER_NAME" delete \
    nodepool/bench-cb-g7e-2xlarge nodeclass/bench-cb-g7e-2xlarge --ignore-not-found
```

Deleting the server leaves the node empty, and Karpenter scales it to zero. The checkpoint in S3 survives, so a later run skips weights staging in previous steps.
