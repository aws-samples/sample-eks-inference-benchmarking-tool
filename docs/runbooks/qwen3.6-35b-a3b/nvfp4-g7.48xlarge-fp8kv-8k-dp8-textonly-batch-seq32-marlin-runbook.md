# Qwen3.6-35B-A3B NVFP4 with an FP8 KV cache on g7.48xlarge, eight text-only batch replicas, Marlin MoE

Serves [`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4) for batch-offline curriculum generation and tool calls as eight independent single-GPU replicas behind one Service, using [`nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-batch-seq32-marlin.yaml`](../../../vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-batch-seq32-marlin.yaml). Each replica runs vLLM 0.34 with the Marlin W4A16 MoE backend.

## Capacity sizing

The recipe assigns one complete model to each 32 GiB GPU and admits 32 active sequences per replica, 256 across the node. Every call in the chained workflow fits the 8,192-token context. The deploy script fails unless vLLM reports `kv_cache_max_concurrency` of at least 32 at that context, so every admitted sequence can hold a full-context KV cache without preemption. Read `KV capacity from` and `KV full-ctx seqs` in the result file's provenance block for the allocation in force.

| Property | Value | Source |
|---|---|---|
| Checkpoint | `nvidia/Qwen3.6-35B-A3B-NVFP4` at `1355db6a052410cfd62085d94b58866fd0f2c3c5` | `MODEL_REPO`, `MODEL_REVISION` |
| Checkpoint storage | 23-24 billion bytes, 3 shards | staging and init-container checks |
| Expert precision | NVFP4 weights with 16-bit activations (`W4A16_NVFP4`) | checkpoint `hf_quant_config.json` |
| Image | `vllm/vllm-openai:v0.34.0`, pinned by digest | `image` |
| Instance | `g7.48xlarge`, 8 GPUs at 32 GiB | `nodeSelector`, `replicas`, GPU limit |
| Serving layout | 8 replicas, TP1, one GPU each | `replicas`, `--tensor-parallel-size`, GPU limit |
| Weight precision | ModelOpt NVFP4 | `--quantization modelopt_fp4` |
| MoE backend | Marlin | `--moe-backend marlin`; deploy checks `Using MARLIN NvFp4 MoE backend` |
| KV cache precision | FP8 | `--kv-cache-dtype fp8`; deploy checks `cache_dtype="fp8"` |
| Attention | FlashInfer with XQA decode on SM120 | `--attention-backend`, `--attention-config`; deploy checks `decode_backend=xqa` and `arch=sm120` |
| Context length | 8,192 | `--max-model-len` |
| Max sequences | 32 per replica | `--max-num-seqs`, `--max-cudagraph-capture-size` |
| Memory fraction | 0.90 | `--gpu-memory-utilization` |
| Tool calling | `qwen3_coder` parser | `--enable-auto-tool-choice`, `--tool-call-parser` |
| Thinking | Disabled | `--default-chat-template-kwargs` |
| Prefix caching | Disabled | `--no-enable-prefix-caching`; deploy checks `enable_prefix_caching="False"` |

## Before you begin

- [Create an EKS cluster with Karpenter using `./scripts/create-cluster.sh`](../../../scripts/create-cluster.sh)

## Quickstart

1. Set environment variables.
   ```bash
   export AWS_REGION=<your-cluster-region>
   export EKS_CLUSTER_NAME=<your-cluster-name>
   export HUGGING_FACE_HUB_TOKEN=<your-hf-token>
   export NAMESPACE=vb-qwen36-nvfp4-g7-48xl-batch-marlin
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
   ./vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-batch-seq32-marlin-deploy.sh
   ```

2. Generate the accuracy gate (.JSON) that the benchmark checks against.
   ```bash
   eks-bench capture-reference \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service qwen36-vllm-g7-nvfp4-8k-dp8-batch-seq32-marlin \
       --mode fingerprint \
       --model-tag qwen3.6-35b-a3b --config nvfp4-fp8kv-8k-dp8-textonly-batch-seq32-marlin \
       --model-id qwen3.6-35b-a3b \
       --out-dir docs/results
   ```

3. Dry-run the exact in-cluster benchmark.
   ```bash
   eks-bench measure \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service qwen36-vllm-g7-nvfp4-8k-dp8-batch-seq32-marlin \
       --protocol corpus --profile education_unit_deep_dive2500_2500 \
       --instance g7.48xlarge --model-tag qwen3.6-35b-a3b \
       --config nvfp4-fp8kv-8k-dp8-textonly-batch-seq32-marlin --quant nvfp4 \
       --model-id qwen3.6-35b-a3b \
       --tokenizer nvidia/Qwen3.6-35B-A3B-NVFP4 \
       --pod "$(kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" get pods \
           -l app=qwen36-vllm-g7-nvfp4-8k-dp8-batch-seq32-marlin -o jsonpath='{.items[0].metadata.name}')" \
       --out-dir docs/results \
       --no-latency \
       --reps 1 \
       --pod-accounting \
       --dry-run
   ```

4. Run the benchmark in-cluster. If needed, repeat per protocol, changing `--protocol` and `--profile`. For CLI configurations, see [`docs/guides/REFERENCE.md`](../../guides/REFERENCE.md#measure-flags).
   ```bash
   eks-bench measure \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service qwen36-vllm-g7-nvfp4-8k-dp8-batch-seq32-marlin \
       --protocol corpus --profile education_unit_deep_dive2500_2500 \
       --instance g7.48xlarge --model-tag qwen3.6-35b-a3b \
       --config nvfp4-fp8kv-8k-dp8-textonly-batch-seq32-marlin --quant nvfp4 \
       --model-id qwen3.6-35b-a3b \
       --tokenizer nvidia/Qwen3.6-35B-A3B-NVFP4 \
       --pod "$(kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" get pods \
           -l app=qwen36-vllm-g7-nvfp4-8k-dp8-batch-seq32-marlin -o jsonpath='{.items[0].metadata.name}')" \
       --out-dir docs/results \
       --no-latency \
       --reps 1 \
       --pod-accounting
   ```

5. (Optional) Dry-run the benchmark with connections spread evenly across the eight replicas.
   ```bash
   eks-bench measure \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service qwen36-vllm-g7-nvfp4-8k-dp8-batch-seq32-marlin \
       --protocol corpus --profile education_unit_deep_dive2500_2500 \
       --instance g7.48xlarge --model-tag qwen3.6-35b-a3b \
       --config nvfp4-fp8kv-8k-dp8-textonly-batch-seq32-marlin --quant nvfp4 \
       --model-id qwen3.6-35b-a3b \
       --tokenizer nvidia/Qwen3.6-35B-A3B-NVFP4 \
       --pod "$(kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" get pods \
           -l app=qwen36-vllm-g7-nvfp4-8k-dp8-batch-seq32-marlin -o jsonpath='{.items[0].metadata.name}')" \
       --out-dir docs/results \
       --no-latency \
       --reps 1 \
       --spread-pods \
       --dry-run
   ```

6. (Optional) Run the benchmark with connections spread evenly across the eight replicas.
   ```bash
   eks-bench measure \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service qwen36-vllm-g7-nvfp4-8k-dp8-batch-seq32-marlin \
       --protocol corpus --profile education_unit_deep_dive2500_2500 \
       --instance g7.48xlarge --model-tag qwen3.6-35b-a3b \
       --config nvfp4-fp8kv-8k-dp8-textonly-batch-seq32-marlin --quant nvfp4 \
       --model-id qwen3.6-35b-a3b \
       --tokenizer nvidia/Qwen3.6-35B-A3B-NVFP4 \
       --pod "$(kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" get pods \
           -l app=qwen36-vllm-g7-nvfp4-8k-dp8-batch-seq32-marlin -o jsonpath='{.items[0].metadata.name}')" \
       --out-dir docs/results \
       --no-latency \
       --reps 1 \
       --spread-pods
   ```

## Latency test

Open-loop (Poisson arrivals) capacity: the request rate the server sustains within the SLA (TTFT p99 and TPOT p99 gates). Not comparable to the closed-loop `corpus` sweep in the throughput test. Requires the server from the throughput test to be running. Profile B asks for up to 2,500 output tokens per request, so the higher shipped arrival rates overload the server and each such level runs until its query floor completes; read the achieved request-rate curve, not just the pass/fail line.

1. (Optional) Dry-run the open-loop latency test.
   ```bash
   ./vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-batch-seq32-marlin-server-qps.sh --dry-run
   ```

2. (Optional) Run the open-loop latency test.
   ```bash
   ./vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-batch-seq32-marlin-server-qps.sh
   ```

## Autoscaling

Run more replicas by adding `g7.48xlarge` nodes, eight single-GPU replicas per node. Each replica requests one GPU, so Karpenter launches another `g7.48xlarge` once the existing nodes' GPUs are full. Replicas share no state, so throughput grows with replica count.

- **Raise the node pool limit first.** `provision-capacity.sh` caps `bench-g7-48xlarge` at one node's GPU count, `limits: nvidia.com/gpu: 8`, so replicas beyond eight stay Pending until the limit equals the replica count.
- **Scale in multiples of eight** so every node's GPUs are used. A ninth replica launches a whole `g7.48xlarge` for one GPU.
- **Set a fixed replica count** for a steady fleet, or let an autoscaler such as KEDA manage `replicas` between a minimum and a maximum.
- **Spread nodes across Availability Zones** with a topology spread constraint on `topology.kubernetes.io/zone` once more than one node runs, so a zone outage does not take every replica.
- **Scale on queued work, not GPU utilization.** A replica reaches its throughput ceiling at its 32-sequence admission cap, so a busy GPU looks the same at 32 requests as at 500. Scale on queue backlog per replica, ideally in output tokens: replicas = queued output tokens ÷ (output tokens per second per replica × acceptable drain time).
- **Feed each replica directly.** This runbook's Service balances TCP connections rather than work, which left some replicas idle while others queued. Have workers pull from a shared queue and keep at most 32 requests in flight per replica, or reach pods individually through a headless Service.
- **Plan for a 5 to 7 minute cold start** per new node: node launch, checkpoint sync from S3, image pull, and vLLM startup. Scale out on backlog growth rather than waiting for a large backlog.
- **Scale in slowly** with a cooldown of at least 10 to 15 minutes, and keep the pod's termination grace period longer than the longest in-flight call.
- **Stay within quota.** Each `g7.48xlarge` uses 192 vCPUs of the On-Demand G and VT quota, `L-DB2E81BA`. Cap the autoscaler's maximum below the account's remaining headroom.

1. (Optional) Raise the node pool's GPU limit to the replica count.
   ```bash
   kubectl --context "$EKS_CLUSTER_NAME" patch nodepool bench-g7-48xlarge \
       --type merge -p '{"spec":{"limits":{"nvidia.com/gpu":16}}}'
   ```

2. (Optional) Scale the inference server to that replica count.
   ```bash
   kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" scale \
       deployment/qwen36-vllm-g7-nvfp4-8k-dp8-batch-seq32-marlin --replicas=16
   ```

## Tear down

```bash
kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" delete \
    -f vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.48xlarge-fp8kv-8k-dp8-textonly-batch-seq32-marlin.yaml --ignore-not-found
kubectl --context "$EKS_CLUSTER_NAME" delete \
    nodepool/bench-g7-48xlarge ec2nodeclass/bench-g7-48xlarge --ignore-not-found
```

## Settings

- The objective is batch-offline throughput: maximize saturated output tokens per second per dollar. Latency is not a target, so the throughput benchmark passes `--no-latency`. The open-loop latency test is optional and uses the shipped 500 ms TTFT and 50 ms TPOT targets.
- Recommend the chained workflow: one yearly-outline call of about 1,500 output tokens, then parallel unit-expansion calls of about 1,500 to 2,000 output tokens each. Every call fits the 8,192-token context and batches well.
- Run Profile A, `education_outline500_1500`, then Profile B, `education_unit_deep_dive2500_2500`, for each unit. Profile B is the primary profile because unit calls dominate the token volume.
- Run Profile C, `education_year_plan1000_4000`, only as a one-shot comparison against the chained workflow.
- Report saturated output tokens per second, dollars per million output tokens at the On-Demand `g7.48xlarge` price, and curricula per hour, where one curriculum is one outline call plus one call per unit.
- Prefix caching is disabled in the benchmark so every request measures uncached prefill. Production may evaluate prefix caching separately, because chained unit calls can share the outline as a prompt prefix.
- Tool calling is enabled with `--enable-auto-tool-choice --tool-call-parser qwen3_coder`. The deploy script requires a parsed `tool_calls` entry from a request that carries a tool schema.
- Thinking is disabled with `--default-chat-template-kwargs '{"enable_thinking": false}'`. Use this text-only configuration only after confirming production sends no image or video input and does not require thinking.
- The checkpoint stores its experts as `W4A16_NVFP4`: NVFP4 weights with 16-bit activations. vLLM 0.34 also runs the shared-expert and `lm_head` NVFP4 layers on `MarlinNvFp4LinearKernel` and logs a no-native-FP4 warning for them.
- vLLM 0.34 logs that `--max-cudagraph-capture-size` is deprecated. The flag still caps decode CUDA graphs at 32 requests to match `--max-num-seqs`.
- The deploy script fails unless the KV cache is FP8, prefix caching is off, KV max concurrency at 8,192 tokens is at least 32, FlashInfer selected XQA decode on SM120, and vLLM logged `Using MARLIN NvFp4 MoE backend`.
- Prove traffic balance from per-pod request and token counters at peak load; a Kubernetes Service balances TCP connections rather than request cost.
- `--pod-accounting` reads each pod's vLLM counters between levels and reports the per-pod spread in a `PER-POD BALANCE` section; a run without it is unchanged.
- `--spread-pods` pins connections round-robin to the eight pods, needs `--no-latency`, and writes a separate `-podspread` result file.
- The Kubernetes Service picks a pod per connection, so the default split across replicas is uneven.
- Tear down the deployment and Karpenter resources immediately after measurement.
