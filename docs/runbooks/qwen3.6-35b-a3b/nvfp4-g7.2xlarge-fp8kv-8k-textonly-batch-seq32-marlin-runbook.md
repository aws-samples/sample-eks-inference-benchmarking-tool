# Qwen3.6-35B-A3B NVFP4 with an FP8 KV cache on g7.2xlarge, one text-only batch replica, Marlin MoE

Serves [`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4) for batch-offline curriculum generation and tool calls as one single-GPU replica behind one Service, using [`nvfp4-g7.2xlarge-fp8kv-8k-textonly-batch-seq32-marlin.yaml`](../../../vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.2xlarge-fp8kv-8k-textonly-batch-seq32-marlin.yaml). The replica runs vLLM 0.34 with the Marlin W4A16 MoE backend.

## Capacity sizing

The recipe assigns one complete model to the instance's single 32 GiB GPU and admits 32 active sequences. Every call in the chained workflow fits the 8,192-token context. The deploy script fails unless vLLM reports `kv_cache_max_concurrency` of at least 32 at that context, so every admitted sequence can hold a full-context KV cache without preemption. Read `KV capacity from` and `KV full-ctx seqs` in the result file's provenance block for the allocation in force.

| Property | Value | Source |
|---|---|---|
| Checkpoint | `nvidia/Qwen3.6-35B-A3B-NVFP4` at `1355db6a052410cfd62085d94b58866fd0f2c3c5` | `MODEL_REPO`, `MODEL_REVISION` |
| Checkpoint storage | 23-24 billion bytes, 3 shards | staging and init-container checks |
| Expert precision | NVFP4 weights with 16-bit activations (`W4A16_NVFP4`) | checkpoint `hf_quant_config.json` |
| Image | `vllm/vllm-openai:v0.34.0`, pinned by digest | `image` |
| Instance | `g7.2xlarge`, 1 GPU at 32 GiB, 8 vCPUs, 32 GiB host memory | `nodeSelector`, GPU limit |
| Serving layout | 1 replica, TP1 | `replicas`, `--tensor-parallel-size`, GPU limit |
| Host memory | 16 GiB request, 28 GiB limit | `resources` |
| Weight precision | ModelOpt NVFP4 | `--quantization modelopt_fp4` |
| MoE backend | Marlin | `--moe-backend marlin`; deploy checks `Using MARLIN NvFp4 MoE backend` |
| KV cache precision | FP8 | `--kv-cache-dtype fp8`; deploy checks `cache_dtype="fp8"` |
| Attention | FlashInfer with XQA decode on SM120 | `--attention-backend`, `--attention-config`; deploy checks `decode_backend=xqa` and `arch=sm120` |
| Context length | 8,192 | `--max-model-len` |
| Max sequences | 32 | `--max-num-seqs`, `--max-cudagraph-capture-size` |
| Memory fraction | 0.90 | `--gpu-memory-utilization` |
| Tool calling | `qwen3_coder` parser | `--enable-auto-tool-choice`, `--tool-call-parser` |
| Thinking | Disabled | `--default-chat-template-kwargs` |
| Prefix caching | Disabled | `--no-enable-prefix-caching`; deploy checks `enable_prefix_caching="False"` |
| Profiler | PyTorch profiler, traces written to `/models/vllm-profile`, at most 1,000 engine steps per trace, no Python call stacks | `--profiler-config` `torch_profiler_dir`, `max_iterations`, `torch_profiler_with_stack` |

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
   export NAMESPACE=vb-qwen36-nvfp4-g7-2xl-batch-marlin
   export INSTANCE_TYPE=g7.2xlarge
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

4. Install the Pod Identity Agent and grant the `qwen3-6-35b-a3b-bench` ServiceAccount S3 access. **Note:** EKS Auto Mode already includes the Pod Identity Agent, so on an Auto Mode cluster this script only creates the IAM role, S3 grant and ServiceAccount association.
   ```bash
   ./scripts/setup-pod-identity.sh qwen3-6-35b-a3b-bench
   ```

5. Copy the published checkpoint from Hugging Face to your S3 bucket.
   ```bash
   ./model-jobs/qwen3.6-35b-a3b/nvfp4-model-download.sh
   ```

6. Provision a GPU node pool with NVMe RAID0 for the instance type. **Note:** If you created your cluster with EKS Auto Mode, run `./scripts/provision-auto-mode-capacity.sh "$INSTANCE_TYPE"` instead.
   ```bash
   ./scripts/provision-capacity.sh "$INSTANCE_TYPE"
   ```

## Throughput test

1. Deploy the inference server and confirm it serves the model.
   ```bash
   ./vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.2xlarge-fp8kv-8k-textonly-batch-seq32-marlin-deploy.sh
   ```

2. Install the NVIDIA DCGM Exporter on the GPU nodes to record GPU metrics.
   ```bash
   ./scripts/install-dcgm-exporter.sh
   ```

3. Generate the accuracy gate (.JSON) that the benchmark checks against.
   ```bash
   eks-bench capture-reference \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service qwen36-vllm-g7-2xl-nvfp4-8k-batch-seq32-marlin \
       --mode fingerprint \
       --model-tag qwen3.6-35b-a3b --config nvfp4-fp8kv-8k-textonly-batch-seq32-marlin \
       --model-id qwen3.6-35b-a3b \
       --out-dir docs/results
   ```

4. Dry-run the exact in-cluster benchmark.
   ```bash
   eks-bench measure \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service qwen36-vllm-g7-2xl-nvfp4-8k-batch-seq32-marlin \
       --protocol corpus --profile education_unit_deep_dive2500_2500 \
       --instance g7.2xlarge --model-tag qwen3.6-35b-a3b \
       --config nvfp4-fp8kv-8k-textonly-batch-seq32-marlin --quant nvfp4 \
       --model-id qwen3.6-35b-a3b \
       --tokenizer nvidia/Qwen3.6-35B-A3B-NVFP4 \
       --out-dir docs/results \
       --no-latency \
       --metrics-interval 5 \
       --reps 1 \
       --dry-run
   ```

5. Run the benchmark in-cluster. If needed, repeat per protocol, changing `--protocol` and `--profile`. For CLI configurations, see [`docs/guides/REFERENCE.md`](../../guides/REFERENCE.md#measure-flags).
   ```bash
   eks-bench measure \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service qwen36-vllm-g7-2xl-nvfp4-8k-batch-seq32-marlin \
       --protocol corpus --profile education_unit_deep_dive2500_2500 \
       --instance g7.2xlarge --model-tag qwen3.6-35b-a3b \
       --config nvfp4-fp8kv-8k-textonly-batch-seq32-marlin --quant nvfp4 \
       --model-id qwen3.6-35b-a3b \
       --tokenizer nvidia/Qwen3.6-35B-A3B-NVFP4 \
       --out-dir docs/results \
       --no-latency \
       --metrics-interval 5 \
       --reps 1
   ```

## Latency test

Open-loop (Poisson arrivals) capacity: the request rate the server sustains within the SLA (TTFT p99 and TPOT p99 gates). Not comparable to the closed-loop `corpus` sweep in the throughput test. Requires the server from the throughput test to be running. Profile B asks for up to 2,500 output tokens per request, so the shipped arrival rates can exceed what one GPU completes and each such level runs until its query floor completes; read the achieved request-rate curve, not just the pass/fail line.

1. (Optional) Dry-run the open-loop latency test.
   ```bash
   ./vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.2xlarge-fp8kv-8k-textonly-batch-seq32-marlin-server-qps.sh --dry-run
   ```

2. (Optional) Run the open-loop latency test.
   ```bash
   ./vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.2xlarge-fp8kv-8k-textonly-batch-seq32-marlin-server-qps.sh
   ```

## Profiling

Profiling distorts the benchmark results. While the profiler records, it slows every engine step, and writing the trace afterwards takes about 2 minutes. The throughput and latency numbers from a profiled run are not valid benchmark results; use the trace only. The steps below rerun the benchmark under a separate `-profiled` label so those numbers never overwrite benchmarking results. Requires the server from the throughput test to be running.

1. (Optional) Start the vLLM profiler on the inference server; it records once requests arrive.

   ```bash
   ./scripts/start-vllm-profile.sh qwen36-vllm-g7-2xl-nvfp4-8k-batch-seq32-marlin
   ```

2. (Optional) Rerun one concurrency level under a `-profiled` label while the profiler records. To trace another level, change `--concurrency`.

   ```bash
   eks-bench measure \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service qwen36-vllm-g7-2xl-nvfp4-8k-batch-seq32-marlin \
       --protocol corpus --profile education_unit_deep_dive2500_2500 \
       --instance g7.2xlarge --model-tag qwen3.6-35b-a3b \
       --config nvfp4-fp8kv-8k-textonly-batch-seq32-marlin-profiled --quant nvfp4 \
       --model-id qwen3.6-35b-a3b \
       --tokenizer nvidia/Qwen3.6-35B-A3B-NVFP4 \
       --out-dir docs/results \
       --no-latency \
       --metrics-interval 5 \
       --concurrency 32 \
       --skip-accuracy \
       --reps 1
   ```
3. (Optional) Stop the profiler and copy its trace to your S3 bucket and copy locally to `docs/results/traces/`.

   ```bash
   ./scripts/stop-vllm-profile.sh qwen36-vllm-g7-2xl-nvfp4-8k-batch-seq32-marlin
   ```

## Autoscaling

Run more than one replica by adding `g7.2xlarge` instances, one replica per instance. Each replica requests one GPU, so Karpenter launches one `g7.2xlarge` for each replica the Deployment adds. Replicas share no state, so throughput grows with replica count.

- **Raise the node pool limit first.** `provision-capacity.sh` caps `bench-g7-2xlarge` at one node's GPU count, `limits: nvidia.com/gpu: 1`, so a second replica stays Pending until the limit equals the replica count.
- **Set a fixed replica count** for a steady fleet, or let an autoscaler such as KEDA manage `replicas` between a minimum and a maximum.
- **Keep at least two replicas** while work is expected, so one failure does not stop processing. A minimum of zero outside working hours is acceptable for email-delivered output, at the cost of a cold start.
- **Spread replicas across Availability Zones** with a topology spread constraint on `topology.kubernetes.io/zone`, so a zone outage does not take every replica.
- **Scale on queued work, not GPU utilization.** A replica reaches its throughput ceiling at its 32-sequence admission cap, so a busy GPU looks the same at 32 requests as at 500. Scale on queue backlog per replica, ideally in output tokens: replicas = queued output tokens ÷ (output tokens per second per replica × acceptable drain time).
- **Feed each replica directly.** With several replicas, this runbook's Service balances TCP connections rather than work. Have workers pull from a shared queue and keep at most 32 requests in flight per replica, or reach pods individually through a headless Service.
- **Plan for a 5 to 7 minute cold start** per new replica: node launch, checkpoint sync from S3, image pull, and vLLM startup. Scale out on backlog growth rather than waiting for a large backlog.
- **Scale in slowly** with a cooldown of at least 10 to 15 minutes, and keep the pod's termination grace period longer than the longest in-flight call.
- **Stay within quota.** Each `g7.2xlarge` uses 8 vCPUs of the On-Demand G and VT quota, `L-DB2E81BA`. Cap the autoscaler's maximum below the account's remaining headroom.

1. (Optional) Raise the node pool's GPU limit to the replica count.
   ```bash
   kubectl --context "$EKS_CLUSTER_NAME" patch nodepool bench-g7-2xlarge \
       --type merge -p '{"spec":{"limits":{"nvidia.com/gpu":3}}}'
   ```

2. (Optional) Scale the inference server to that replica count.
   ```bash
   kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" scale \
       deployment/qwen36-vllm-g7-2xl-nvfp4-8k-batch-seq32-marlin --replicas=3
   ```

## Tear down

```bash
# If using self-managed Karpenter
kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" delete \
    -f vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.2xlarge-fp8kv-8k-textonly-batch-seq32-marlin.yaml --ignore-not-found
kubectl --context "$EKS_CLUSTER_NAME" delete \
    nodepool/bench-g7-2xlarge ec2nodeclass/bench-g7-2xlarge --ignore-not-found
helm uninstall dcgm-exporter --namespace dcgm-exporter --kube-context "$EKS_CLUSTER_NAME" --ignore-not-found

# If using EKS Auto Mode
kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" delete \
    -f vllm-recipes/qwen3.6-35b-a3b/nvfp4-g7.2xlarge-fp8kv-8k-textonly-batch-seq32-marlin.yaml --ignore-not-found
kubectl --context "$EKS_CLUSTER_NAME" delete \
    nodepool/bench-g7-2xlarge nodeclass/bench-g7-2xlarge --ignore-not-found
helm uninstall dcgm-exporter --namespace dcgm-exporter --kube-context "$EKS_CLUSTER_NAME" --ignore-not-found
```

## Settings

- The objective is batch-offline throughput: maximize saturated output tokens per second per dollar. Latency is not a target, so the throughput benchmark passes `--no-latency`. The open-loop latency test is optional and uses the shipped 500 ms TTFT and 50 ms TPOT targets.
- Recommend the chained workflow: one yearly-outline call of about 1,500 output tokens, then parallel unit-expansion calls of about 1,500 to 2,000 output tokens each. Every call fits the 8,192-token context and batches well.
- Run Profile A, `education_outline500_1500`, then Profile B, `education_unit_deep_dive2500_2500`, for each unit. Profile B is the primary profile because unit calls dominate the token volume.
- Run Profile C, `education_year_plan1000_4000`, only as a one-shot comparison against the chained workflow.
- Report saturated output tokens per second, dollars per million output tokens at the On-Demand `g7.2xlarge` price, and curricula per hour, where one curriculum is one outline call plus one call per unit.
- The replica admits 32 sequences, so concurrency levels above 32 queue at the server. Saturated throughput is the highest level with 100% success and zero preemptions.
- The benchmark omits `--pod`: one serving pod lets `eks-bench` discover it automatically for provenance.
- Scale production by adding `g7.2xlarge` instances, one replica each. Size the fleet from sustained output tokens per second, and feed each replica from a queue with at most 32 requests in flight so every GPU stays full.
- Run at least two instances in production so one failure does not stop processing.
- Prefix caching is disabled in the benchmark so every request measures uncached prefill. Production may evaluate prefix caching separately, because chained unit calls can share the outline as a prompt prefix.
- Tool calling is enabled with `--enable-auto-tool-choice --tool-call-parser qwen3_coder`. The deploy script requires a parsed `tool_calls` entry from a request that carries a tool schema.
- Thinking is disabled with `--default-chat-template-kwargs '{"enable_thinking": false}'`. Use this text-only configuration only after confirming production sends no image or video input and does not require thinking.
- The checkpoint stores its experts as `W4A16_NVFP4`: NVFP4 weights with 16-bit activations. vLLM 0.34 also runs the shared-expert and `lm_head` NVFP4 layers on `MarlinNvFp4LinearKernel` and logs a no-native-FP4 warning for them.
- vLLM 0.34 logs that `--max-cudagraph-capture-size` is deprecated. The flag still caps decode CUDA graphs at 32 requests to match `--max-num-seqs`.
- The deploy script fails unless the KV cache is FP8, prefix caching is off, KV max concurrency at 8,192 tokens is at least 32, FlashInfer selected XQA decode on SM120, and vLLM logged `Using MARLIN NvFp4 MoE backend`.
- Tear down the deployment and Karpenter resources immediately after measurement.
