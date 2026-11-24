# Qwen3.8-Flash-Next NVFP4 on g7e.12xlarge (thinking off)

Serves [`nvidia/Qwen3.8-Flash-Next-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) with thinking disabled on g7e.12xlarge, using [`nvfp4-g7e.12xlarge-thinkoff.yaml`](../../../vllm-recipes/qwen3.8-flash-next/nvfp4-g7e.12xlarge-thinkoff.yaml).

## Capacity sizing

The ~126 GiB checkpoint fits across two 96 GB RTX PRO 6000 GPUs with tensor parallelism. Only 12 of 48 layers keep a growing KV cache. Read `vllm:cache_config_info` after deployment for the active KV pool size.

| Property | Value | Source |
|---|---|---|
| **Parameters** | 125B total, 6B active, plus n-gram and MTP tensors | Model card |
| **Checkpoint size** | ~126 GiB | Checkpoint index |
| **Instance** | g7e.12xlarge, 2x RTX PRO 6000 | `nvidia.com/gpu: "2"` |
| **Tensor parallel size** | 2 | `--tensor-parallel-size 2` |
| **Weight precision** | NVFP4 | `--quantization modelopt` |
| **KV cache precision** | 16-bit | No `--kv-cache-dtype` |
| **Context length** | 16,384 | `--max-model-len 16384` |
| **Max sequences** | 128 | `--max-num-seqs 128` |
| **Memory fraction** | 0.92 | `--gpu-memory-utilization 0.92` |
| **Thinking mode** | Off | `--default-chat-template-kwargs '{"enable_thinking": false}'` |

## Before you begin

- [Create an EKS cluster with Karpenter with `./scripts/create-cluster.sh`](../../../scripts/create-cluster.sh)
- [Request an on-demand g7e.12xlarge quota increase](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-resource-limits.html)

## Quickstart

1. Set environment variables.

   ```bash
   export AWS_REGION=<your-cluster-region>
   export EKS_CLUSTER_NAME=<your-cluster-name>
   export HUGGING_FACE_HUB_TOKEN=<your-hf-token>
   export NAMESPACE=qwen38-flash-next-nvfp4-thinkoff
   export INSTANCE_TYPE=g7e.12xlarge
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

4. Install the Pod Identity Agent and grant the `qwen3-8-flash-next-bench` ServiceAccount S3 access.

   ```bash
   ./scripts/setup-pod-identity.sh qwen3-8-flash-next-bench
   ```

5. Provision a GPU node pool with NVMe RAID0 for the instance type.

   ```bash
   ./scripts/provision-capacity.sh "$INSTANCE_TYPE"
   ```

6. Copy the published checkpoint from Hugging Face to your S3 bucket.

   ```bash
   ./model-jobs/qwen3.8-flash-next/nvfp4-model-download.sh
   ```

## Throughput test

1. Deploy the inference server and confirm it serves the model.

   ```bash
   ./vllm-recipes/qwen3.8-flash-next/nvfp4-g7e.12xlarge-thinkoff-deploy.sh
   ```

2. Confirm `/models` is on the NVMe RAID0 array, not the EBS root volume.

   ```bash
   kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" exec \
       deployment/qwen38-flash-next-vllm-g7e-12xl-nvfp4-thinkoff \
       --container vllm -- df -h /models
   ```

3. Generate the accuracy gate (.JSON) that the benchmark checks against.

   ```bash
   eks-bench capture-reference \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service qwen38-flash-next-vllm-g7e-12xl-nvfp4-thinkoff \
       --mode fingerprint \
       --model-tag qwen3.8-flash-next --config g7e-12xl-nvfp4-thinkoff \
       --model-id qwen3.8-flash-next \
       --thinking off \
       --out-dir docs/results
   ```

4. Dry-run the exact in-cluster benchmark.

   ```bash
   eks-bench measure \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service qwen38-flash-next-vllm-g7e-12xl-nvfp4-thinkoff \
       --protocol corpus --profile rag_document \
       --instance g7e.12xlarge --model-tag qwen3.8-flash-next \
       --config g7e-12xl-nvfp4-thinkoff --quant nvfp4 \
       --model-id qwen3.8-flash-next \
       --tokenizer Qwen/Qwen3.8-Flash-Next-FP8 \
       --out-dir docs/results \
       --reps 1 \
       --dry-run
   ```

5. Run the benchmark in-cluster. If needed, repeat per protocol, changing `--protocol` and `--profile`. For CLI configurations, see [`docs/guides/REFERENCE.md`](../../guides/REFERENCE.md#measure-flags).

   ```bash
   eks-bench measure \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service qwen38-flash-next-vllm-g7e-12xl-nvfp4-thinkoff \
       --protocol corpus --profile rag_document \
       --instance g7e.12xlarge --model-tag qwen3.8-flash-next \
       --config g7e-12xl-nvfp4-thinkoff --quant nvfp4 \
       --model-id qwen3.8-flash-next \
       --tokenizer Qwen/Qwen3.8-Flash-Next-FP8 \
       --out-dir docs/results \
       --reps 1
   ```

## Latency test

The open-loop test sends Poisson arrivals and reports request rate, TTFT, TPOT, and end-to-end latency. It uses `rag_document` and requires the server from the throughput test.

1. (Optional) Dry-run the open-loop latency test.

   ```bash
   ./vllm-recipes/qwen3.8-flash-next/nvfp4-g7e.12xlarge-thinkoff-server-qps.sh --dry-run
   ```

2. (Optional) Run the open-loop latency test.

   ```bash
   ./vllm-recipes/qwen3.8-flash-next/nvfp4-g7e.12xlarge-thinkoff-server-qps.sh
   ```

## Tear down

```bash
kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" delete \
    -f vllm-recipes/qwen3.8-flash-next/nvfp4-g7e.12xlarge-thinkoff.yaml --ignore-not-found
kubectl --context "$EKS_CLUSTER_NAME" delete \
    nodepool/bench-g7e-12xlarge ec2nodeclass/bench-g7e-12xlarge --ignore-not-found
```

## Settings

- **Thinking mode:** The server default and every benchmark command set thinking off explicitly.
- **Prefix caching:** `--no-enable-prefix-caching` keeps benchmark prefill uncached.
- **Storage:** The shared download Job copies the checkpoint to S3, and the serving init container stages it onto local NVMe.
- **Open-loop SLA:** The server-QPS script gates TTFT p99 at 3,000 ms and TPOT p99 at 40 ms. It also reports end-to-end latency.
- **Workload:** `rag_document` is text-only, with 4,096 input tokens and up to 512 output tokens.
