# GLM-5.2 NVFP4 on p6-b300.48xlarge

Serves [`nvidia/GLM-5.2-NVFP4`](https://huggingface.co/nvidia/GLM-5.2-NVFP4) on p6-b300.48xlarge (8x B300-SXM6-AC, sm_100) as two TP4 replicas behind one Service, with 4 GPUs per pod.

## Capacity sizing

GLM-5.2-NVFP4 at NVFP4 occupies 432.9 GiB, so each TP4 replica holds 108.2 GiB of weights per GPU. Each replica admits 256 sequences, so the node admits 512.

| Property | Value | Source |
|---|---|---|
| **Parameters** | 753B total | `zai-org/GLM-5.2-FP8` card; the NVFP4 card reports packed bytes, not parameters |
| **Layers** | 78 | `config.json`, `num_hidden_layers` |
| **KV latent per layer** | kv_lora_rank 512 plus qk_rope 64 | `config.json` |
| **Checkpoint size, NVFP4** | 432.9 GiB | Model card safetensors metadata |
| **Instance** | p6-b300.48xlarge, 8x B300-SXM6-AC at 275 GB | 2,200 GB nominal, 2,048.9 GiB |
| **Serving layout** | 2 replicas, TP4 each | `replicas`, `--tensor-parallel-size`, GPU limit |
| **Weight precision** | NVFP4 | declared by the checkpoint's `quantization_config` |
| **Image** | `vllm/vllm-openai:v0.35.0` | `image` |
| **KV cache precision** | FP8 | `--kv-cache-dtype fp8` |
| **Context length** | 8,192 | `--max-model-len` |
| **Memory fraction** | 0.90 | `GPU_MEM_UTIL` |
| **Max sequences** | 256 per replica, 512 per node | `--max-num-seqs`, `replicas` |
| **Scheduling** | Asynchronous | `--async-scheduling` |

KV cache per layer per token is `(kv_lora_rank + qk_rope_head_dim) x bytes_per_element`, which is 0.56 KiB here at FP8. Multi-head latent attention caches one compressed latent per layer instead of a key and value per head, so KV cost scales with layer count rather than head count. Each rank's pool is its GPU memory at 0.90 utilization, less its 108.2 GiB share of the weights, less activations and CUDA graphs.

| Context per request | KV per sequence, per rank | Concurrent sequences |
|---|---|---|
| 4,096 tokens | 0.17 GiB | 676 |
| 8,192 tokens, this recipe's maximum | 0.34 GiB | 338 |

Derived from the 2,770,688-token pool each replica actually allocated, divided by the context length. The deploy helper prints the live cache configuration on your hardware, and that value is the one to record.

## Create a cluster

If you do not already have a cluster, choose one of the following options to create one:

- [Create an EKS cluster with **self-managed Karpenter** using `./scripts/create-cluster.sh`](../../../scripts/create-cluster.sh)
- [Create an EKS **Auto Mode** cluster using `./scripts/create-auto-mode-cluster.sh`](../../../scripts/create-auto-mode-cluster.sh)

## Before you begin

- [Purchase a p6-b300.48xlarge Capacity Block for ML](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-blocks.html)

## Quickstart

1. Set environment variables.

   ```bash
   export AWS_REGION=<your-cluster-region>
   export EKS_CLUSTER_NAME=<your-cluster-name>
   export HUGGING_FACE_HUB_TOKEN=<your-hf-token>
   export NAMESPACE=vb-glm-52-nvfp4-p6-b300-48xlarge
   export INSTANCE_TYPE=p6-b300.48xlarge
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

4. Install the Pod Identity Agent and grant the `glm-5-2-bench` ServiceAccount S3 access. **Note:** EKS Auto Mode already includes the Pod Identity Agent, so on an Auto Mode cluster this script only creates the IAM role, S3 grant and ServiceAccount association.

   ```bash
   ./scripts/setup-pod-identity.sh glm-5-2-bench
   ```

5. Copy the published checkpoint from Hugging Face to your S3 bucket.
   ```bash
   ./model-jobs/glm-5.2/nvfp4-model-download.sh
   ```

6. Provision a Capacity Block GPU node pool with NVMe RAID0 for the instance type. **Note:** If you created your cluster with EKS Auto Mode, run `./scripts/provision-auto-mode-capacity-block.sh "$INSTANCE_TYPE" "$RESERVATION_ID"` instead.

   ```bash
   ./scripts/provision-capacity-block.sh "$INSTANCE_TYPE" "$RESERVATION_ID"
   ```

## Throughput test

1. Deploy two vLLM inference server replicas and confirm they serve the model.

   ```bash
   ./vllm-recipes/glm-5.2/nvfp4-p6-b300.48xlarge-deploy.sh
   ```

2. Generate the accuracy gate (.JSON) that the benchmark checks against.

   ```bash
   eks-bench capture-reference \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service glm-52-b300-nvfp4 \
       --mode fingerprint \
       --model-tag glm-5.2 --config nvfp4 \
       --model-id glm-5.2-nvfp4 \
       --thinking off \
       --out-dir docs/results
   ```

3. Dry-run the exact in-cluster benchmark.

   ```bash
   eks-bench measure \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service glm-52-b300-nvfp4 \
       --protocol corpus --profile legacy_corpus \
       --instance p6-b300.48xlarge --model-tag glm-5.2 \
       --config nvfp4 --quant nvfp4 \
       --model-id glm-5.2-nvfp4 \
       --tokenizer nvidia/GLM-5.2-NVFP4 \
       --pod "$(kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" get pods \
           -l app=glm-52-b300-nvfp4 -o jsonpath='{.items[0].metadata.name}')" \
       --out-dir docs/results \
       --no-latency \
       --reps 1 \
       --spread-pods \
       --dry-run
   ```

4. Run the benchmark in-cluster. If needed, repeat per protocol, changing `--protocol` and `--profile`. For CLI configurations, see [`docs/guides/REFERENCE.md`](../../guides/REFERENCE.md#measure-flags).

   ```bash
   eks-bench measure \
       --context "$EKS_CLUSTER_NAME" --namespace "$NAMESPACE" \
       --service glm-52-b300-nvfp4 \
       --protocol corpus --profile legacy_corpus \
       --instance p6-b300.48xlarge --model-tag glm-5.2 \
       --config nvfp4 --quant nvfp4 \
       --model-id glm-5.2-nvfp4 \
       --tokenizer nvidia/GLM-5.2-NVFP4 \
       --pod "$(kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" get pods \
           -l app=glm-52-b300-nvfp4 -o jsonpath='{.items[0].metadata.name}')" \
       --out-dir docs/results \
       --no-latency \
       --reps 1 \
       --spread-pods
   ```

## Latency test

Open-loop (Poisson arrivals) capacity: the request rate the two replicas sustain together. The tool reports `e2e_p50_ms` and `e2e_p99_ms` per level. Not comparable to the closed-loop `corpus` sweep in the throughput test. Requires the server from the throughput test to be running.

1. (Optional) Dry-run the open-loop latency test.

   ```bash
   ./vllm-recipes/glm-5.2/nvfp4-p6-b300.48xlarge-server-qps.sh --dry-run
   ```

2. (Optional) Run the open-loop latency test.

   ```bash
   ./vllm-recipes/glm-5.2/nvfp4-p6-b300.48xlarge-server-qps.sh
   ```

## Tear down

```bash
# If using self-managed Karpenter
kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" delete \
    -f vllm-recipes/glm-5.2/nvfp4-p6-b300.48xlarge.yaml --ignore-not-found
kubectl --context "$EKS_CLUSTER_NAME" delete \
    nodepool/bench-cb-p6-b300-48xlarge ec2nodeclass/bench-cb-p6-b300-48xlarge --ignore-not-found

# If using EKS Auto Mode
kubectl --context "$EKS_CLUSTER_NAME" -n "$NAMESPACE" delete \
    -f vllm-recipes/glm-5.2/nvfp4-p6-b300.48xlarge.yaml --ignore-not-found
kubectl --context "$EKS_CLUSTER_NAME" delete \
    nodepool/bench-cb-p6-b300-48xlarge nodeclass/bench-cb-p6-b300-48xlarge --ignore-not-found
```

Deleting the server leaves the node empty, and Karpenter scales it to zero. The checkpoint in S3 survives, so a later run skips weights staging in previous steps.
