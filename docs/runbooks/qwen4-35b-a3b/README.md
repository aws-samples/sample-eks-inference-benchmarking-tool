# Qwen4-35B-A3B

The runbooks listed in this section are for [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): a multimodal mixture-of-experts model of roughly 35 billion parameters, about 3 billion active per token, with 40 layers, 30 of them Gated DeltaNet (GDN) linear-attention layers and 10 of them full-attention layers, plus a vision tower, an n-gram embedding table and one MTP layer. Each MoE layer routes every token to 8 of 256 experts plus a shared expert. Only the 10 full-attention layers hold KV cache that grows with tokens; each GDN layer holds a fixed recurrent state per sequence, so both size the number of sequences a GPU can admit.

## Recipes

Use any one of the following runbook recipes to get started. For additional flags and configurations, see [Which benchmark to run](../../guides/REFERENCE.md#which-benchmark-to-run).
| Instance | Precision | Attention backend | Node | GPUs | TP | Runbook |
| -------- | --------- | ----------------- | ---- | ---- | -- | ------- |
| `g7e.2xlarge` | FP8, FP8 KV cache | Auto | Single node, 1 replica, 256 sequences | 1 | 1 | [Runbook](./fp8-g7e.2xlarge-fp8kv-8k-seq256-thinkoff-runbook.md) |
| `g7e.2xlarge` | FP8, FP8 KV cache | Auto, MTP | Single node, 1 replica, 93 sequences | 1 | 1 | [Runbook](./fp8-g7e.2xlarge-fp8kv-8k-seq93-mtp3-thinkoff-runbook.md) |

## Results

Each benchmark run saves a gitignored results file to `docs/results/`. The filename follows the recipe name of `qwen4-35b-a3b-<quant>-<instance>[-<config>]-<protocol>[-<profile>]` to ensure results sort next to the recipe that produced them. The `<config>` segment is only included when it differs from `<quant>`, which it does for the recipes here. Open-loop runs add an `openloop` suffix.
