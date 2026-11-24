# Qwen3.8-Flash-Next

This runbook serves the published [`nvidia/Qwen3.8-Flash-Next-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) checkpoint with thinking disabled on Blackwell (sm_120). Qwen3.8-Flash-Next is a multimodal mixture-of-experts model with 125B parameters (6B activated), plus a 51B n-gram embedding and 4B MTP.

## Recipes

Use the following runbook to get started. For additional flags and configurations, see [Which benchmark to run](../../guides/REFERENCE.md#which-benchmark-to-run).

| Instance | Precision | `--config` | Node | GPUs | TP | Runbook |
| -------- | --------- | ---------- | ---- | ---- | -- | ------- |
| `g7e.12xlarge` | NVFP4 | `g7e-12xl-nvfp4-thinkoff` | Single node inference | 2 | 2 | [Thinking off](./nvfp4-g7e.12xlarge-thinkoff-runbook.md) |

The ~126 GiB NVFP4 checkpoint fits two 96 GB cards with KV room. Hybrid attention keeps only the 12 sparse-attention layers' KV growing with tokens, so weights, not KV, size the node.

## Results

Each benchmark run saves a gitignored results file to `docs/results/`. The filename follows the recipe name of `qwen3.8-flash-next-<quant>-<instance>[-<config>]-<protocol>[-<profile>]` so results sort next to the recipe that produced them. The `<config>` segment is only included when it differs from `<quant>`. Open-loop runs add an `openloop` suffix.
