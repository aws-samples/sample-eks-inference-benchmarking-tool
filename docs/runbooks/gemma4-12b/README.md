# Gemma 4 12B

The runbooks listed in this section are for the [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it): an 11.95-billion parameter dense multimodal model from Google DeepMind. It accepts text, image and audio inputs, generates text outputs, and carries a 256K-token context window. Forty of its 48 layers use a 1,024-token sliding window and eight use full attention, with one KV head on the full layers and eight on the sliding layers. It does not share KV across layers.

## Recipes

Use any one of the following runbook recipes to get started. For additional flags and configurations, see [Which benchmark to run](../../guides/REFERENCE.md#which-benchmark-to-run).

| Instance | Precision | Node | GPUs | TP | Runbook |
| -------- | --------- | ---- | ---- | -- | ------- |
| `g7.2xlarge` | FP8, BF16 KV cache, text only, Triton attention | Single node inference | 1 | unset | [Runbook](./fp8-g7.2xlarge-attn-triton-runbook.md) |
| `g6e.4xlarge` | FP8, BF16 KV cache, text only, Triton attention | Single node inference | 1 | unset | [Runbook](./fp8-g6e.4xlarge-attn-triton-runbook.md) |

## Results

Each benchmark run saves a gitignored results file to `docs/results/`. The filename follows the recipe name of `gemma4-12b-<quant>-<instance>[-<config>]-<protocol>[-<profile>]` to ensure results sort next to the recipe that produced them. The `<config>` segment is only included when it differs from `<quant>`, which it does for the recipes here. Open-loop runs add an `openloop` suffix.
