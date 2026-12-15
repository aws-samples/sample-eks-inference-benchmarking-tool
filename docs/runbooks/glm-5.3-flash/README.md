# GLM-5.3-Flash

The runbooks listed in this section are for [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash): a multimodal mixture-of-experts model with 45 layers, 34 of them KDA linear-attention layers and 11 of them DeepSeek sparse-attention (MLA) layers, plus a vision tower and one MTP layer. After the first three dense layers, each MoE layer routes every token to 8 of 288 experts plus a shared expert. Only the 11 sparse-attention layers hold KV cache that grows with tokens; each KDA layer holds a fixed recurrent state per sequence, so both size the number of sequences a GPU can admit.

## Recipes

Use any one of the following runbook recipes to get started. For additional flags and configurations, see [Which benchmark to run](../../guides/REFERENCE.md#which-benchmark-to-run).

| Instance | Precision | Attention backend | Node | GPUs | TP | Runbook |
| -------- | --------- | ----------------- | ---- | ---- | -- | ------- |
| `p6-b300.48xlarge` | FP8, FP8 KV cache | FlashInfer sparse MLA | Single node, 4 replicas, 128 sequences each | 8 | 2 | [Runbook](./fp8-p6-b300.48xlarge-fp8kv-8k-tp2-dp4-flashinfer-runbook.md) |

## Results

Each benchmark run saves a gitignored results file to `docs/results/`. The filename follows the recipe name of `glm-5.3-flash-<quant>-<instance>[-<config>]-<protocol>[-<profile>]` to ensure results sort next to the recipe that produced them. The `<config>` segment is only included when it differs from `<quant>`, which it does for the recipes here. Open-loop runs add an `openloop` suffix.
