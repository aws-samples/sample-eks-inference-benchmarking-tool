# Results

This directory is empty in a fresh clone. `docs/results/*.txt` is gitignored because each result describes a run on your own infrastructure: every file records the endpoint it measured, the cluster context and namespace it read provenance from, the served model path, and the pod name. This README is the only tracked file here.

Files appear as you run recipes: one per measured run, flat, named so that a result and the recipe that produced it share a stem and sort next to each other. Each result records the conditions it was taken under, so it is readable on its own. There is no summary table aggregating results elsewhere in the repo, because the same numbers maintained in two places tend to diverge.

## Naming

```
<model>-<quant>-<instance>[-<config>][-img<N>x<W>x<H>][-<protocol>][-<profile>][-openloop].txt
```

For example, `glm-5.2-nvfp4-p6-b300.48xlarge-corpus-legacy_corpus.txt` is a `corpus` run of the `legacy_corpus` profile against `vllm-recipes/glm-5.2/nvfp4-p6-b300.48xlarge.yaml`.

- **Use the full instance type, not the family.** `g7e` alone covers 2xlarge, 12xlarge, and 24xlarge, so three different measurements would appear identical.
- **Include `<config>` only to resolve a genuine collision**, naming the axis that differs: `-p2p-phb`, `-p2p-shm`, `-2node`, `-kvscales`, `-aligned`.
- **`-openloop`** is appended for the `server_qps` protocol, so an open-loop result is not read as a closed-loop one.
- **`-img<N>x<W>x<H>`** precedes the protocol in a `--images` run, for example `-img1x512x384-corpus-rag_document`, so a `<stem>-corpus-*` glob never matches an image run.
- **`metrics-<stem>.txt`** holds the vLLM and DCGM metrics samples of a `--metrics-interval` run, one row per sample tagged with its concurrency level. The prefix keeps it out of every `<stem>*` glob.
- **No subdirectories and no `.md` summaries.** `traces/` is the one exception, holding profiler output, and it is gitignored as well: a single `.nsys-rep` can reach 132 MiB, which is over GitHub's per-file limit.
- **`-repN` is not part of the convention.** A run writes one file, the aggregate, with every rep's numbers inside it under `per-rep raw values`. Older local files may carry `-rep1`, `-rep2`, `-rep3` from a suite version that wrote each rep separately.

## What writes them

`measure-local`, or `measure`, which runs the suite in-cluster and brings the files back. `--out-dir` is required on both rather than defaulted, so results cannot be written to an unintended directory.

A bare harness invocation — `harness-throughput`, `harness-latency`, or `harness-arrival-rate` — prints to stdout. Do not redirect that output into this directory. It produces a file that resembles a suite result but carries no protocol lock, no accuracy gate, no reps or medians, and no provenance, and the two are difficult to distinguish once both sit here under a conforming name.

## Format

Every file the suite writes opens with a `PROTOCOL LOCK`. The sections below are what it produces today; a run may skip some of them depending on flags, and `--dry-run` prints the lock alone so you can review the conditions before spending GPU time.

Files from earlier versions of this repo may be missing sections. A section's absence means it was not recorded, not that it passed.

**`PROTOCOL LOCK`** — the conditions, recorded before any measurement so a result cannot be reinterpreted afterward. Includes protocol name and harness, harness git revision, server config, instance, endpoint, served model id, rep count, start time, the full benchmark environment with `[OVERRIDDEN by --profile]` marked, the prompt profile, and the accuracy-gate verdict.

The lock reports two input sizes:

| Line | Means |
|---|---|
| `raw in` | The prompt text alone, measured for this run's tokenizer. Not what the server counts. |
| `wire in` | That text with the model's chat template applied, which is what the server received and billed. **Quote this as the input size.** |

The difference can be substantial: 9 raw tokens become 21 on the wire for GLM-5.2 and 38 for Qwen2.5. Both values come from [`docs/prompt_tokens/`](../prompt_tokens/) and require `--tokenizer`; without it, the line states that the size was not measured rather than estimating one.

A run with per-pod accounting on (`--pod-accounting` or `--spread-pods` on `measure`, or `--pod-endpoints` on `measure-local`, on a throughput-harness protocol) adds two lock lines. A default run writes neither, so a file without them was Service-routed.

| Line | Means |
|---|---|
| `routing` | `service` when requests went through the Service, or `pods (<N> endpoints, workers round-robin)` under `--spread-pods`. |
| `pod accounting` | `on (<N> endpoints)`, the number of pods whose counters were read. It has no `off` form. |

A `--images` run changes the lock in the three places below. It adds a fourth line, `context check`, when the server reports no `max_model_len`. A text run writes none of them. The `images` line names the setting, for example `synthetic (--images 1 --image-size 512x384)`, and the filename carries `img<N>x<W>x<H>` before the protocol.

| Line | Means |
|---|---|
| `images` | In the profile block: how many images each prompt carries, their size and format, and that each image's last pixel row is stamped per request. |
| `wire in` | Gains `(text only; image tokens in IMAGE INPUT)`, because the recorded counts cover the profile's text alone. |
| `image probe` | After `accuracy gate`: `PASSED`, the number of distinct prompts probed, and the per-request text and image token medians the server counted. |
| `context check` | After `image probe`, only when the server's `/v1/models` card has no `max_model_len`: `skipped (server reports no max_model_len)`. |

Before rep 1, the image probe sends each distinct prompt twice with `max_tokens` 1: once with its image, and once as its text twin, the same messages without the image part. If the server rejects either request, or counts fewer than `IMAGE_MIN_TOKENS` (64) image tokens per image, the run stops with exit 1 before rep 1 and writes no file. The message gives the server's reason, the counts it saw, and the recipe settings to check: `--limit-mm-per-prompt` must allow at least the `--images` count, and the recipe must not pass `--language-model-only`.

After the probe, if the longest probed request plus the output cap exceeds the `max_model_len` the server reports, the run stops with exit 1 and `CONTEXT OVERFLOW`, and writes no file.

**`AGGREGATE over N/N successful reps`** — the headline table, reporting medians across reps. Closed-loop protocols sweep concurrency `[1, 8, 32, 128, 256, 512]`. `tokens_per_sec` counts **output** tokens only.

**`ACHIEVED IN-FLIGHT DEPTH`** — requested concurrency against what was actually applied, time-averaged. A level that never reached its requested depth did not measure the concurrency its label states.

**`PER-POD BALANCE`** — present only when per-pod accounting ran (see the lock lines above). It shows how each level's work split across the pods behind the Service, from each pod's vLLM counters (`vllm:generation_tokens_total`, and `vllm:request_success_total` without aborts) read before and after the level, outside the measured window. Every row starts with `conc=<level>` and the rep, then:

| Field | Means |
|---|---|
| `routing` | `service` or `pods`, as in the lock. |
| `pods` / `expected_active` / `active` | Pods read; pods that should have served work, `min(concurrency, pods)`; pods that served any. |
| `request_spread` / `token_spread` | Busiest over least busy among the expected-active pods, for completed requests and output tokens. `-` when no spread can be given. |
| `read_s` | Seconds the level's counter reads took. This is idle time between levels, not part of any measured figure. |
| `verdict` / `reason` | One of the verdicts below, and why. `-` when there is nothing to add. |

| Verdict | Means |
|---|---|
| `ok` | The output-token spread is at most `POD_SPREAD_LIMIT` (1.25), and every expected pod served work. |
| `IMBALANCED` | The token spread is above 1.25 (`token_spread>1.25`), or a pod that should have been active served nothing under Service routing (`idle_pods:<n>`). The busiest pod set the level's end time. This is a finding, not a fault, and the run still exits 0. |
| `INVALID` | The counters cannot be trusted, so no spread is given. Reasons: `pod_unreachable:<name>` (a read failed, and the pod is not read again that rep), `missing_counter`, `counter_reset:<name>` (a counter went down, as on a restart), `counters_short` or `counters_over` (the pods' request total differs from the client's success count), `tokens_mismatch` (their token total differs from the client's by more than 1%), `idle_pods:<n>` under pod routing, or `accounting_error:<type>`. The run exits 1 after writing the file. |
| `few-requests` | Fewer than `POD_MIN_REQUESTS` (8) requests per expected pod, too few for a verdict. |
| `single-pod` | Only one pod was read, so there is no spread. |

`IMBALANCED` and `INVALID` rows are repeated as warnings at the end of the section and printed as `WARN` lines. They never exclude a rep, and they stay out of `VARIANCE / VALIDITY WARNINGS`. A `per-pod raw values` list follows the rows, with each pod's `requests`, `output_tokens`, `tokens_per_sec` and `aborted` per level per rep.

**`IMAGE INPUT`** — present only for a `--images` run, between `PER-POD BALANCE` and `MEASURED TOKEN SHAPE`. It reports the probe's server-counted `text tokens` (the text twin, chat template included), `image tokens` (with image minus text twin) and `total tokens`, each as median, min and max, and notes that the accuracy gate scores text-only GSM8K and does not exercise the image path. Then each level has one row that starts with `conc=<level>`:

| Verdict | Means |
|---|---|
| `ok` | The level's lowest server-counted `input_min` across the aggregated reps is at least the probe's smallest total. Open-loop levels report only a median, so `server_qps` compares `input_median` and catches only systematic drops. |
| `IMAGE_DROPPED` | The level's input fell below the probe's smallest total, so a request reached the model without its image. The row is repeated as a warning at the end of the section and printed as a `WARN` line, outside `VARIANCE / VALIDITY WARNINGS`. The run exits 1 after writing the file. |

**`MEASURED TOKEN SHAPE`** — server-counted input sizes per level, including the chat template. This is the evidence behind `wire in`. For a `--images` run the input also includes the image tokens, and the section says so in one extra line.

**`REQUEST SUCCESS`** — per level, per rep. Below 95% success, a level is unusable. A transport failure means the client's connection dropped, as distinct from the server failing.

**`per-rep raw values`** — every rep behind every median, so the spread is visible alongside the summary figure.

**`LATENCY (streaming)`** — present on throughput protocols. This is a **separate measurement** from a second streaming pass, because a non-streaming run cannot observe TTFT, TPOT, or ITL. It covers different requests than the table above, so read the two side by side rather than as one row. `--no-latency` skips it.

**`VARIANCE / VALIDITY WARNINGS`** — every cell whose spread exceeds 10% of its median, named individually. A long list is common at p99 and indicates variance in the measurement rather than a failed run.

**`SERVER PROVENANCE`** — NCCL transport, KV cache sizing, and GPU topology read from the serving pod, so a result can show how the server was configured. When provenance could not be captured, the file records that with a `not captured — …` line. `--no-provenance` is the explicit opt-out.

## Other output you may produce here

Not everything measured is a suite run, and the following do not follow the format above:

- **NCCL microbenchmarks** from [`experiments/`](../../experiments/) report `busbw` in GB/s, measuring the interconnect with no model and no vLLM stack. Their numbers are not comparable to tokens/sec.
- **Nsight Systems breakdowns** show where step time goes — the split across GEMM, the NCCL collective, attention, and sampling — rather than how much throughput was achieved. See the README's Profiling section.
- **Bare harness output.** `harness-throughput`, `harness-latency`, and `harness-arrival-rate` print to stdout. Reading them there is fine; capturing them into this directory is not, for the reason above.

The written reports that interpret these results are gitignored as well; [`docs/reports/README.md`](../reports/README.md) documents that format. The recipes that produced them are tracked, in [`vllm-recipes/`](../../vllm-recipes/).
