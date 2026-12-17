# v0.4.1 · Qwen4 TP4 DFlash2 and adaptive inference

This release adds experimental Qwen4-35B-A3B native MTP4, DFlash2-7,
adaptive MTP4/DF2 and up to eight TP4 text requests to the public Engine,
OpenAI/Anthropic server and WebUI/PyQt/TUI launchers. Four NVLink-connected
V100-SXM2 16 GB cards are the measured DF2 target. TP2 DF2/adaptive is future work.

## Recommended configuration

Fresh WebUI, PyQt and TUI settings select **TP4 MTP4** for a compatible
FC32 container with BF16 target head, W8 MTP head, embedded bound index and
offline MoE controls. Set `NINFER_35B_ARTIFACT` to its path or place
`model-bf16-fc32-index.ninfer` or `model-bf16-fc32-index-df2.ninfer` under
`models/`. The native profile uses greedy text, one request, 1,048,576 INT8
group-64 KV tokens, chunk 4096, a 30K reasoning budget and prefix reuse on.
The older public FC32 file alone lacks the required index. Saved settings
remain unchanged.

For the W16 DF2 companion container, the default is **35B → TP4 W16 / DF2-7**.
It uses TP4, one request, complete
262144-token INT8 group-64 KV, chunk4096, CUDA Graphs, greedy sampling,
seven native DF2 drafts, full draft vocabulary, short dense attention,
row prefill and long-context DF2 verification. Reasoning defaults to a
30000-token budget, after which the model continues its answer. Benchmark
requests explicitly disable reasoning.

The long-context flag is opt-in in Engine/CLI and enabled by the recommended
launcher preset. It changes floating-point reduction and selection arithmetic;
row prefill also can change outputs. Short dense attention applies only to
eligible short contexts; complete history remains available after the sparse
transition. These are numerical profiles, not claims of lossless acceleration.

Single-request `tp4-adaptive` uses ordinary sparse decode and row prefill off.
`tp4-dflash7-c8` and `tp4-adaptive-c8` reserve 4096 tokens per lane with chunk2048;
they enable row prefill, and only fixed DF2 enables short dense attention.
They do not imply eight simultaneous 1M contexts. DF2/adaptive is text-only
and supports prefix reuse. Complete-GPU-KV None/MTP supports prefix reuse,
including supported Vision requests. RAM-KV does not gain this reuse.

### Prefix tree in v0.4.1

The three starred presets are full-speed MTP4, fixed DF2-7 and adaptive
`tp4-adaptive-frozen` (FC32 with embedded DF2, 256K, phase selection).
Regenerate a preset to replace old saved cache settings. WebUI deployments
can supply a separate path per preset, for example
`NINFER_35B_ARTIFACT_TP4_DFLASH7`, `NINFER_35B_ARTIFACT_TP4_MTP4_FROZEN`
and `NINFER_35B_ARTIFACT_TP4_ADAPTIVE_FROZEN`.

For images select full-speed MTP4 and enable Vision. DF2 and adaptive remain text-only.
The CPU or GPU encoder caches up to 128 MiB of final BF16 embeddings in host RAM,
keyed by media digest, type and grid. A changed prompt can reuse these rows even
when its token prefix misses. Only model prefix hits count toward cached tokens.

The engine restores the longest compatible saved prefill checkpoint per lane.
Generated continuations are not archived as new checkpoints. MTP lookahead
must match. Only restored tokens count as hits. On a fork, packed KV and
attention index data are copied to host memory. DF2 also retains its draft ring.
The default 384000-token history budget is divided among lanes. FIFO eviction
charges each archived path in 64-token pages, including shared prefixes.
Over-budget paths cannot be archived. The budget does not limit process RSS.
Use `--prefix-cache-tokens 0` for current-path reuse only or
`--no-prefix-reuse` for cold requests. Prior benchmark figures below used
their stated cache settings.

## Model acquisition and conversion

Weights are separate from the release package. The public
[converted model repository](https://huggingface.co/tuxjhtd/Qwen4-35B-A3B-NVFP4-NInfer)
currently contains an older **FC32 MTP artifact, without a DF2 companion**.
It cannot run the recommended DF2 profile. Do not substitute that file for the
companion-bearing model in these measurements.

To produce the recommended container, obtain the
[RadixArk NVFP4 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
and [native DFlash2 companion](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).

Run from the source checkout with Python3.11, NumPy and PyTorch with BF16/FP8
CPU tensor support. `TARGET` and `COMPANION` below are local checkpoint directories:

```bash
python -m tools.convert.qwen4_35b_a3b.convert --model "$TARGET" --out native.ninfer
python -m tools.convert.qwen4_35b_a3b.w8g128 native.ninfer packed.ninfer \
  --tile-main-projections --pack-w13 --pack-mtp-w2
python -m tools.convert.qwen4_35b_a3b.hcx_w16 packed.ninfer w16.ninfer
python -m tools.convert.qwen4_35b_a3b.dflash2 attach \
  w16.ninfer "$COMPANION" qwen4_35b_a3b_df2_fp8.ninfer --profile fp8-projections-v1
```

The W16 step uses filesystem reflinks. Keep intermediate files on the same
reflink-capable filesystem and allow space for the target and combined container.
FP8 companion conversion records its error in the adjacent `.conversion.json`;
target NVFP4 codes/scales remain unchanged. This profile uses a W8 target head,
not the optional BF16 target-head conversion or FC32 correction. No new training
is performed. Set `NINFER_35B_ARTIFACT` or select the resulting file in the UI.

The Linux package can start it directly:

```bash
./bin/ninfer-serve /path/to/qwen4_35b_a3b_df2_fp8.ninfer \
  --tp 4 --devices 0,1,2,3 --max-context 262144 --kv-capacity 262144 \
  --kv-dtype int8 --prefill-chunk 4096 --max-concurrency 1 \
  --spec dflash --draft-tokens 7 --greedy \
  --volta-fast-decode --qwen4-hcx-w16 --qwen4-short-dense-attention \
  --qwen4-df2-row-prefill --qwen4-df2-long-context --thinking-budget 30000
```

Use `--help` for API bind/port and request limits. The [Docker instructions](docker.md#qwen4-35b-a3b)
show how to mount the same container and select the same launcher preset.

## Same-host throughput matrix

The new release matrix compares NInfer MTP4, fixed DF2-7 and adaptive against
1Cat1.6.1 MTP4 and DF2-7 at actual2048/85000 input tokens. All use TP4/C1,
chunk 4096, greedy sampling, thinking off and no prefix reuse. Optimized NInfer MTP4 reserves 1,048,576 tokens. All other cells reserve 262,144.
Each length/method has a separate513-output warmup; each task has one measured
513-output request, timing512 committed tokens after first publication.
EOS is ignored: these cells measure decode throughput, not completed-task
accuracy. Tasks cover code, Chinese writing, translation, logic, JSONL, AIME,
arithmetic, multilingual writing and a mixed writing/code opening.

The optimized MTP4 and adaptive columns use FC32 with the embedded index,
short dense attention and long MTP verification. Adaptive also has the DF2 companion.
Fixed DF2 uses the W16 container, row prefill, short dense attention and long DF2 verification.
1Cat enables short dense attention and its parallel prefill paths. The disabled
control uses W16 on all NInfer columns and disables short dense attention, row
prefill and optional long profiles. Changes in weights and settings mean that
the two matrices cannot isolate the cost of any single option.
NInfer uses INT8-G64 target KV and 1Cat uses FP16 KV. Outputs can differ.

Across all nine tasks, dividing total timed tokens by summed decode time gives
**467.55 tok/s for DF2 at 2K** and **388.34 tok/s for adaptive at 85K**, the
fastest aggregates at each length. At 85K the median first token took 10.38 s
for NInfer DF2 and 8.47 s for 1Cat DF2.

The 1Cat 1.6.1+cu128 source predicts the following defaults for Qwen4-35B-A3B
ModelOpt on four NVLink V100 16 GB GPUs with FP16 execution and PP1.
The matrix explicitly overrides the switches in both runs. Separate XHigh launches with an empty kernel configuration confirmed
all four resolved values for each method.

| 1Cat kernel setting | MTP4 | DF2-7 |
| --- | --- | --- |
| `qsa_dense_short_context` | off | on |
| `layer_execution.hc_prefill_sequence_parallel` | on | on |
| `layer_execution.hc_prefill_peer_norm` | on | on |
| `sm70_sparse.qsa_prefill_tp_rows` | on | on |

In the installed vLLM package, `config/kernel.py` initializes short dense
attention to false. The compact Qwen4 DFlash branch of
`sm70_profiles/auto_profile.py` enables it. The prefill phase in
`model_executor/models/runtime_defaults.py` enables the other three unset
options. Thus the enabled column matches these four DF2 defaults, while
neither MTP column uses the predicted default combination.

With optional paths disabled, 1Cat DF2 recorded 631.1 / 602.8 tok/s on code,
above its enabled 604.1 / 516.7. At 85K that control also exceeded NInfer
DF2's enabled 581.8. Each cell has one run, so the chart alone cannot
establish the cause of this change.

![Enabled decode matrix](assets/qwen4-tp4/decode-on.svg)

![Disabled decode matrix](assets/qwen4-tp4/decode-off.svg)

![Enabled cold TTFT](assets/qwen4-tp4/ttft-on.svg)

![Disabled cold TTFT](assets/qwen4-tp4/ttft-off.svg)

Cold TTFT includes request Engine work but excludes model loading. It is not
HTTP/network TTFT. The latency report below separately includes those layers.
Machine-readable [enabled](assets/qwen4-tp4/decode-on.json) and
[disabled](assets/qwen4-tp4/decode-off.json) reports retain counters, output
digests and settings; [exact prompt IDs](assets/qwen4-tp4/workload.json.gz) are
shared between methods. Reproduce using `ninfer_qwen4_draft_selection_bench`,
`tools/v100/bench_qwen4_1cat.py` and `tools/v100/plot_qwen4_matrix.py`.

## Repeated code controls and quality

Separate repeated controls of the integrated DF2 profile measure:

| Workload | NInfer DF2-7 tok/s | 1Cat1.6.1 DF2-7 tok/s |
| --- | ---: | ---: |
| Code2K | 728.549 | 590.711 |
| Code85K | 573.489 | 545.619 |
| JSONL85K | 908.227 | 928.736 |

NInfer code repetitions are728.484/728.614 at2K and
578.596/564.221/577.882 at85K; JSONL repetitions are
912.273/902.830/909.630. Rates divide all timed tokens by summed wall time.
These repeated controls and the single-run nine-task matrix are separate measurements.

The retained single-request DF2 numerical profile scored **19/20** on the
frozen GPQA subset (XHigh, greedy,30K reasoning cap) and completed real DSH
with **31 streams,47 actual tools,63687 maximum input tokens**. The exact
selector update preserves all513 measured IDs and speculative counters on
code2K/85K and JSONL85K; it does not claim a newly rerun GPQA score.
Independent FP64/exact top512 gates cover causality, ties, fragmented pages,
changed-input Graphs and positions near1M. Full actual85K accepted0..8,
rejected suffix and eager/Graph chronological-state/logit checks pass with
zero compared logit L2 error. These checks **do not qualify model quality at1M**.
The recommended profile reserves256K, not1M.

## MTP provenance and rejected candidates

The current native `tp4-mtp4-frozen` build measured **607.75 / 546.20 tok/s**
over two warmed code repetitions per length. All 513 IDs and acceptance counters
match the archived controls. The fresh GPQA subset scored **19/20** with XHigh,
greedy sampling, 30K thinking and 128K total output. Only item 147 missed.
No answer failed parsing or hit the total limit.

The same build completed three real DSH tasks across 34 streams with 48 tool
calls, 48 matching result IDs, zero unknown tools and zero tool errors.
All seven extra result events were verified as middle-pruned replays.
Six tool requests reached at least 60K input, peaking at 69,353.
One final explanation confused a missing filesystem path with an undeclared
JSON property. This evidence covers native MTP4 only. Semantic quality at 1M remains unverified.


The frozen historical `owned-long-qsa-image` binary and `owned-controls`
artifact reproduce **601.611/542.349 tok/s** at actual code2K/85K, with
1M capacity and chunk4096. Its quality record is GPQA19/20 and realDSH
44 streams/59 tools. It is a separate historical profile, not this release's
current-source MTP default or the DF2 artifact. It contains a certified BF16
target head, offline controls and three FC32 draft correction objects despite
its non-FC W16 identity. The archived binder activates those objects; proposal
gains are1.0153052/1.0133758/1.0131961. Do not attribute that result to a
BF16-head-only restoration. No training was performed in this release phase.

Two current-source long-MTP candidates are rejected for delivery:

| Candidate | Code2K /85K tok/s | GPQA | Real DSH |
| --- | ---: | ---: | --- |
| W8 target, long MTP4 | 572.857 /490.149 | 17/20 | Not run after GPQA failure |
| BF16 target, separate W8 MTP head, offline controls, no FC32 | 569.227 /485.371 | 19/20 | Failed:3 unregistered `Read` calls and invalid arguments |

The second DSH run has59 streams/90 tools, maximum input68383 and18 tool
requests above60K. Operator/state gates pass, but that does not override the
behavioral failure. Neither candidate inherits the historical qualification,
and neither is used for the recommended preset. Ordinary MTP in the disabled matrix
is a control, with long-MTP experiments off.

## Phase selection in v0.4.0

The `tp4-adaptive-frozen` preset defaults to `phase`. It uses MTP4 for
reasoning and switches to DF2 after the committed closing token. Choose
`phase-probe` to sample DF2 during high-yield reasoning. Both require
the indexed FC32 model with offline controls and embedded DF2, TP4/C1,
262144 INT8-G64 KV, chunk 4096 and greedy text. The public older FC32
artifact lacks these resources. The W16 DF2 conversion above is separate.

| Policy | GPQA subset | DSH streams | Tool calls | Peak input | Tool errors |
|---|---:|---:|---:|---:|---:|
| phase | 19/20 | 28 | 44 | 66,584 | 0 |
| phase-probe (512) | 19/20 | 47 | 61 | 64,872 | 0 |

Both missed item 147 with XHigh, a 30K thinking cap and a 128K total limit.
All result IDs matched. Both explanations of a nonexistent file path relied
on an argument about undeclared JSON properties. Tool execution succeeded
but the explanation was incomplete.

![Phase release matrix](assets/qwen4-tp4/phase.png)

Each method ran the same four prompts once with XHigh, a 32768 token limit,
no reasoning cap, no prefix reuse and a 513-token warmup on the first prompt.
All eight reached the first chat turn end. The Python task allocates cents
and the C++ task implements a blocking queue. Request time includes prefill.
The probe setting improved Python 2K decode but took longer on both 85K tasks.
The original nine-task matrix uses the earlier throughput policy.
[Results](assets/qwen4-tp4/phase.json) · [Inputs](assets/qwen4-tp4/phase-inputs.json.gz)

## XHigh code matrix

![XHigh code](assets/qwen4-tp4/xhigh-code.svg)

The selected Python task allocates integer cents by largest remainder with stable
ties. The 85K case was chosen because MTP4 was faster during reasoning and DF2
was faster for code. This is a crossover example, not a workload average.
All responses ended naturally. Probe 2048 at 85K failed one generated test. The other responses passed their own 15 tests.
These tests do not establish independent functional correctness.

| Input | Method | Reasoning tok/s | Answer tok/s | Decode tok/s | Output | Request s | Probes | Switches |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2048 | MTP4 | 443.1 | 497.7 | 454.5 | 6436 | 14.68 | 0 | 0 |
| 2048 | DF2-7 | 518.5 | 787.3 | 549.9 | 8878 | 16.40 | 0 | 0 |
| 2048 | Adaptive | 431.2 | 695.6 | 472.2 | 6436 | 14.01 | 0 | 1 |
| 2048 | Phase | 437.6 | 697.7 | 478.4 | 6436 | 13.83 | 0 | 1 |
| 2048 | Probe 512 | 460.4 | 722.2 | 502.0 | 6436 | 13.20 | 36 | 7 |
| 2048 | Probe 2048 | 437.6 | 722.6 | 480.9 | 6436 | 13.76 | 12 | 3 |
| 85000 | MTP4 | 491.5 | 627.7 | 513.1 | 7730 | 27.57 | 0 | 0 |
| 85000 | DF2-7 | 457.9 | 834.3 | 487.0 | 11430 | 34.14 | 0 | 0 |
| 85000 | Adaptive | 475.9 | 696.7 | 507.6 | 7750 | 27.87 | 0 | 1 |
| 85000 | Phase | 483.1 | 714.0 | 515.9 | 7750 | 27.62 | 0 | 1 |
| 85000 | Probe 512 | 479.5 | 691.6 | 513.4 | 8464 | 29.10 | 72 | 13 |
| 85000 | Probe 2048 | 471.1 | 691.8 | 506.4 | 7299 | 27.01 | 24 | 5 |

All use 262144 capacity, chunk 4096, TP4/C1, INT8-G64 KV, greedy XHigh,
a 32768 output ceiling, no separate reasoning cap and no prefix reuse.
The 513-token warmup uses the first prompt. Each input runs once per method.
Decode excludes the first token. Reasoning includes the entire round containing
the committed closing marker. Answer time is the remainder of decode wall time.
Request seconds include prefill. The FC32 adaptive path maintains both histories
and does not reproduce standalone W16 DF2 arithmetic. Adaptive is the earlier throughput policy. Phase stops MTP alignment after
reasoning and preserves both earlier adaptive output sequences on this task.
The 85K Phase decode rate is close to MTP4, with similar wall time.
Probe 512 was fastest by request time at 2K. Both probe intervals changed
the 85K answer. Probe 2048 sorted negative products modulo the denominator
and misallocated a remainder cent. Keep the 512 default for probing.
Timing decisions can change continuations. The two default-interval quality checks are reported above.

[Exact prompts](assets/qwen4-tp4/xhigh-code.json.gz) · [Measurements](assets/qwen4-tp4/xhigh-code.json)

## Adaptive full completions

A 2048-token prompt requests Chinese writing followed by Python implementation
and tests. With optional dense and row paths disabled, all three NInfer modes
emit the same 6992 IDs through model stop. Two runs measure DF2-7 at
497.5/498.5 tok/s, MTP4 at 383.9/385.9 and adaptive at 507.9/511.4.
Public timers include all probe and state-alignment costs.

On a separate 1256-token Chinese story completion, MTP4 is fastest at 267.6 tok/s,
versus 230.7 for DF2 and 249.6 for adaptive. Adaptive currently trades probe cost
for responsiveness; it is not always the fastest mode. These two prompts do not
establish general quality or speed ordering.

## Eight active TP4 requests

The retained full-eight-active decode mean is 1604.49 tok/s (SD 0.96), versus
1565.80 (SD 14.51) for the same-host 1Cat 1.6.1 control. Whole-batch throughput,
including prefill and the tail, remains 861.27 versus 901.76 tok/s. The full-eight
interval contains 3787/4096 NInfer timed tokens and 3287/4096 1Cat tokens;
the interval boundaries differ. This is a full-load decode lead, not a whole-batch
throughput lead. The tests retain separate lane histories and exercise mixed
accepted lengths, cancellation and reuse. The single-request quality record below does not qualify eight concurrent
requests or adaptive selection as equal-quality configurations.

## Prefill

The retained row-prefill, Page4 and projection changes measure 8309 tok/s at
actual 2K and 8050 at 85K on the saved code fixtures, versus 7774 and 6743 before
these changes. The 65-ID continuations for those fixtures match. This does not
establish universal output equality. The cold TTFT matrix above compares the
current combination against 1Cat directly.

## Prefix reuse latency

The retained cache change reuses the exact GDN prefill state in the reserved
slot0 and combines per-layer snapshot transfers into two pitched copies per
rank. It adds no resident GPU or host memory and changes no numerical operands.
It applies to complete-GPU-KV None/MTP and supported Vision; DF2/adaptive and
RAM-KV retain their existing cache behavior.

On the same four-card host, MTP4 full proposal head, W16/Fast, INT8-G64 KV,
262144 capacity, chunk 1024, greedy four-token output, two warmup cycles and
20 repetitions per case give these median first-nonempty-SSE latencies:

| Newly computed input | LAN before / after, ms | Server loopback before / after, ms |
| ---: | ---: | ---: |
| 0 | 26.811 / 15.750 | 13.368 / 1.945 |
| 100 | 129.587 / 94.877 | 114.873 / 80.065 |
| 500 | 226.208 / 193.286 | 206.455 / 173.137 |
| 1000 | 357.330 / 317.416 | 324.767 / 291.521 |

Full reuse hits 1043 prompt tokens. Added-input cases restore the 1024-token
checkpoint and compute exactly the indicated suffix. LAN includes the client,
HTTP/SSE, tokenization, queue, Engine work and network. Runs are sequential;
network and host scheduling noise remain. They do not isolate every saved
millisecond to a kernel. A raw Engine fixture has medians 11.249→0.676ms,
112.037→105.457ms, 207.949→199.912ms and 325.902→316.786ms respectively.
The per-tensor original snapshot-save median is 52.46ms; combined copies
measure 46.75ms in this run. The remembered~56 ms was principally snapshot
saving rather than full-hit restoration.

All 80 paired Engine results have identical output IDs. Sixteen complete saved
images match the independent per-tensor byte oracle. Text eager/Graph checks
cover repeated full hits, append, edits, MTP lookahead, opt-outs, cancellation
and a five-token final chunk followed by bank reuse. Image repeat/append/edit,
add/change-image and text transitions also pass exact IDs/logits/counters.
[Machine-readable latency report](assets/qwen4-tp4/prefix-reuse.json).

## Acknowledgments

- [meglinge](mailto:qh984963655@outlook.com) provided the first four-GPU machine for over a week.
- **胡桃的C137伺服器工坊** provided the second four-GPU machine.

[Buy me a coffee on Afdian](https://afdian.com/a/tuxjhtd).
Implementation references include [1Cat](https://github.com/1CatAI/1Cat-vLLM)
and [M4rkzzz/V1002x2](https://github.com/M4rkzzz/V1002x2); see NOTICE for attribution.
