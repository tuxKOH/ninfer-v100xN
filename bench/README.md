# Benchmarks

`ninfer_bench` measures the complete public `ninfer::Engine` route against a `.ninfer` artifact.
The `bench/ops/` `ninfer_<op>_bench` executables measure central public Op contracts while leaving
implementation selection behind those contracts. Target benchmarks measure Program/model
composition. Correctness and model parity live outside this directory; development rules are in
[`../docs/maintainer/op-development.md`](../docs/maintainer/op-development.md).

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNINFER_BUILD_BENCHMARKS=ON
cmake --build build --parallel --target ninfer_bench
```

## Product benchmark

The benchmark slices exact token counts from `bench/fixtures/bench_corpus.ids`, calls
`Engine::prepare_tokens()`, then calls `Engine::generate()` once for each repetition. It does not
have a private prefill/decode loop and does not call target implementation interfaces.

The matrix contains three independently measured test kinds:

- `pp{P}` prepares `P` tokens and requests one output token. This is the smallest request that runs
  the model; `prefill t/s` is `P / GenerationTimings.prefill_seconds`.
- `tg{G}` prepares a one-token seed outside the reported phase and requests `G+1` output tokens.
  The begin-round token belongs to prefill, leaving exactly `G` tokens in the reported decode
  phase.
- `pp{P}+tg{G}` uses the same `G+1` convention after a `P`-token prefill and reports both phase
  rates from the same generation call.

All benchmark requests use raw output, disable model-default stops, and disable prefix reuse. This
keeps the requested token count exact without adding another generation path. When CUDA Graph is
enabled and the matrix contains decode work, one ordinary public generation request primes the
decode graph before warmups and measured repetitions.

## CLI

`--ram-kv-ratio` matches the server's context:resident policy (default1.7).
Use `--ram-kv-window 131072 --ram-kv-ratio 1` to retain complete occupied KV up
to that cap before retrieval. JSON records the ratio under `config`; the
logical context limit and physical GPU cap remain separate values.

```text
ninfer_bench --weights <artifact.ninfer>
          [--corpus <ids-path>]
          [-p, --n-prompt <list>]
          [-n, --n-gen <list>]
          [-pg, --prompt-gen <P,G;P,G...>]
          [-r, --repetitions <n>] [--warmup <n>]
          [--max-ctx <tokens>] [--prefill-chunk <tokens>]
          [--ram-kv-window <tokens>] [--ram-kv-ratio <1..64>]
          [--kv-dtype <bf16|int8>]
          [--spec <none|mtp|dflash>] [--draft-tokens <n>]
          [--mtp-draft-tokens <0..5>] [--lm-head-draft]
          [--draft-selection <fixed|acceptance|throughput>] [--draft-selection-interval <n>]
          [--device <id>] [--tp <1|2|4>] [--devices <id,...>]
          [--no-cuda-graph] [--profile-measured]
          [--capture-generation]
          [-o, --output <table|json|csv>] [--output-file <path>]
```

With no `-p`, `-n`, or `-pg`, the matrix is `pp512` and `tg128`.

Example:

```bash
./build/bench/ninfer_bench \
  --weights out/qwen3_6_27b.ninfer \
  -p 512,2048 -n 128 -pg '2048,128' -r 5 --warmup 1
```

`bf16` selects BF16 KV storage and `int8` selects INT8 group-64 KV storage. MTP remains available
through `--mtp-draft-tokens`; the generic form is `--spec mtp --draft-tokens K`, and the 27B
DFlash2 route is selected with `--spec dflash --draft-tokens K` (K=1..7). `--lm-head-draft`
selects the optimized proposal head. CUDA Graph decode is enabled by default.

Qwen4 TP4 text may add `--draft-selection acceptance|throughput` to native
`--spec dflash --draft-tokens 7` to measure adaptive selection with native MTP4.
`--draft-selection-interval N` is a positive committed-token probe interval,
default512. `fixed` preserves the selected backend; ordinary MTP still supports
one through five drafts. Reports record `draft_selection` and its interval in
the configuration. Per-repetition and aggregate speculative JSON include
`proposer_order: ["mtp4", "dflash2-7"]`, the corresponding `proposer_rounds`,
`proposer_committed_tokens`, `proposer_wall_seconds`, plus `proposer_switches`
and `selection_probe_rounds`. Seconds include probing, verification and both
histories' maintenance; committed tokens exclude rejected proposals. CSV names
each proposer explicitly. These counters measure scheduling, not answer quality.

`--tp 2 --devices 0,1` selects two-device execution through the same Engine route. The device list
must contain one distinct ordinal per rank; an explicit `--device` must match its first entry.
Schema-v13 JSON records the actual Engine `tp` and ordered `devices` in `environment`, together with
the selected speculative backend and draft window; table, CSV,
and matrix summaries also identify the selected devices. The existing memory summary reports the
primary device, so its byte counts are not the sum across active GPUs. Graph residency also
reports one observed byte count per active rank.

`--capture-generation --output json` preserves each measured repetition's output token IDs,
raw text, and reasoning in `reps[].generation`. Capture happens after generation returns and does
not alter Engine phase timings. The fixed-length request still disables model stops; inspect the
captured IDs and text for EOS or repeated output before interpreting its rate as useful answer
throughput. Warmup and graph-prime outputs are not retained.
`timings.total_seconds - timings.first_token_seconds` measures the request's wall time after its
first output token, including work between Program rounds. Use `G` divided by this interval when
comparing with another engine's wall-time decode measurement; `decode_output_tok_s` uses the
separately accumulated Program decode phase.

`--profile-measured` is a benchmark-only profiler boundary. It requires exactly one selected test
and `-r 1`, synchronizes after warmup, and brackets only the measured repetition with
`cudaProfilerStart/Stop`. Use it with an Nsight Systems `cudaProfilerApi` capture range so artifact
load, graph construction, and warmup do not enter topology counts.

## Stop-aware V100 task probes

`ninfer_v100_task_bench` measures speed through the public Engine using saved exact-token
workload cases and a named GUI configuration. The retained matrix uses QUASAR TP2 devices
0,1, MTP4, full INT8 KV and one active request. Context/KV capacity, prefill chunk, Vision
startup, CUDA Graphs, proposal head and experimental decode switches come from the selected
configuration. Measurements override sampling to greedy with zero presence/frequency penalties
and disable prefix reuse. Input tokens retain the corpus's thinking setting.

```bash
cmake --build build-v100-tp4 --target ninfer_v100_task_bench -j8
build-v100-tp4/bench/ninfer_v100_task_bench \
  /Models/ninfer-V100X2/quasar-v3/qwen3_8_27b_nvfp4.ninfer \
  profiles/bench/other_inputs_20261001/cases.json \
  profiles/bench/quasar-mtp4-speed-20261019/text-long.json \
  tools/v100/configs/defaults.json \
  '无视觉-mtp4-满上下文-长上下文速度优化' all all 30 65536
```

The cases file is an existing local measurement prerequisite. Task and occupancy select cases;
`all all` selects the full matrix, while `structured_jsonl 85000` selects one probe. Each case
receives one full warmup and its saved repetition count. Model-default stopping is enabled.
`decode_tok_s` counts committed output after the first token over request wall time;
`decode_phase_tok_s` retains the Engine phase rate. Reports also record prefill throughput,
first-token latency, total request time, actual token counts and speculative acceptance.
These are speed measurements; the runner does not grade generated answers.

Load, graph priming and warmup are outside measured request timing. The final `REST_SECONDS` and
`REST_MIN_PROMPT_TOKENS` arguments set an idle interval before requests at or above the given
input length, including warmup and measured requests. `30 65536` leaves 30 seconds idle
for 64K/85K inputs and runs shorter inputs without an interval. `0 0` disables it. Idle time
is excluded from request timings and recorded per measurement, including resumed campaigns.
Reports retain the configuration and are atomically replaced and synced after every measured
request. An existing matching report resumes only its missing repetitions; mismatched runtime
profiles are rejected. JSON event lines identify load, graph priming, warmup and measured
requests with UTC epoch and monotonic timestamps. Per-second cumulative Engine counters show
prefill/decode progress without additional CUDA synchronization. Attach the read-only
[`health_log.py`](../tools/v100/health_log.py) collector to the benchmark PID for GPU, host
and workload-thread telemetry.

## Fully cached V100 TTFT

`ninfer_v100_ttft_bench WEIGHTS REPORT CONFIG_LIBRARY PROFILE` measures the public Engine
with exactly 300 prompt tokens, MTP4 and the selected configuration's resident-model settings.
It runs raw-token RAM checkpoints and chat GPU rewrite checkpoints separately, verifies 300
reused tokens and zero computed prefill tokens, and records 15 warmed repetitions per path.
`stream_first_ms` is measured from `generate()` to the first nonempty `OutputSink` delta;
prompt preparation, model load and graph priming are outside this interval. Engine TTFT also
includes the separately recorded preparation time. Requests produce 64 output tokens, with
an additional single-output control. Untimed greedy, single-output and seeded sampled controls
retain IDs, MTP counters and BF16 logits for comparison across builds. Prefix capture is part
of setup; debug logit copies are disabled during timing.

```bash
cmake --build build-v100-tp4 --target ninfer_v100_ttft_bench -j8
build-v100-tp4/bench/ninfer_v100_ttft_bench \
  /Models/ninfer-V100X2/quasar-v3/qwen3_8_27b_nvfp4.ninfer \
  profiles/bench/quasar-cached-ttft-20261019/final.json \
  tools/v100/configs/defaults.json \
  '无视觉-mtp4-满上下文-长上下文速度优化'
```

## Linear Op benchmark

`ninfer_linear_bench` measures only the public pure `linear()` contract. It supports Q4, Q5, Q6,
W8, registered BF16 weights, the registered NVFP4 problems, and the registered FP8 problems.
Existing formats use `--policy a16`; NVFP4 additionally supports `--policy a4`, and
FP8 supports `--policy a8`. Each permission lets the production resolver select the qualified
route for the exact geometry and T. LinearAdd, LinearSwiGLU,
LinearPair, Attention/GDN projections, and sparse MoE remain separate semantic Ops and are not
benchmark modes here.

This is a long-lived public benchmark: every timed and profiled point calls `ninfer::ops::linear`
and lets production dispatch choose the implementation. Candidate crossover work uses a
task-local temporary sweep, puts the winner or boundary in production dispatch, and deletes losing
candidates and temporary controls afterward; private launchers and route forcing do not belong in
this retained benchmark. An Op-scoped Linear qualification uses this benchmark directly and does
not load an artifact or invoke the target, Program, Engine, or round benchmarks documented
elsewhere in this file.

Build the benchmark and measure one exact production point:

```bash
cmake --build build --parallel --target ninfer_linear_bench
./build/bench/ninfer_linear_bench \
  --qtype q4 --policy a16 --n 4096 --k 5120 --t 8
./build/bench/ninfer_linear_bench \
  --qtype nvfp4 --policy a4 --n 14336 --k 5120 --t 1024
./build/bench/ninfer_linear_bench \
  --qtype fp8 --policy a8 --n 14336 --k 5120 --t 1
./build/bench/ninfer_linear_bench \
  --qtype fp8 --policy a8 --n 16384 --k 5120 --t 1024
```

A continuous small-T sweep reuses one packed weight and one maximum-T activation/output
allocation:

```bash
./build/bench/ninfer_linear_bench \
  --qtype q4 --policy a16 --n 4096 --k 5120 \
  --sweep 1:32:1 --csv-out profiles/bench/q4_4096x5120_t1_32.csv
./build/bench/ninfer_linear_bench \
  --qtype q4 --policy a16 --n 3456 --k 1152 \
  --sweep 4:512:4 --csv-out profiles/bench/q4_vision_qkv.csv
```

The registered suites run representative public Linear shapes for one or both exact products.
They are compact performance surveys, not copies of the production selector or numerical test
matrix:

```bash
./build/bench/ninfer_linear_bench --suite qwen3_6_27b
./build/bench/ninfer_linear_bench --suite qwen3_6_35b_a3b
./build/bench/ninfer_linear_bench --suite all
```

When a point group includes `T=1`, `T1_lin_x` reports the calculated ratio
`T * median(T=1) / median(T)`. It is a scaling reference from one public `T=1` benchmark point,
measured with the configured warmup and repetitions; the benchmark never issues T sequential
`T=1` launches as a substitute workload.

For NCU, `--profile` performs setup, warmup, and the L2 flush before enabling the profiler, then
captures exactly one public Linear call. That call may emit one or more production-selected kernel
launches:

```bash
ncu --profile-from-start off --set full \
  ./build/bench/ninfer_linear_bench \
  --qtype q4 --policy a16 --n 4096 --k 5120 --t 8 --profile
```

Every ordinary sample is cold-cache: a 256 MiB L2 eviction write completes before the timed
interval. Reported effective bandwidth uses the encoded weight planes once, one BF16 activation
read, and one BF16 output write. Reported FLOPs are the mathematical `2*N*K*T`; neither metric
copies route-private tile, replay, padding, split, schedule, host-launcher, or kernel-instance
behavior. The fixed RTX 5090 memory reference is `1792 GB/s` DRAM bandwidth. Because `AllowA4` is
a permission rather than an execution-profile label, the long-lived benchmark does not infer or
report private activation compute or Tensor Core utilization. `READ_%` additionally compares the same one-read model
bytes with the measured `1674.5 GB/s` pure-read ceiling from `tools/hbm_bandwidth_probe.cu`; it is
the practical utilization measure for read-dominated points. Physical traffic and instruction
utilization still require NCU.

## Embedding Op benchmark

`ninfer_embedding_bench` measures the four registered quantized public `embedding()` profiles:
Q6 `[248320,5120]`, W8 `[248320,5120]`, W8 `[248320,2048]`, and row-scaled FP8
`[248320,5120]`. With no token override, each profile enumerates its exact aggregate Decode domain
for `B=1..8`: the three D=5120 profiles cover ordinary Decode and MTP through `T=48`, while
W8/D=2048 additionally covers DFlash through `T=128`.

Each interval contains one public Op call and receives one 256 MiB L2 eviction before timing; the
eviction itself is excluded. Effective bandwidth counts the selected encoded rows, their scales,
the I32 ids, and BF16 output once, and `READ_%` uses the measured RTX 5090 sustained-read reference.
There are no repeated-T=1 comparisons, private launchers, forced routes, candidate kernels, or
copied controls in this benchmark.

```bash
cmake --build build --parallel --target ninfer_embedding_bench
./build/bench/ninfer_embedding_bench --profile q6-d5120 --warmup 10 --repeat 61
./build/bench/ninfer_embedding_bench --profile w8-d5120 --warmup 10 --repeat 61
./build/bench/ninfer_embedding_bench --profile w8-d2048 --warmup 10 --repeat 61
./build/bench/ninfer_embedding_bench --profile fp8-d5120 --warmup 10 --repeat 61
./build/bench/ninfer_embedding_bench \
  --profile w8-d2048 --tokens 1,6,7,16,128 --warmup 10 --repeat 61 --csv
```

## GDN control-projection Op benchmark

`ninfer_gdn_gating_proj_bench` measures the registered BF16 control projection. With
`--norm-control`, it measures the complete 27B two-weight RMSNorm/control contract; adding `--35b`
selects the 35B contiguous-parent form. `--candidate auto` uses production dispatch;
`--candidate composed` is the explicit RMSNorm-plus-control comparison. Every row reports the
selected route and transient workspace after a 256 MiB L2 flush.

```bash
cmake --build build --parallel --target ninfer_gdn_gating_proj_bench
./build/bench/ninfer_gdn_gating_proj_bench \
  --norm-control --candidate auto \
  -p 1,2,3,4,5,6,8,16,32,48 --warmup 10 --repeat 200
./build/bench/ninfer_gdn_gating_proj_bench \
  --35b --norm-control --candidate auto \
  -p 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 --warmup 10 --repeat 200
./build/bench/ninfer_gdn_gating_proj_bench \
  --35b --norm-control --candidate composed \
  -p 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 --warmup 10 --repeat 200
```

## Gated DeltaNet Op benchmark

`ninfer_gated_delta_net_bench` measures the BF16 Gated DeltaNet contract with state/head dimension
128, production Q/K normalization, and any positive, divisible `value_heads >= qk_heads` mapping.
Running/chunked modes use batch 1; snapshot mode accepts exact `B=1..8` and optional mixed valid
prefixes. Every measurement is a CUDA Graph replay preceded by a 256 MiB L2 flush outside the timed
interval.

`--running` measures the public running-state entry across recurrent-only, complete 64-token
chunks, and chunked-plus-recurrent-tail routes. `--snapshot` measures the snapshot entry over the
production `W=1..16` batch range; `--qk-norm composed` retains the B=1 two-L2Norm comparison.
`--chunked-only` measures the complete pre-normalized BF16 pipeline through the public Op. Adding
`--breakdown` reports isolated `prepare_wy_wu`, `state_passing`, and `output` stage timings. These
three intrinsic algorithm stages are the benchmark's sole private-launcher exception; the complete
pipeline and every other mode remain public-contract calls.
`stage_share_pct` partitions the sum of isolated-stage medians. Each isolated stage receives its own
cold-L2 flush, so `relative_to_e2e_pct` is informative but is not an additive partition of the
pipeline latency.

`logical_bytes` and `logical_gbps` count each contract-visible tensor and state transfer once.
`traffic_bytes` and `traffic_gbps` instead sum one full tensor extent for every kernel input and
output in the selected implementation. This includes repeated consumption by different kernels,
the composed or public chunked Q/K-normalization intermediates, and every producer/consumer access
to chunked `g_cumsum`, W, U, `v_new`, and `h_chunk`. `intermediate_traffic_bytes` isolates those
normalization and chunked-workspace accesses. These deterministic byte counts describe
implementation-level tensor traffic; physical DRAM/L2 sectors and cache reuse still require NCU.

```bash
cmake --build build --parallel --target ninfer_gated_delta_net_bench ninfer_gdn_layer_bench
./build/bench/ninfer_gated_delta_net_bench \
  --running --value-heads 32 --sweep --warmup 20 --repeat 100 --csv
./build/bench/ninfer_gated_delta_net_bench \
  --snapshot --value-heads 32 --qk-norm fused --warmup 20 --repeat 100 --csv
./build/bench/ninfer_gated_delta_net_bench \
  --chunked-only --value-heads 32 --tokens 1024 --breakdown \
  --warmup 20 --repeat 100
./build/bench/ninfer_gdn_layer_bench \
  --t-sweep 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --route fused --norm-control fused --qk-norm fused --warmup 20 --repeat 500
```

## GDN input-projection Op benchmark

`ninfer_gdn_input_proj_bench` measures all registered public `gdn_input_proj` forms: the 27B
Q4/Q5 two-parent projection, the 35B W8 single-parent projection, and the 27B NVFP4 or row-scaled
FP8 single-parent projection under its admitted policies. Every timed and profiled point is exactly
one public Op call. Single-parent workspace is queried and allocated through the public capacity
entry before timing; the benchmark has no private launchers, route controls, or candidate mode.

Cold cache is the primary model-layer condition. Reported logical traffic counts encoded weights
once, BF16 input once, and QKV/Z outputs once. FLOPs describe the complete registered projection.
The benchmark reports caller policy rather than inferring a private activation-compute route.

```bash
cmake --build build --parallel --target ninfer_gdn_input_proj_bench
./build/bench/ninfer_gdn_input_proj_bench \
  --format all --tokens 1,2,4,8,12,16,32,64,128,256,512,1024 \
  --cache cold --warmup 5 --repeat 30 \
  --csv-out profiles/bench/gdn_input_proj.csv
./build/bench/ninfer_gdn_input_proj_bench \
  --format nvfp4 --nvfp4-policy a4 --tokens 1024 --cache cold --profile
./build/bench/ninfer_gdn_input_proj_bench \
  --format fp8 --fp8-policy a8 --tokens 1,2,3,4,5,6,7,8 --cache cold
```

## GDN input projection/convolution Snapshot/Record Op benchmark

`ninfer_gdn_input_proj_conv_snapshot_bench` measures the public Qwen3.6/Qwen3.8 Q4/Q5, NVFP4,
row-scaled FP8, and W8 `gdn_input_proj_conv_snapshot` / `gdn_input_proj_conv_record` forms for exact
`B=1..8`. The timed body is exactly one complete public Op call; the benchmark does not include
private launchers, candidate selection, duplicated compositions, or route labels. Its default
`T=1..6` sweep is the production MTP verification interval; Record begins at `T=2`.
`--form snapshot|record|both` selects the semantic form. NVFP4 accepts public `a16`/`a4`, while FP8
accepts `a16`/`a8`; the reported profile names caller policy, not a private resolved route.

CUDA Graph replay is the default execution mode. The graph contains external timing event nodes
around the complete Op body, while L2 eviction stays outside the timed interval. Cold-cache results
model successive model layers with distinct weights and are the authoritative comparison; warm
results make launch and cache effects visible. The initial state occupies a slot disjoint from all
published snapshot slots, so repeated replay does not introduce a benchmark-only state reset.

```bash
cmake --build build --parallel --target ninfer_gdn_input_proj_conv_snapshot_bench
./build/bench/ninfer_gdn_input_proj_conv_snapshot_bench \
  --format q4q5 --sweep 1:6 --execution graph --cache both \
  --warmup 10 --repeat 100 \
  --csv-out profiles/bench/gdn_input_proj_conv_snapshot.csv
./build/bench/ninfer_gdn_input_proj_conv_snapshot_bench \
  --format nvfp4 --nvfp4-policy a4 --sweep 1:17 \
  --execution graph --cache cold --warmup 10 --repeat 100
./build/bench/ninfer_gdn_input_proj_conv_snapshot_bench \
  --format w8 --tokens 16 --batch 8 \
  --execution graph --cache cold --warmup 10 --repeat 100
./build/bench/ninfer_gdn_input_proj_conv_snapshot_bench \
  --format nvfp4 --tokens 6 --batch 3 --valid-columns 6,3,1 \
  --execution graph --cache cold --warmup 10 --repeat 100
./build/bench/ninfer_gdn_input_proj_conv_snapshot_bench \
  --format fp8 --fp8-policy a8 --form both --batch 1 --sweep 1:16 \
  --execution both --cache both --warmup 5 --repeat 30
```

`--execution eager|both` is available only to attribute launch behavior; it calls the same public
Op with the same operands and workspace.

## Softmax Attention Op benchmarks

The four Softmax Attention executables share one harness rule: fixture setup, public workspace
capacity queries, L2 conditioning, graph capture, and synchronization stay outside the timed
interval. An eager interval contains one public Op call; a captured graph contains that same one
public call. `--profile` likewise brackets one complete public call and requires one exact semantic
point. There are no private headers, launchers, route labels, candidate controls, tile sizes, split
counts, or kernel-name filters in these benchmarks.

`ninfer_causal_softmax_attention_bench` measures the two public causal-cache entries:
append-and-attend and cached-only. It covers the registered D256 H24/KV4 and H16/KV2 geometries
with BF16 and INT8-G64 KV storage. Production dispatch receives the caller-visible execution
envelope and owns all decode, prompt, Small-T, and split-KV choices.

Append-and-attend accepts `--batch 1,2,4,8`; each ordinary `--context L` point gives every row the
same context and all `W` columns are valid. One exact mixed profile uses `--row-contexts`,
`--valid-columns`, and `--table-rows`, each with exactly `B` entries. Cached-only remains B=1.
The timed call consumes the whole batch once; metadata copies and graph capture remain outside the
interval. Uniform full-width profiles use the dense public contract; exact partial profiles use
device-resident valid extents. Reported useful bytes/FLOPs sum only valid row work.

```bash
cmake --build build --parallel --target ninfer_causal_softmax_attention_bench
./build/bench/ninfer_causal_softmax_attention_bench \
  --entry both --geometry all --kv-dtype all --batch 1 \
  --tokens 1,2,4,6,8,12,16 --context 0,128,2048,8192 \
  --execution graph --cache cold --warmup 10 --repeat 61
./build/bench/ninfer_causal_softmax_attention_bench \
  --entry append --geometry d256-h16-kv2 --kv-dtype int8 \
  --batch 3 --tokens 6 --row-contexts 127,2047,63 \
  --valid-columns 6,3,0 --table-rows 2,0,1 \
  --execution graph --cache cold --warmup 10 --repeat 61
./build/bench/ninfer_causal_softmax_attention_bench \
  --entry cached --geometry d256-h16-kv2 --kv-dtype int8 \
  --tokens 16 --context 8192 --execution graph --cache cold --profile
```

`ninfer_context_softmax_attention_bench` measures the public read-only context-plus-query contract
at Q32/KV8/D128 with BF16 context storage. `T` is a complete non-causal query block and `L` is its
external context length.

```bash
cmake --build build --parallel --target ninfer_context_softmax_attention_bench
./build/bench/ninfer_context_softmax_attention_bench \
  --tokens 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --context 0,2048,8192,32768,131072,196608,262144 \
  --execution graph --cache cold --warmup 10 --repeat 61
```

`ninfer_sliding_window_attention_bench` measures the public Q32/KV8/D128 symmetric sliding-window
contract over a 2048- or 4096-slot cyclic BF16 cache and a complete non-causal query block.
`--window 2048` measures the Qwen3.8 DFlash2 v3 geometry; the default is 4096.

```bash
cmake --build build --parallel --target ninfer_sliding_window_attention_bench
./build/bench/ninfer_sliding_window_attention_bench \
  --tokens 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --context 0,32,64,96,128,4095,4096,8192,262144 \
  --execution graph --cache cold --warmup 10 --repeat 61
```

`ninfer_packed_softmax_attention_bench` measures both public dense Attention overloads: a uniform
plain-segment entry and a packed entry driven by cumulative segment lengths. Equal-length inputs
can compare both public entries; nonuniform inputs select only `packed`.

```bash
cmake --build build --parallel --target ninfer_packed_softmax_attention_bench
./build/bench/ninfer_packed_softmax_attention_bench \
  --entry both --segments 16 --length 256 \
  --execution graph --cache cold --warmup 10 --repeat 61
./build/bench/ninfer_packed_softmax_attention_bench \
  --entry packed --segment-lengths 128,256,384,512 \
  --execution graph --cache cold --warmup 10 --repeat 61
```

The bandwidth and FLOP fields are semantic useful-work models. They do not infer private scratch
traffic, launch decomposition, or selected implementation from kernel names; physical traffic and
instruction utilization require a profiler capture of the complete public call.

## KV cache append Op benchmark

`ninfer_kv_cache_append_bench` unifies the two public append contracts without combining them in
one timed body. `--mode full` calls full D256 KV publication for KV4/KV2 and BF16/INT8-G64 caches.
`--mode prefix` calls device-count prefix publication for BF16 D128/KV8 linear or 4096-slot cyclic
caches; `T` is the public envelope and `C` is the device commit count. Every measured interval or
captured graph contains exactly one selected public append call.

```bash
cmake --build build --parallel --target ninfer_kv_cache_append_bench
./build/bench/ninfer_kv_cache_append_bench \
  --mode full --full-geometry all --kv-dtype all --tokens 1,2,4,8,16 \
  --context 128 --execution graph --cache cold --warmup 10 --repeat 61
./build/bench/ninfer_kv_cache_append_bench \
  --mode prefix --tokens 1,2,4,8,16 --counts 0,1,2,4,8,16 \
  --layout all --execution graph --cache cold --warmup 10 --repeat 61
```

Prefix useful traffic is 8192 bytes per committed token; `C=0` still exercises the public
device-count contract and reports zero useful bytes.

## Masked-block preparation Op benchmark

`ninfer_prepare_masked_block_bench` measures the public exact I32 anchor/mask transform for every
registered `B=2..16`. Eager and graph modes call the same public contract; cold mode performs the
256 MiB L2 eviction before the timed interval.

```bash
cmake --build build --parallel --target ninfer_prepare_masked_block_bench
./build/bench/ninfer_prepare_masked_block_bench \
  --block-sizes 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --execution graph --cache both --warmup 20 --repeat 101
./build/bench/ninfer_prepare_masked_block_bench \
  --block-sizes 16 --execution graph --cache cold --profile
```

Useful traffic is `(2+2B)*4` bytes: two device scalar reads and two complete I32 output writes.

## W8 LinearSwiGLU Op benchmark

`ninfer_w8_linear_swiglu_bench` measures the registered W8 `[12288,2048] -> [6144,T]`
LinearSwiGLU profile. Production writes only the fused output and uses no workspace. The explicit
control runs the registered parent `linear` followed by `silu_mul`. Candidate mode retains the
decode, exact-T split-K Tensor Core, and tiled Tensor Core schedules used to tune every dispatch
seam. Every cold-cache sample follows a 256 MiB L2 flush.

```bash
cmake --build build --parallel --target ninfer_w8_linear_swiglu_bench
./build/bench/ninfer_w8_linear_swiglu_bench \
  --t-sweep 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,32,64,96,128,256,512,896,1024 \
  --warmup 10 --repeat 50 --csv-out profiles/bench/w8_linear_swiglu.csv
./build/bench/ninfer_w8_linear_swiglu_bench \
  --profile --t-sweep 1024
```

## Q4 LinearSwiGLU Op benchmark

`ninfer_q4_linear_swiglu_bench` measures the public Q4 `[34816,5120] -> [17408,T]` profile and
queries workspace capacity for the requested aggregate interval.

```bash
cmake --build build --parallel --target ninfer_q4_linear_swiglu_bench
./build/bench/ninfer_q4_linear_swiglu_bench \
  --t-sweep 1,2,4,8,16,24,32,40,48 --warmup 10 --repeat 50
```

## FP8 LinearSwiGLU Op benchmark

`ninfer_fp8_linear_swiglu_bench` measures the public row-scaled FP8 `[34816,5120] ->
[17408,T]` profile. `--policy a8` measures the production resolver, including caller-owned
activation workspace and the fused SwiGLU output; `--policy a16` measures the public A16 form.
The Tensor Core percentage uses the RTX 5090 dense FP8/FP32-accumulate reference of 419 TFLOP/s
only for extents that the production resolver sends to A8.

```bash
cmake --build build --parallel --target ninfer_fp8_linear_swiglu_bench
./build/bench/ninfer_fp8_linear_swiglu_bench \
  --policy a8 \
  --t-sweep 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,24,32,40,48,1024 \
  --warmup 5 --repeat 30
```

## Q5 LinearAdd Op benchmark

`ninfer_q5_linear_add_bench` measures the public Q5 `[5120,6144]` and `[5120,17408]`
LinearAdd profiles. Every cold-cache sample is one production-dispatched public call, with the
workspace capacity queried for the requested interval.

```bash
cmake --build build --parallel --target ninfer_q5_linear_add_bench
./build/bench/ninfer_q5_linear_add_bench \
  --k 6144 --t-sweep 1,2,4,8,16,24,32,48 --warmup 10 --repeat 50
./build/bench/ninfer_q5_linear_add_bench \
  --k 17408 --t-sweep 1,2,4,8,16,24,32,48 --warmup 10 --repeat 50
```

## BF16 LinearAdd Op benchmark

`ninfer_bf16_linear_add_bench` measures the contiguous BF16 `[5120,6144]` projection with its
in-place BF16 residual epilogue. Production uses decode at `T=1`, exact-small-T at `T=2..4`,
aggregate MMA through `T=48`, and the large-T MMA afterward.
Every sample is cold-cache. Effective bandwidth counts the weight once, the activation once, and
the residual read plus write; its `READ_%` and `TC_%` use the benchmark's explicit RTX 5090 BF16
references.

```bash
cmake --build build --parallel --target ninfer_bf16_linear_add_bench
./build/bench/ninfer_bf16_linear_add_bench \
  --sweep 1:48:1 --route production --warmup 10 --repeat 50 \
  --csv-out profiles/bench/bf16_linear_add_t1_48.csv
./build/bench/ninfer_bf16_linear_add_bench \
  --t-sweep 1024,1536,2048 --route production --warmup 10 --repeat 50
./build/bench/ninfer_bf16_linear_add_bench \
  --t-sweep 1024 --route production --profile
```

## W8 LinearAdd Op benchmark

`ninfer_w8_linear_add_bench` measures the W8 `[2048,4096]` and `[2048,6144]` projections with their
BF16 residual epilogue. Production updates the residual in place and uses no workspace. Use
`--production-only` for public evidence; every cold-cache sample follows a 256 MiB L2 flush.

```bash
cmake --build build --parallel --target ninfer_w8_linear_add_bench
./build/bench/ninfer_w8_linear_add_bench \
  --k 4096 --production-only \
  --t-sweep 1,2,4,8,16,32,48,64,96,128 --warmup 10 --repeat 50
./build/bench/ninfer_w8_linear_add_bench \
  --k 6144 --production-only \
  --t-sweep 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,32,33,64,65,96,128,256,640,641,896,960,1024,1280,2048 \
  --warmup 10 --repeat 50 --csv-out profiles/bench/w8_linear_add.csv
./build/bench/ninfer_w8_linear_add_bench \
  --production-only --t-sweep "$(seq -s, 1 2048)" \
  --warmup 3 --repeat 15 --csv-out profiles/bench/w8_linear_add_all_t.csv
./build/bench/ninfer_w8_linear_add_bench \
  --profile --production-only --t-sweep 1024
```

## FP8 LinearAdd Op benchmark

`ninfer_fp8_linear_add_bench` measures the two public row-scaled FP8 LinearAdd registrations,
including activation quantization, caller-owned workspace, contraction, residual read, and final
in-place BF16 write. `--policy a8` follows the independent production resolver of the selected
semantic Op: `[5120,6144]` uses A16 below `T=22`, while `[5120,17408]` uses A16 below `T=25`; larger
extents use FP8/FP32-accumulate Tensor Core contraction. `TC_%` is reported only when that A8 route
actually executes, against the RTX 5090 419 TFLOP/s reference.

```bash
cmake --build build --parallel --target ninfer_fp8_linear_add_bench
./build/bench/ninfer_fp8_linear_add_bench \
  --k 6144 --policy a8 --t-sweep 1,2,4,8,16,20,21,22,32,48,1024 \
  --warmup 5 --repeat 30
./build/bench/ninfer_fp8_linear_add_bench \
  --k 17408 --policy a8 --t-sweep 1,2,4,8,16,24,25,32,48,1024 \
  --warmup 5 --repeat 30
```

## Attention input-projection Op benchmark

`ninfer_attn_input_proj_bench` measures every registered public `attn_input_proj()` weight/shape
contract: the 27B two-parent Q4/Q5 projection; the 35B W8 Q/K/gate/V and companion Q/K/V
projections; and the 27B BF16, NVFP4, and T=1 FP8 single-parent Q/K/gate/V projections. Fixture
packing and public workspace capacity queries happen before timing. Every sample and profiler
range contains exactly one public Op call, so production owns format-specific dispatch and launch
decomposition.

```bash
cmake --build build --parallel --target ninfer_attn_input_proj_bench
./build/bench/ninfer_attn_input_proj_bench \
  --format all --tokens 1,2,4,8,12,16,32,64,128,256,512,1024 \
  --cache cold --warmup 10 --repeat 50 \
  --csv-out profiles/bench/attn_input_proj.csv
./build/bench/ninfer_attn_input_proj_bench \
  --format nvfp4 --nvfp4-policy a4 --tokens 1024 \
  --cache cold --warmup 10 --profile
./build/bench/ninfer_attn_input_proj_bench \
  --format fp8 --fp8-policy a8 --tokens 1 \
  --cache cold --warmup 10 --repeat 50
```

The stateful GDN projection/convolution/snapshot contract remains in its own public Op benchmark;
it is not a mode of Attention input projection. End-to-end target measurement uses `ninfer_bench`.

## 35B sparse-MoE dFlash benchmark

`ninfer_sparse_moe_bench` measures the complete routed-plus-shared post-mixer Op for the 35B Text
Q4+Q5/Q6 profiles and the MTP W8+W8 profile. It is a long-lived public Op benchmark: fixture setup
uses `sparse_moe_workspace_capacity_bytes()`, and every eager or captured measurement calls only
`ninfer::ops::sparse_moe()`. Production dispatch exclusively owns decode, Small-T, prefill,
workspace views, launch decomposition, and schedule selection.

CUDA Graph replay is the default and authoritative execution mode. The benchmark eagerly
materializes the public call, captures it with stable tensor and workspace addresses, instantiates
the graph, and primes one replay before configured warmup. Timing-enabled external event nodes
surround the captured public call, so `graph_replay` reports the complete device-side SparseMoe
body while excluding fixture reset, L2 eviction, graph capture/instantiation/prime, host launch,
and host synchronization. `eager` uses the same public-call lambda and is only a comparison mode.

```bash
cmake --build build --parallel --target ninfer_sparse_moe_bench
./build/bench/ninfer_sparse_moe_bench \
  --codec q4-q5 --tokens 1 --execution graph --cache both \
  --distribution trace-like --warmup 20 --repeat 200
./build/bench/ninfer_sparse_moe_bench \
  --codec q4-q5 --sweep 1:128:1 --execution graph --cache cold \
  --distribution trace-like --warmup 5 --repeat 50 \
  --csv-out profiles/bench/sparse_moe_public_graph.csv
```

Each cold sample flushes 256 MiB before the timed interval. `trace-like` is the primary
single-sequence verification distribution; `independent` and `same` bound zero and complete expert
overlap. `--execution eager|graph|both` and `--cache cold|warm|both` change only the harness around
the same public call. The CSV `timed_scope` is `full_sparse_moe_device_body`; it contains no private
route, candidate, grid, block, or launch-count fields.

`unique_weight_gbps` counts the router, shared weights, and each selected expert's encoded weights
once, so it is a distribution-aware useful-traffic lower bound rather than measured DRAM traffic.
Its peak percentage uses the device's theoretical DDR bandwidth. `logical_tflops` counts the
router plus eight routed and one shared gate/up and down matrix products.

## DFlash LinearPair benchmark

`ninfer_linear_pair_bench` measures one public `linear_pair()` call over the exact adjacent W8
`[1024,2048]` K/V row views. It uses cold-cache CUDA Graph replay, accepts an arbitrary token list
or sweep, and reports route-neutral effective bandwidth, logical FLOP/s, and calculated T=1 linear
extrapolation.

```bash
cmake --build build --parallel --target ninfer_linear_pair_bench
./build/bench/ninfer_linear_pair_bench --sweep 1:128:1 --warmup 5 --repeat 30
```

## MTP exact-transform benchmark

`ninfer_mtp_pack_bench` calls the public bit-exact pack or attention-split Op once per point:

```bash
cmake --build build --parallel --target ninfer_mtp_pack_bench
./build/bench/ninfer_mtp_pack_bench --op pack --d 5120 --tokens 1,2,3,4,5,6,48
./build/bench/ninfer_mtp_pack_bench --op split --tokens 1,2,3,4,5,6,48
```

## Target MTP round benchmark

`ninfer_qwen3_6_27b_mtp_round_bench` measures the registered target's native proposal and
verification round without introducing a second generation controller. It loads the same `.ninfer`
artifact through the target-private package facade, prepares a real prompt with that target's
Frontend, and reports draft/accept statistics for the target-owned MTP schedule:

```bash
cmake --build build --parallel --target ninfer_qwen3_6_27b_mtp_round_bench
./build/bench/ninfer_qwen3_6_27b_mtp_round_bench \
  --artifact out/qwen3_6_27b.ninfer
```

## 35B complete DFlash round benchmark

`ninfer_qwen3_6_35b_a3b_dflash_round_bench` drives the production Program through consecutive
steady DFlash rounds. A measured round includes the previous confirmed feature-to-context append,
the six-layer proposal, target verify/accept, and host publication. It reports GPU and wall latency,
real acceptance, per-position acceptance, mean licensed length, and published tokens/s:

```bash
cmake --build build --parallel \
  --target ninfer_qwen3_6_35b_a3b_dflash_round_bench
./build/bench/ninfer_qwen3_6_35b_a3b_dflash_round_bench \
  --artifact out/qwen3_6_35b_a3b.ninfer \
  --context 4096 --draft-tokens 15 --proposal-head optimized
```

Run separate invocations for `K=1..15`, `full|optimized`, representative contexts, and
`--no-cuda-graph`. The target-side benchmark above supplies forced `A=0..K` transaction evidence;
this complete-round benchmark intentionally preserves the DFlash model's real greedy acceptance.

## Token-decision Op benchmarks

The G1 benchmark calls public `argmax` for the Qwen3.6-35B full physical vocabulary with 248077
valid rows through `C=128`, and for the 131072-row shortlist through `C=120`. With no arguments it
covers every B=1 full-vocabulary width, both T1 routes, and both aggregate maxima:

`--shape shard0|shard1` calls public `argmax_with_value` for the two 124160-row TP2 physical
shards, with 124160/123917 valid rows respectively. These return the represented winning value
and lowest local index, rather than timing a private selector or transport.

```bash
cmake --build build --parallel --target ninfer_argmax_bench ninfer_sampling_select_bench
./build/bench/ninfer_argmax_bench
./build/bench/ninfer_argmax_bench --shape full --cols 128
./build/bench/ninfer_argmax_bench --shape shortlist --cols 120
./build/bench/ninfer_argmax_bench --shape shard0 --cols 4
./build/bench/ninfer_argmax_bench --shape shard1 --cols 64
```

The G2/G3 benchmark uses physical rows 248320, valid token domain 248077, optional occurrence
counts, batched sampling at `B=1,2,4,8`, and every MTP window `K=1..5`. With no arguments it runs
the full greedy/stochastic matrix; individual routes are suitable for Nsight Compute capture:

```bash
./build/bench/ninfer_sampling_select_bench --matrix
./build/bench/ninfer_sampling_select_bench --sample --batch 8 --mode stochastic --top-k 20
./build/bench/ninfer_sampling_select_bench --mtp --mode stochastic --mtp-k 5 --top-k 20
```

## 35B dFlash causal Attention qualification

The public causal benchmark covers exact verify widths `W=1..16`, both KV codecs, and the
append-and-attend and already-cached entries for the D256 H16/KV2 geometry. Batched target
qualification uses the append entry:

```bash
./build/bench/ninfer_causal_softmax_attention_bench \
  --entry append --geometry d256-h16-kv2 --kv-dtype bf16 \
  --batch 1,2,4,8 \
  --tokens 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --context 128,1024,8192 --execution graph --cache cold
./build/bench/ninfer_causal_softmax_attention_bench \
  --entry cached --geometry d256-h16-kv2 --kv-dtype int8 \
  --tokens 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --context 128,1024,8192 --execution graph --cache cold
```

The former `attention_layer` executable composed multiple implementation-level stages and exposed
private route controls, so it is not retained as a public Op benchmark. Complete mixer and target
effects are measured through the public Engine benchmark or the target round benchmarks.

## Pointwise Op benchmarks

The Section 5 benchmarks cover the complete Qwen3.6-35B pointwise matrix. Default invocation runs
all registered small, established, maximum-video, and maximum-image shapes. `--control` preserves
the selected kernel topology and payload while replacing the mathematical operation with minimal
bitwise work:

```bash
cmake --build build --parallel --target \
  ninfer_residual_add_bench ninfer_sigmoid_mul_bench \
  ninfer_gelu_bench ninfer_add_bias_bench

./build/bench/ninfer_residual_add_bench [--patches P] [--control]
./build/bench/ninfer_sigmoid_mul_bench \
  [--tokens T[,T...]] [--control | --candidate-block B]
./build/bench/ninfer_position_bench \
  [--tokens T[,T...]] [--candidate-block B] [--cold-graph] [--warmup N] [--repeat N]
./build/bench/ninfer_gelu_bench [--mode tanh|exact --columns C] [--control]
./build/bench/ninfer_add_bias_bench [--d D --columns C] [--control]
```

Aligned registered shapes use 16-byte BF16 packs in the cache-sized regime. GELU and AddBias
select their BF16x2 streaming routes for larger Vision items; odd or unaligned repository-internal
test shapes exercise the scalar fallbacks.

## Reports

Use `--qwen4-df2-row-prefill` to benchmark the experimental TP4 W16
text DFlash2 prefill path with chunks above 256. This option changes
arithmetic and can change output IDs and acceptance. Compare runs with
the same setting. JSON and CSV report `qwen4_df2_row_prefill`.

Set `--qwen4-short-dense-attention` on the Qwen4 TP4 MTP4 fast-decode benchmark
to measure the experimental short attention policy. Reports record the flag
in the Engine configuration. [Qwen4 measurements](../docs/qwen4-release.md)

Add `--qwen4-mtp4-draft-dense-attention` to measure head-local native draft and alignment attention.
Compare native draft acceptance along with committed wall throughput.

Add `--qwen4-mtp4-target-dense-attention` to measure head-local target
attention with FP32 partial numerators. It can change the generated token IDs.

Add `--qwen4-mtp4-early-verify` with `--lm-head-draft` and the N8/K16
artifact to measure early verification with committed-text proposal reranking
on short greedy prompts. Reports record the verifier flag and the draft window
of four.

Add `--qwen4-hcx-w16` with the registered HCX W16 draft artifact and its
native MTP4 profile. Compare `--prompt-gen 2048,512` with flag off/on for
short-request decode and `--prompt-gen 7685,512 --prefill-chunk 8192` for
ordinary long-request prefill. Both arms use the same actual input IDs,
full INT8 group-64 KV and 262144-token capacity. Use `--capture-generation`
to record the output IDs, content and speculative counters.

Table, JSON, and CSV reports all identify the selected target, artifact, Engine configuration,
load summary, memory capacity, KV payload, workspace peak, phase throughput, and speculative
statistics. JSON schema version 10 records the public value objects directly:

- `load`: target, `weights_id`, load/upload time, file/H2D/staging bytes, tensor count, and resource
  count;
- `memory`: weights/sequence/workspace/request-transient arenas, planned context, KV storage,
  CUDA Graph allowance, and KV payload;
- each repetition's `timings`: prepare, Vision, prefill, decode, and total seconds;
- each repetition's `speculative`: window, rounds, drafted/accepted tokens, fallbacks, and per-position
acceptance.

Each test reports `workspace_peak_bytes` from the planned phase markers, including CUDA Graph
replay, and `workspace_allocator_peak_bytes` from host-side arena allocation activity. These are
intentionally separate: replay reuses captured addresses without advancing the host allocator.
The top-level memory summary is refreshed after the final measured workload, so
lazy Graph captures are included. Per-device rows from the load summary describe startup.

`decode_output_tok_s` counts the requested `G` decode outputs. `decode_engine_tok_s` uses the
Program's speculative round statistics, so it also describes work performed by a final partially
committed speculative round. Reports also contain the command and machine information needed to
interpret a local measurement.

Raw reports and profiler captures remain local under `profiles/bench`, `profiles/ncu`, and
`profiles/nsys`.

Run the Qwen4 adaptive comparison on both complete mixed tasks with

```bash
./build-v100-qwen4/bench/ninfer_qwen4_draft_selection_bench \
  --model /path/to/w16-with-bf16-dflash2.ninfer \
  --workload /path/to/control/mixed-v2-prepared.json \
  --output /path/to/data/mixed-throughput.json --mode throughput
```

Run each of `--mode mtp|fixed|acceptance|throughput` separately. Each process owns
one Engine and runs every supplied ID sequence without retokenization. Use
greedy sampling, thinking off or uncapped XHigh and an output budget of
2 through 65536. The workload's `sampling.ignore_eos` flag controls whether
token 248044 ends the request. The default warmup generates 16 tokens on the
first input. Use `--warmup-tokens 513` for the release matrix or
`--no-warmup` to skip warmup.

All modes use TP4 devices 0–3, W16/Fast, complete Q8 KV, capacity 262144,
chunk 4096 and CUDA Graphs. Native MTP uses four drafts, native DF2 uses
seven, and adaptive policies retain native MTP4 with its optimized proposal
head. `--row-prefill` enables TP4 DF2 row ownership. `--short-dense` is
available for fixed DF2 or MTP4. Both options can change output.
The default selection interval is 512 committed tokens. See the
[selection policy](../docs/cli.md#speculative-decoding)
for block probes, switching heuristics and packed admission.

Reports retain all IDs and raw text, split reasoning/content, finish reasons,
truncation flags and proposer counters. The aggregate is
`sum(output_tokens - 1) / sum(engine_total_seconds - engine_TTFT)`, including
reasoning, probes and both histories' maintenance. A separate host request timer
covers raw prompt preparation through generation return; postprocessing and file
writing occur afterwards. Committed stop IDs are retained and counted separately
from nonterminal output. No text-repeat intervention or code/math quality pass is
implied; decode the saved IDs with the independent control tokenizer before
assessing the complete outputs. Existing reports are never silently overwritten.

### Qwen4 TP4 publication matrix

The frozen 18-request suite is `docs/assets/qwen4-tp4/workload.json.gz`.
Decompress it to an experiment directory. Run one process per policy with
`ninfer_qwen4_draft_selection_bench --model MODEL.ninfer --workload workload.json
--output REPORT.json --mode mtp|fixed|throughput --warmup-tokens 513`.
For the enabled profile add `--short-dense` to MTP, both `--short-dense
--row-prefill` to fixed DF2, and `--row-prefill` to adaptive. The disabled control
uses neither flag. Do not run those processes simultaneously on the same GPUs.

The separate long-profile trials add `--long-context` for fixed DF2-7,
or `--mtp-long-context` for native MTP4. The latter explicitly enables
short dense attention, draft dense attention, early verification and the
existing post-prefill W16 long-context profile. DF2 row-prefill/long flags
cannot be mixed with that MTP benchmark flag. Reports retain each startup
switch. Both use the current artifact; this does not recreate the historical
MTP original-control/BF16-target/certificate artifact or inherit its quality
score. Keep these trials separate from the ordinary publication matrix.

`tools/v100/bench_qwen4_1cat.py` runs the same IDs with 1Cat 1.6.1+cu128,
`--method mtp|dflash`, the same chunk/capacity and warmup. Supply explicit
`--kernel-config` with `qsa_dense_short_context` and
`layer_execution.hc_prefill_sequence_parallel` /
`layer_execution.hc_prefill_peer_norm` set to true or false for the comparison.
Its resolved config records other defaults, including QPN and sparse attention.
On Linux cgroup v2, per-request `cpu_cgroup` records the engine and worker CPU
quota/counters before the request, at first publication and after completion.
Inspect `decode_delta.nr_throttled` when checking whether a CPU quota constrains
the control. These aggregate counters are not wall durations; unavailable
counters are null. The first-publication snapshot is included in decode timing.
The result file must not already exist. Both tools have `--help`.

Name the NInfer reports `m16-n-{mtp,fixed,throughput}-{on,off}.json` and 1Cat
reports `m16-cat-{mtp,dflash}-{true,false}.json`. Render them with
`python3 tools/v100/plot_qwen4_matrix.py --results DIR --workload workload.json
--output docs/assets/qwen4-tp4`. Matplotlib and NumPy are needed only for plotting.
The script validates prompt identity, token counts, cache accounting and resolved
switches before writing the reports and figures. See
[the report](../docs/qwen4-release.md) for measurement and quality limits.
