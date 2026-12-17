# NInfer CLI

Qwen4's experimental TP2 Text/CPU Vision RAM-KV route also uses `--ram-kv-window N` or `auto`,
with None/native MTP and one request. It retains native logical positions and complete
compressed QSA keys while selecting only resident KV pages. Historical retrieval uses
committed QSA queries; the page mapping stays fixed through each MTP transaction.
Prefix reuse and GPU Vision are disabled. Add `--vision --vision-device cpu` for
the CPU encoder; this combined route still awaits real-model qualification.
The numeric cap must cover `prefill-chunk+8192`;
the full logical packed KV archive across both ranks must fit the host budget.
The TP2 350 decode / 5000 prefill qualification remains open.

Experimental native RAM-KV: add `--ram-kv-window auto` to a 27B SM70 TP1/TP2/PP2 None/MTP command.
This is approximate, training-free Q/K mean-vector retrieval, disabled by default. It keeps packed history
in RAM but omits unselected pages from attention (including long prefill). `--max-context` remains
the logical limit. The resident window grows with occupied context at the default ratio of
1 GPU KV token per 1.7 context tokens. A 170000-token context maps to 100032 GPU tokens after page
alignment. Auto derives the cap from `--max-context`. An integer provides the cap explicitly and
must be a multiple of 64 between the minimum prefill window (`prefill-chunk+8192`, or
`prefill-chunk*pipeline-chunks+8192` on PP2) and the page-aligned logical limit.
Omitted `--kv-capacity` follows the GPU cap. Use `--ram-kv-ratio R` to set the ratio.
`--ram-kv-budget-bytes` defaults to 32000000000 and bounds the packed archive. Process RSS
includes other allocations. CPU Vision with TP1/TP2 PP1 uses only the dense window
for multimodal requests. [Resident window rules](serving.md#cpu-visual-encoding-012).

`build/apps/ninfer` runs one request against one registered `.ninfer` artifact. Build NInfer and
download an artifact using the [project README](../README.md) before following this guide.

## Text input

```bash
./build/apps/ninfer models/qwen3_6_27b.ninfer \
  --prompt "Summarize the difference between prefill and decode." \
  --max-context 16384 \
  --max-new 256
```

Exactly one of `--prompt` and `--messages` is required.

Answer content is streamed to stdout. Reasoning, model loading (including the registered target and
canonical `weights_id`), timings, throughput, GPU memory, and speculative-decoding statistics are
written to stderr, so stdout can be redirected independently:

```bash
./build/apps/ninfer models/qwen3_6_27b.ninfer \
  --prompt "Return one sentence." --max-new 64 \
  > answer.txt 2> run.log
```

Thinking is enabled by default. If the chat template embedded in the loaded artifact exposes
reasoning effort, `--reasoning-effort low|medium|xhigh` selects it; omitting the option uses the
template's default. An artifact whose template does not expose effort rejects the option. Add
`--no-thinking` for direct-response prompt rendering; it cannot be combined with
`--reasoning-effort`. `--greedy` selects exact argmax decoding independently.

`--thinking-budget N` caps generated reasoning tokens in thinking mode. If the model
is still reasoning at the cap, the next generation step commits `</think>` and generation
continues in the content channel. The closing token counts against `--max-new`.
Allow at least two more output tokens than the cap for the close and the first answer token.
Earlier stops and the total output or context limit still apply.

## Startup memory profile

`--tp 4 --devices 0,1,2,3` selects the Qwen3.8-27B official NVFP4, experimental QUASAR NVFP4,
or native FP8 Text/MTP route on SM70. Four-card model/state and occupied-context results are
recorded in [`tp4.md`](tp4.md); native FP8 TP4 qualification and the measured occupancy
and capacity controls are complete.
The native `qwen3.8-27b/fp8` identity requires TP4. Experimental TP4 Vision is available for
QUASAR NVFP4 with None/MTP and supports fast decode. QUASAR also admits experimental
TP4 text-only DFlash2. TP4 Vision with None/MTP supports long attention with complete INT8 KV.
[Vision validation](tp4.md#quasar-vision).

GPU residency is frozen when the Engine starts:

- no `--spec` omits MTP/DFlash weights and state and the optimized proposal head;
- `--spec mtp` loads only MTP, while `--spec dflash` loads the artifact's optional text-only
  DFlash package and omits MTP;
- a speculative backend with the full proposal head omits the optimized proposal head;
- Vision is disabled by default, omitting its weights, Vision scratch phase, and frozen
  request-transient allocation;
- `--vision` enables image/video input. `--vision-device gpu` (default) loads those GPU allocations;
  `--vision-device cpu` instead keeps the tower in host RAM and reserves only the GPU embedding transient.

The complete `.ninfer` inventory is still validated. These choices are not lazy loading: a
text-only Engine rejects media and cannot enable Vision later. DFlash and Vision are mutually
exclusive. The default speculative and Vision settings produce the smallest resident profile.
`--vision-max-tokens N` independently bounds merged visual tokens per request (`1..32768` on 27B,
`1..65536` on Qwen4,
default `32768`) and startup Vision reservations; the prepared text-plus-media prompt still must
fit `--max-context`. On memory-constrained GPUs a smaller visual budget allows a larger text
context without promising to process images or videos beyond that separate budget.
QUASAR TP2/MTP4 passes the existing Vision/prefix integration test at 4096 capacity, including
the visual-prefix bridge. The older official-NVFP4 cached/cold discrepancy remains separate;
see [test status](../tests/README.md#experimental-tp2-vision-status). CLI processes do not share
Engine prefix state. The supplied Vision server preset starts with `--no-prefix-reuse`; QUASAR
users may enable prefix reuse manually.

## Structured messages

`--messages` accepts either a non-empty JSON message array or an object containing `messages`
and an optional `tools` array.

```json
[
  {
    "role": "system",
    "content": "Answer concisely."
  },
  {
    "role": "user",
    "content": [
      {
        "type": "image",
        "image": "examples/cli/media/visual_chart.png"
      },
      {
        "type": "text",
        "text": "Describe the chart."
      }
    ]
  }
]
```

Run message files from the repository root when they contain repository-relative media paths:

```bash
./build/apps/ninfer models/qwen3_6_27b.ninfer \
  --messages examples/cli/messages/image_chart.json \
  --max-context 8192 \
  --max-new 128 \
  --vision
```

Supported roles are `system`, `developer`, `user`, `assistant`, and `tool`.
System and developer messages retain their array positions; the Qwen family frontend renders both
as system-class ChatML turns rather than moving later instructions to the beginning.

Message content may be a string or an ordered array containing:

| Content type | Source field | Accepted source |
|---|---|---|
| text | `text` | string |
| image / image_url | `image` or `image_url` | local path, HTTP(S) URL, or base64 data URI |
| video / video_url | `video` or `video_url` | local path, HTTP(S) URL, or base64 data URI |

`image_url` and `video_url` may be strings or objects containing a string `url`. Assistant
history may include `reasoning_content` and `tool_calls`; a tool result uses role `tool` and
`tool_call_id`.

See [`examples/cli/`](../examples/cli/) for committed text, image, video, mixed-media, thinking,
long-decode, and long-context inputs.

## Speculative decoding

Speculative decoding is disabled by default. Select MTP with one to five draft positions.
Text-only DFlash supports one to fifteen on 35B-A3B, or one to seven on Qwen3.8-27B artifacts
containing the optional DFlash2 package. The official NVFP4 v3 container includes that package.
`--lm-head-draft` selects the optimized proposal head and requires a selected backend:

```bash
./build/apps/ninfer models/qwen3_6_35b_a3b.ninfer \
  --prompt "Write a short explanation of speculative decoding." \
  --max-context 16384 \
  --max-new 512 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft
```

For DFlash:

```bash
./build/apps/ninfer models/qwen3_6_35b_a3b.ninfer \
  --prompt "Write a short explanation of speculative decoding." \
  --max-context 16384 --max-new 512 \
  --spec dflash --draft-tokens 7 --lm-head-draft
```

For the two-V100 NVFP4 v3 DFlash2 profile:

```bash
./build-v100/apps/ninfer /Models/ninfer-V100X2/qwen3_8_27b_nvfp4.ninfer \
  --tp 2 --devices 0,1 --max-context 98304 --prefill-chunk 1024 --kv-dtype int8 \
  --prompt "Write a complete C++20 program." --max-new 2048 --greedy --no-thinking \
  --spec dflash --draft-tokens 7
```

Qwen4 additionally admits experimental native DFlash2-7 on SM70 TP4 text with
complete INT8 group-64 GPU KV and the original BF16 companion embedded in its
`.ninfer` container. Use `--spec dflash --draft-tokens 7 --greedy`; stochastic
sampling, repetition penalties, Vision and RAM-KV are currently rejected on this
route. Its prefix is recomputed for each request. `--qwen4-hcx-w16` admits the
W16 artifact's target arithmetic with DFlash as well as native MTP4; native-MTP
early-verification and dense-attention flags remain separate MTP-only profiles.

The indexed FC32 TP4 adaptive preset with a DF2 companion and one active
request also supports `--draft-selection phase` and `--draft-selection phase-probe`.
Use the long MTP flags and DFlash2-7. Phase uses MTP4 until the published
thinking close marker, then uses DF2 without further MTP alignment. Prompts
without reasoning start on DF2. Phase-probe additionally tries 12 DF2 rounds
when a 32-round MTP block averages at least 2.9 committed tokens per round
after the configured minimum interval (512 tokens by default). It excludes
the first trial round from its cost comparison, requires a 3% advantage and
can return to MTP during thinking. Both policies are experimental.
[Measurements](qwen4-release.md#xhigh-code-matrix)

On this Qwen4 route, `--draft-selection acceptance|throughput` also loads native
MTP4 and maintains both proposers at the same committed target frontier. Four
alternating, normally committed probe rounds run at request start and after each
`--draft-selection-interval` (default 512) committed tokens. `acceptance` selects
DF2 when its measured draft acceptance is at least 60%; `throughput` compares
smoothed full-round seconds per committed token and requires a 3% advantage to
switch. For each proposer, if its first round takes more than four times
as long as its second, the estimate starts with the second round. Probing
and both histories' maintenance count in wall time. When eight eligible requests first share a
DF2 verifier, throughput selection samples up to four further committed
DF2 rounds after the alternating probes. This also applies to requests
that completed the probes before joining the batch. An interrupted batch
ends the extra sampling. The default
`fixed` selects only DF2. This policy is distinct from `--mtp-adaptive`, which
changes native MTP draft length and cannot be combined with proposer selection.
Acceptance measures speculation efficiency, not model quality.

Other targets select one speculative backend, and DFlash cannot enable Vision. Qwen3.8 DFlash2's
lattice selector always consumes the full target vocabulary; the optimized MTP shortlist is not
its proposal path. The draft attention and selector reside on rank 0. TP4 divides the draft
MLP's output rows among the four ranks. Each rank also projects its vocabulary shard and
contributes its top 16 to the selector. The measured setup uses a capacity of 98304
and 1024-token prefill chunks.
On SM70, its W8 feature, query, attention-output and MLP projections automatically use an exact
load-time QPN layout permutation. Original codes/scales and one resident copy are retained;
narrow projections reuse a caller-owned image of the same FP16 input operands. There is no
additional option or artifact conversion.
QUASAR TP4 DFlash currently uses `--max-concurrency 1`. QUASAR TP2 and TP4 DFlash admit `--volta-long-attention` and
`--volta-fast-decode`, independently or together. Long attention reuses all target
KV with a seven/eight-query verifier; fast decode changes the target NVFP4 arithmetic,
while the native W8/BF16 drafter is retained. Both remain default-off and may change
logits, acceptance and outputs; see the measured profile in the performance reference.
At TP4, sampling requests draw from the DFlash2 lattice's 16 candidates and use
target-distribution rejection sampling. This can change seeded continuations.
See [performance results](performance.md) for measured workloads and limitations. Seven drafts
are a measured choice, not the 35B-A3B semantic limit.

## Common options

Adaptive MTP starts at the `--draft-tokens` ceiling. Each request shortens by one after
two rounds accepting fewer than half its drafts and lengthens by one after three full
acceptances. The batch runs proposal steps through the longest requested draft length.
The target still verifies each committed token. Varying verification groups can change
floating-point rounding and outputs.

| Option | Meaning | Default |
|---|---|---:|
| `--max-context N` | per-sequence logical context ceiling | `2048` |
| `--kv-capacity N\|auto` | explicit shared Main Text KV capacity, or maximize it from remaining GPU memory; omitted means `--max-context` | `2048` |
| `--rope native\|yarn` | rotary regime; `yarn` applies YaRN frequency correction and raises the `--max-context` ceiling to `--yarn-origin` x `--yarn-factor` | `native` |
| `--yarn-factor F` | YaRN scaling factor, in `[1.0, 64.0]`; only read under `--rope yarn`; `origin x factor` must be a whole token count not exceeding `1048576` | `4.0` |
| `--yarn-origin O` | YaRN origin window; must equal the artifact's registered native context capacity (`262144`) | `262144` |
| `--prefill-chunk N` | positive text-prefill chunk, in multiples of 128 | `1024` |
| `--max-new N` | requested output-token limit | `128` |
| `--device N` | CUDA device index | `0` |
| `--tp 1\|2\|4` | tensor-parallel width in GPUs | `1` |
| `--pp 1\|2` | layer-pipeline degree; `2` requires SM70 Qwen3.8 NVFP4/QUASAR, TP1 and Text/None/MTP | `1` |
| `--pipeline-chunks N` | PP prefill wave of `1..8` chunks; `1` is the serial control | `8` |
| `--devices A,B` | exactly `tp * pp` distinct CUDA device indices; required for parallel execution | `--device` |
| `--kv-dtype bf16\|int8` | KV-cache storage | `bf16` |
| `--prefix-cache-tokens N` | historical host KV budget in unique page-rounded Main Text tokens; `0` disables historical branches, preserving current GPU-prefix reuse | `384000` |
| `--volta-long-attention` | experimental complete-history attention arithmetic with INT8 KV on SM70 27B TP2/TP4 PP1. Supports 1–8 active requests and applicable Vision and DFlash routes. Excludes RAM-KV. May change output IDs | off |
| `--volta-fast-decode` | experimental QUASAR SM70 packed NVFP4 FP32 epilogue and MTP W8 reductions. Supports Text and applicable Vision routes with None/MTP on TP1/TP2/TP4 and text-only DFlash on TP2/TP4. Qwen4 NVFP4 uses FP16 activations and FP32 Tensor Core projections for Text/None/MTP. Qwen4's W8 artifacts require this flag and TP2/TP4; FC32 requires TP4. The Qwen4 experimental arithmetic can change logits, acceptance and output. See the [Qwen4 adaptation](qwen4-release.md) for artifact IDs, qualification and results | off |
| `--qwen4-short-dense-attention` | experimental Qwen4 SM70 TP4 fixed DFlash2-7, TP4 MTP4 or text TP2 W16 MTP4 with `--volta-fast-decode` and INT8 group-64 KV. TP2 permits RAM-KV; its short resident floor contains the complete dense history. For prompts up to 2051 tokens, short queries use complete causal history through position 2559 and native sparse QSA from position 2560. Longer prompts use native sparse QSA throughout. Outputs and draft acceptance may change | off |
| `--qwen4-mtp4-draft-dense-attention` | experimental head-local attention for the SM70 TP4 native MTP4 drafter and commit alignment. Requires `--qwen4-short-dense-attention`. FP16 normalized partials can change draft IDs and acceptance | off |
| `--qwen4-mtp4-target-dense-attention` | experimental head-local attention with FP32 partial numerators for short main-model queries on SM70 TP4 native MTP4. Requires `--qwen4-short-dense-attention`. Output IDs and acceptance can change | off |
| `--qwen4-mtp4-early-verify` | experimental Qwen4 N8/K16 on SM70 TP4 NVLink with CUDA Graphs, INT8 group-64 KV, `--volta-fast-decode`, `--qwen4-short-dense-attention` and the optimized native MTP4 head. Greedy prompts up to 2051 tokens use a balanced candidate set for the first aligned draft and can omit the bonus after evaluating all four drafts. Committed text reranks native proposals in rounds that start before position 2560. Target verification uses the full vocabulary. Draft acceptance and output may change | off |
| `--qwen4-hcx-w16` | experimental W16 hyper-connections on the Qwen4 HCX W16 draft artifact with SM70 TP2/TP4 direct NVLink, `--volta-fast-decode` and native MTP4. The entire request uses W16 when the initial prompt has at most 2051 occupied tokens. TP2 uses materialized branch projections and is text-only. On TP4 longer prompts can use `--qwen4-mtp4-long-context`. This profile can change output and draft acceptance. | off |
| `--qwen4-df2-long-context` | Experimental fixed DF2-7, SM70 TP4, one text request, W16 + Fast Decode, complete GPU KV. After ordinary long prefill, decode uses W16 and independent query-local selection/reduction (16 splits). Requires no Vision, RAM-KV or adaptive proposer selection. Can change logits, output and acceptance. Frozen GPQA20 scores19/20; real DSH reaches63.7K input with reviewed tools/answers. No1M model qualification; see [campaign](qwen4-release.md). | off |
| `--qwen4-df2-row-prefill` | Experimental Qwen4 TP4 text DFlash2-7 with `--qwen4-hcx-w16` and prefill chunk above 256. Target prefill chunks above 256 use row-sharded hyper-connections. Smaller chunks and verification retain the selected W16 profile. Output IDs and acceptance can change. | off |
| `--qwen4-mtp4-long-context` | experimental greedy long-context decode on the same TP4 W16 artifact. Requires `--qwen4-hcx-w16`, `--qwen4-mtp4-early-verify` and `--qwen4-mtp4-draft-dense-attention`. After prefill it enables W16, adaptive T4/T5 verification and head-local sparse attention. At long frontiers it periodically refreshes the target's selected groups and reuses the draft groups with causal updates. The verifier still evaluates four drafts against the full vocabulary. This option can change outputs. | off |
| `--spec mtp\|dflash` | speculative backend | off |
| `--draft-tokens N` | MTP `1..5`; DFlash `1..7` on 27B, `1..15` on 35B-A3B | unset |
| `--mtp-adaptive` | adjust MTP draft length per request, from 1 through `--draft-tokens` | off |
| `--draft-selection fixed\|acceptance\|throughput` | experimental Qwen4 TP4 DFlash2-7 / native MTP4 proposer policy; requires `--spec dflash --draft-tokens 7` | `fixed` |
| `--draft-selection-interval N` | positive committed-token interval between proposer probes | `512` |
| `--lm-head-draft` | optimized proposal head | off |
| `--vision` | enable image/video input and load Vision GPU allocations | off |
| `--vision-device gpu\|cpu` | visual encoder placement; requires `--vision` for CPU; CPU weights remain in host RAM, final BF16 embeddings upload; may change numerical outputs | `gpu` |
| `--vision-max-tokens N` | merged visual tokens per prompt and startup Vision reservation, independent of text context (`1..32768` on 27B, `1..65536` on Qwen4) | `32768` |
| `--qwen4-vision-max-item-tokens N` | Qwen4 sequential image/video tower workspace limit; each item must fit; `1..32768` | `32768` |
| `--no-cuda-graph` | disable CUDA Graph decode | graphs on |
| `--no-thinking` | disable thinking in prompt rendering | thinking on |
| `--thinking-budget N` | cap reasoning tokens and continue with content | unlimited |
| `--reasoning-effort low\|medium\|xhigh` | select an effort exposed by the loaded chat template | template default |
| `--greedy` | exact argmax decoding | off |
| `--ignore-eos` | drop the checkpoint's own end-of-turn token ids from the request stop policy | off |
| `--temperature F` | sampling temperature override | registered model/mode default |
| `--top-p F` | nucleus-threshold override | registered model/mode default |
| `--top-k N` | top-k-threshold override | registered model/mode default |
| `--min-p F` | min-p-threshold override | registered model/mode default |
| `--presence-penalty F` | presence-penalty override | registered model/mode default |
| `--frequency-penalty F` | frequency-penalty override | registered model/mode default (`0`) |
| `--seed N` | sampling seed | `0` |

When a sampling flag is omitted, Engine selects the official general-task preset registered for
the loaded model and the rendered prompt mode. The current presets are:

| Model | Prompt mode | Temperature | Top-p | Top-k | Min-p | Presence penalty |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.6-27B | thinking | `1.0` | `0.95` | `20` | `0` | `0` |
| Qwen3.6-27B | non-thinking | `0.7` | `0.80` | `20` | `0` | `1.5` |
| Qwen3.8-27B | thinking | `1.0` | `0.95` | `20` | `0` | `0` |
| Qwen3.8-27B | non-thinking | `0.7` | `0.80` | `20` | `0` | `1.5` |
| Qwen3.6-35B-A3B | thinking | `1.0` | `0.95` | `20` | `0` | `1.5` |
| Qwen3.6-35B-A3B | non-thinking | `0.7` | `0.80` | `20` | `0` | `1.5` |

Frequency penalty is `0` in every registered preset. Qwen's separate precise-coding recommendation
is task-specific and is therefore an explicit override rather than an inferred Engine default.

Repeat `--stop-token-id`, `--stop`, or `--reasoning-stop` to add stop conditions. Use
`--raw-output` to expose the frontend's raw output stream and `--print-token-ids` to include
generated token IDs in diagnostics.

`--ignore-eos` removes the checkpoint's registered `eos_token_id` set from the request stop policy,
so decode continues until `--max-new` is exhausted or the remaining context capacity is reached
(`finish reason` `output-limit` or `context-capacity`) instead of ending on the model's end-of-turn
token. Stop conditions added with `--stop-token-id`, `--stop`, and `--reasoning-stop` are
unaffected. This exists for fixed-length decode work such as sustained long-context soak and
throughput measurement; normal use should leave it off, because generation past the end-of-turn
token is off-distribution and its text is not a product output.

Run `./build/apps/ninfer --help` for the exact option contract.

## Dual-GPU execution

`--tp 2` splits one resident model across two CUDA devices and requires an explicit `--devices A,B`
naming two distinct devices of the same compute capability. `--device` alone selects the single
device used at the default `--tp 1`; when both are given they must agree on the primary device.

```bash
./build/apps/ninfer models/qwen3_8_27b_nvfp4.ninfer \
  --tp 2 --devices 0,1 \
  --max-context 262144 --kv-dtype int8 --kv-capacity auto \
  --messages long_prompt.json --max-new 256 --no-thinking
```

Tensor-parallel execution is implemented for the 27B execution package (`qwen3.6-27b` and
`qwen3.8-27b`, either weight profile). `qwen3.6-35b-a3b` has no tensor-parallel path and rejects
`--tp 2` at startup. `--spec mtp` and optional Qwen3.8 DFlash2 support `--tp 2`, including
compatible-prefix reuse in a resident Engine. Experimental `--vision` is also available at TP2
for artifacts with execution-qualified Vision weights; QUASAR NVFP4 admits TP2 None/MTP; GGUF-derived Q4_K_M rejects it.
Both suffix prefill and exact-frontier
sampling restore the complete state on both devices. The HTTP server enables reuse by default;
separate CLI processes do not share a cache.

`--tp 1 --pp 2 --devices 0,1` instead selects the experimental SM70 Qwen3.8-27B
NVFP4/QUASAR layer pipeline. Device 1 owns layers 0..31; device 0 owns layers 32..63,
the output head and MTP. `--pipeline-chunks 8` submits a bounded prefill wave so the
next first-half chunk overlaps the previous second-half chunk; `1` is the non-overlapped
control. Decode traverses the two stages serially. PP2 supports single-request Text,
None/MTP speculation, prefix reuse and optional sparse RAM-KV, not Vision, DFlash or expert-storage mode.
The choice is fixed at startup: it does not switch to TP2 after prefill or by prompt length.

```bash
./build-v100-tp4/apps/ninfer /Models/ninfer-V100X2/quasar-v3/qwen3_8_27b_nvfp4.ninfer \
  --tp 1 --pp 2 --devices 0,1 --pipeline-chunks 8 \
  --max-context 180000 --prefill-chunk 1024 --kv-dtype int8 \
  --spec mtp --draft-tokens 3 --lm-head-draft --prompt "Write a bounded queue in C++."
```

The 35B-A3B package also supports expert-storage mode on two GPUs without tensor parallelism. Keep
`--tp 1`, select the compute GPU with `--device`, and pass the other GPU as `--storage-device`:

```bash
./build/apps/ninfer models/qwen3_6_35b_a3b.ninfer \
  --device 0 --storage-device 1 --max-context 65536 \
  --kv-dtype int8 --kv-capacity auto --prompt "Hello"
```

This maps the routed expert banks into one primary-device virtual address range; attention, KV,
GDN, sampling, and scheduling remain single-device. The two GPUs must support peer access and
share `sm_70`/`sm_86`/`sm_89` (the option is rejected with `--tp 2`).

The load summary reports weights, KV pool, GDN state, sequence, workspace, CUDA Graph and reserved
bytes per device, plus a free/total row for each. `--no-cuda-graph` runs decode eagerly; at `--tp 2`
that is the same two-stream forward pass without a captured graph, and the tokens are identical.
`--tp 1` is bit-identical to single-device execution.

Speculative decoding at `--tp 2` is output-equivalent to non-speculative decoding rather than
bit-identical: a verify round evaluates the target model over `draft_tokens + 1` columns at once
while an ordinary round evaluates one, which selects different GEMM shapes, so greedy streams can
diverge on a near-tie token. Every committed token is still one the target model's own argmax
selected.

## Context and memory

The registered model IDs have a native context limit of 262,144 tokens, which is the ceiling
`--max-context` is checked against under the default `--rope native`. `--rope yarn` applies YaRN
frequency correction and raises that ceiling to `--yarn-origin` x `--yarn-factor`, up to 1,048,576
tokens; `--yarn-origin` must equal the registered native capacity (262,144); `--yarn-factor`
accepts a finite value in [1.0, 64.0] and defaults to 4.0. YaRN works at either `--tp` width and is
rejected together with `--vision`, `--spec dflash`, or a target with no YaRN rope domain
(`qwen3.6-35b-a3b`). The load summary's
`rope` row reports the resolved mode, factor, origin, effective ceiling and `mscale`. The practical
allocation on one RTX 5090 depends on the selected artifact, media workload, output budget, and
KV-cache type.
Use `--kv-dtype int8` for large context allocations; at `--max-context 1048576` it is mandatory,
because a BF16 pool at that window does not fit two RTX 5090s. The 1,048,576-token configuration is
`--tp 2 --devices A,B --rope yarn --yarn-factor 4.0 --yarn-origin 262144 --kv-dtype int8
--kv-capacity auto`; it reserves 26.93 GiB per device without a speculative backend and 28.42 GiB
with `--spec mtp --draft-tokens 3`. A full-ceiling prefill takes about 19 minutes on the measured
host. The prepared prompt must fit
`--max-context`; generation stops at the remaining context capacity when necessary.
`--kv-capacity N` controls the shared physical Main Text KV pool independently and is rounded up to
the 64-token page size. `--kv-capacity auto` loads the selected weights, measures the remaining GPU
memory, and directly chooses the largest legal page capacity for the complete enabled runtime
layout. This includes the selected speculative backend, fixed sequence state, workspace, Vision
request transient, and CUDA Graph allowance, while leaving the default 1 GiB automatic headroom
unallocated. It does not probe allocations or resize the pool at request time. The single-request
CLI normally leaves the option omitted so it follows
`--max-context`; the distinction matters primarily to a concurrent Engine or server.

At Engine startup NInfer reserves model weights, persistent sequence state, one phase-reused
Program scratch arena, the maximum Vision request-transient buffer when Vision is enabled, and a
separate CUDA Graph driver allowance. Scratch is the maximum of the enabled Text, MTP, DFlash, and
Vision phases, not their sum. Its prefill bound uses
`min(--prefill-chunk,--max-context)`. The request-transient buffer is also frozen at startup; a
media request activates only the needed prefix and performs no project-owned device allocation or
growth.

All weight, sequence, workspace, request-transient, and graph allocations are released when the
Engine is destroyed.

## CPU visual encoding (0.1.2)

Use `--vision --vision-device cpu` to trade visual encoding latency and host RAM for lower GPU
residency. Source codes and FP16 group scales are decoded exactly to one FP32 host copy on load;
there is no new weight quantization. CPU Ops retain BF16 activation/result boundaries, 2-D RoPE,
all causally permitted language keys and all keys within each temporal vision segment. CPU and
CUDA reduction/GEMM arithmetic are not bit-identical, so embeddings and output can differ.
No new GPQA or task-accuracy percentage is available.

CPU visual encoding runs in the submitting thread after the bounded ingress slot is reserved,
before the request joins the GPU FIFO. It reads immutable weights and does not hold the GPU
execution lock; other requests may continue decoding. Explicit submission deadlines and cancellation also bound
CPU work; the ordinary Engine default queue timeout begins after encoding. Request references are
freed after their GPU consumers finish. A Program-local immutable embedding cache retains at most 128 MiB in FIFO order, keyed by media digest, modality and grid;
repeated images do not rerun the CPU tower. This cache is separate from the text KV history budget. Large media still consumes host scratch
space in addition to resident tower weights. Single-card QUASAR supports CPU Vision.
For serving large CPU media, increase `--pending-timeout-ms` (for example `600000`); the server
default of 30 seconds still covers preparation and can expire during CPU encoding. GUI/TUI select
600000 ms when CPU Vision is enabled. The deadline is finite and can still reject oversized work.

`--volta-long-attention` can be combined with GPU or CPU Vision on SM70 27B TP2/TP4 PP1, complete
INT8 group-64 KV, None/MTP and experimental concurrency 1–8. It remains default-off and changes
floating-point association. QUASAR supports `--volta-fast-decode` with either Vision encoder
on TP1/TP2/TP4, with CPU Vision on TP1.
