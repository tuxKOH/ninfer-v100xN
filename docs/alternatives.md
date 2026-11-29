# Alternative models and experiments

QUASAR is the recommended model for Text and Vision. This page retains Q4_K_M conversion and the QUASAR Vision startup route. These profiles have their own numerical and memory constraints.

Vision is opt-in on TP2 and experimental TP4. QUASAR passes the existing TP2/MTP4 prefix integration test at 4096
capacity, including the visual-prefix bridge, changed/appended media and stop/resume. The
older official-NVFP4 profile has a separately unresolved cached/cold greedy difference.
The launch profile below uses cold requests with `--no-prefix-reuse`; users may enable
QUASAR prefix reuse manually. Vision uses None or MTP speculation.

For the alternative Q4_K_M profile, convert the local LM Studio source once (Python 3.11 with NumPy):

```bash
python3 -m tools.convert.qwen3_8_27b.convert_gguf \
  --model /Models/LM-Studio-models/lmstudio-community/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf \
  --mmproj /Models/LM-Studio-models/lmstudio-community/Qwen3.8-27B-GGUF/mmproj-Qwen3.8-27B-BF16.gguf \
  --out /Models/ninfer-V100X2/qwen3_8_27b_q4_k_m.ninfer
```

Run Q4_K_M with the unchanged launcher defaults (devices `0,1`, 180K capacity, 4K prefill chunks, INT8 KV,
MTP3 and optimized draft head):

```bash
tools/v100/ninfer-v100x2.sh \
  --prompt "Explain prefill and decode in three sentences." \
  --max-new 128 --greedy --no-thinking
```

Set `NINFER_V100X2_ARTIFACT`, `NINFER_V100X2_DEVICES`, `NINFER_V100X2_MAX_CONTEXT`,
`NINFER_V100X2_PREFILL_CHUNK`, `NINFER_V100X2_KV_DTYPE`, or
`NINFER_V100X2_DRAFT_TOKENS` to override the launcher defaults. The launcher does not constrain
host CPU affinity; benchmark CPU use should remain below the operator's 85% ceiling.

### Experimental TP2 Vision

Use the QUASAR v3 artifact; GGUF-derived Q4_K_M cannot enable Vision. The profile below
uses 98K text capacity and 4096 visual tokens, sufficient for the bundled five-second video.
A chart image also passes at 180K capacity with 1024 visual tokens; these are capacity
configurations, not measurements of an equally occupied prompt. `--vision-max-tokens` bounds merged visual tokens, while the complete
text-plus-media prompt must also fit `--max-context`.

```bash
env LD_LIBRARY_PATH="$PWD/build/_deps/install/lib:/usr/local/cuda-12.8/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  build-v100/apps/ninfer-serve /Models/ninfer-V100X2/quasar-v3/qwen3_8_27b_nvfp4.ninfer \
  --host 127.0.0.1 --port 8080 --tp 2 --devices 0,1 --max-concurrency 1 \
  --max-context 98304 --kv-capacity 98304 --kv-dtype int8 --prefill-chunk 1024 \
  --spec mtp --draft-tokens 4 --lm-head-draft \
  --vision --vision-max-tokens 4096 --no-prefix-reuse --default-max-tokens 512 --no-thinking
```

This disables Engine prefix reuse for all requests on this server, including text. It does not
disable the separate immutable-media preprocessing cache. The recommended QUASAR text profile
keeps prefix reuse. See [multimodal requests](serving.md#multimodal-request) and
[known Vision test limitation](../tests/README.md#experimental-tp2-vision-status).

## DSpine live proposal experiment

The official 27B checkpoint uses five draft layers, causal 8192-token sliding attention,
up to 15 drafts, and target feature layers `1,16,31,46,61`. DFlash2 uses
`5,19,33,47,61` and a 2048-token window in its local draft layers.
[Official checkpoint](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16) ·
[Windows NInfer port](https://github.com/mengwuzhuanshou/ninfer-windows-dspine) ·
[Volta implementation](https://github.com/hac01/v100fast-qwen38-27b).

The experimental benchmark runs the official DSpine weights using FP16 GEMMs on Volta
with explicit BF16 activation rounding. The worker reads the QUASAR W8 embedding and
output-head rows, runs the causal draft, and applies its code bridge and top-16 serial
refinement. Each round sends the candidates to NInfer's TP2 or TP4 target verifier.
The next draft receives feature rows only from the committed prefix. The in-process
route passes CUDA buffers directly between the target and PyTorch. It can pack the draft
projections for the Volta small-M kernel, quantize the packed matrices per output row
to W8, and shard the draft vocabulary projection across the first two target GPUs.
The W8 conversion changes draft arithmetic. A CUDA Graph can replay the five draft
layers from a persistent FP16 KV ring while the target runs eagerly. Decode timing
includes draft, target verification and state commit. The socket reference includes
its additional transport cost.
[Measured comparison](performance.md#tp2-and-tp4-speculative-decode-comparison).

To reproduce, build NInfer with CUDA 12.8 and `sm_70` first. Use a PyTorch CUDA
environment with Volta support, NumPy and safetensors for the worker. The draft directory
contains the official `config.json` and `model.safetensors`.

```bash
python3 tools/v100/dspine/build.py build /tmp/ninfer-dspine
export CUDA_VISIBLE_DEVICES=0,1
bash tools/v100/dspine/run.sh /tmp/ninfer-dspine/dspine-live python3 \
  "$QUASAR" "$DSPINE_DIR" docs/assets/tp4-concurrency/prompts/code-chat-2048.ids \
  docs/assets/tp4-concurrency/prompts/code-chat-85000.ids /tmp/dspine-results
```

For native controls, call the same `dspine-live` binary with
`ARTIFACT PROMPT 2048 256 mtp eager` or `ARTIFACT PROMPT 85000 256 dflash eager`
and the corresponding saved prompt. For the reasoning controls, use
`ARTIFACT tools/v100/dspine/frontend-task.txt 0 8192 BACKEND eager EFFORT`.
The reasoning backends are `mtp3`, `mtp` and `dflash`, with `xhigh` or `medium`.

For the in-process packed W8 route, use the Python shared library and site-packages
directory from the same Volta-compatible PyTorch environment. This example uses Python
3.12 and a TP2 target. Use `CUDA_VISIBLE_DEVICES=0,1,2,3 NINFER_BENCH_TP=4` for TP4.

```bash
/usr/local/cuda-12.8/bin/nvcc -arch=sm_70 -O3 --shared -Xcompiler=-fPIC \
  tools/v100/dspine/small_m.cu -o /tmp/ninfer-dspine/libdspine-small-m.so
export PYTHONPATH="$PWD/tools/v100/dspine:/path/to/venv/lib/python3.12/site-packages"
export NINFER_DSPINE_PYTHON=/path/to/libpython3.12.so.1.0
export NINFER_DSPINE_DRAFT="$DSPINE_DIR"
export NINFER_DSPINE_SMALL_M=/tmp/ninfer-dspine/libdspine-small-m.so
export NINFER_DSPINE_W8=1 NINFER_DSPINE_SPLIT_HEAD=1 NINFER_DSPINE_DRAFT_GRAPH=1
export NINFER_DSPINE_DRAFTS=15 NINFER_DSPINE_OUTPUT_BUDGET=256
CUDA_VISIBLE_DEVICES=0,1 NINFER_BENCH_TP=2 /tmp/ninfer-dspine/dspine-live \
  "$QUASAR" docs/assets/tp4-concurrency/prompts/code-chat-2048.ids 2048 256 dspine eager
```

## ESP on benign prompt pairs

WebUI, PyQt and the TUI expose the experiment as a startup strength for QUASAR v3 TP2 and TP4.
Their bundled calibration contains the fitted vectors from the 12 benign wording pairs below.
[Serving configuration](serving.md#esp-residual-projection)

Strata projects the residual onto the orthogonal complement of a per-layer direction. Its
released vectors are for Flash Next. This QUASAR TP2 probe fit unit directions from 12 matched
wording pairs at layers 4–44, after the layer residual, with an FP64 projection check at width
5120. The held-out set used 12 different short definition prompts and 12 neutral controls.
At strength 0.25 the single clear held-out over-refusal became an explanation, and 5 of the 12
neutral outputs changed. At strength 1, the held-out case produced a malformed answer despite
the absence of the refusal text. A random direction left the held-out refusal. [Strata ESP](https://github.com/Niko1221/Strata/tree/main/docs/bench-results/2026-09-27-esp)

The three-turn harness repeated a benign definition conversation and a code review
with ESP off, enabled throughout only response 1, enabled throughout responses 1 and 2, or
enabled throughout all three responses. Every next request used the actual transcript of its
own run. The harness used a 0.25 projection, eager TP2, and cold prefill on every request.
All four first requests after disabling ESP reproduced their exact token IDs on an off-mode
retry with identical messages.

On the definition conversation, the baseline refused the first two turns. Projection on the
first response alone produced a definition, and both later responses answered with projection
off. Extending it through the second response produced a shorter second answer and the same
third response. The review answered all three turns under each setting. With only
the first response projected, the second answer reached the 512-token output limit, while the
baseline's second answer ended at 418 tokens. This small paired test shows transcript carryover
and leaves model quality unquantified. The in-process harness used cold prefill for every
request and measured transcript carryover.

The serving integration was checked with ESP at 0.25 on two NVLink V100-SXM2 16 GB cards
using CUDA 12.8 and INT8 KV. Eager and CUDA Graph returned identical text, finish reasons
and output counts for the two greedy fixtures with None and MTP4, at 4096 context capacity.
Streaming prefix hits matched cold non-streaming replies. The MTP4 hot reload repeated
the projected reply with a cold cache. The launcher settings at 180000 capacity and a
2560-token prefill chunk also served a 2882-token input and reused its full prefix.

The same 4096-capacity fixtures passed on four NVLink V100-SXM2 16 GB cards.
With ESP at 0.25, TP4 matched eager and CUDA Graph replies and output counts in both
None and MTP4. Streaming prefix hits and the MTP4 hot reload passed. The deployed TP4
MTP4 profile at 180000 capacity served the 2882-token input over HTTP and reused its full prefix.
