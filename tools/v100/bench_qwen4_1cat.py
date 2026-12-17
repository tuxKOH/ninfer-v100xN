#!/usr/bin/env python3
"""Run frozen single-request Qwen4 workloads with one 1Cat 1.6.1 engine."""
import argparse
import copy
import dataclasses
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time


VERSION = "1.6.1+cu128"
MODEL_STOP = 248044
EOS_IDS = (248044, 248046)
SPEC = "vllm:spec_decode_"
COUNTERS = ("num_drafts", "num_draft_tokens", "num_accepted_tokens", "num_accepted_tokens_per_pos")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--model", required=True)
    p.add_argument("--method", choices=("dflash", "mtp"), default="dflash")
    p.add_argument("--draft")
    p.add_argument("--workload", action="extend", nargs="+", type=Path, required=True)
    p.add_argument("--result", type=Path, required=True)
    p.add_argument("--repetitions", type=int, default=1)
    p.add_argument("--capacity", type=int, default=262144)
    p.add_argument("--chunk", type=int, default=4096)
    p.add_argument("--memory-fraction", type=float, default=.92)
    # 1Cat parses explicit kernel keys from the original sys.argv as well.
    p.add_argument("--kernel-config", type=json.loads, required=True, help="Inline JSON object")
    p.add_argument("--stop-policy", choices=("model", "ninfer"), default="model",
                   help="For natural completion use model EOS, or just the NInfer harness ID 248044")
    warmup = p.add_mutually_exclusive_group()
    warmup.add_argument("--warmup-tokens", type=int, default=16)
    warmup.add_argument("--no-warmup", dest="warmup_tokens", action="store_const", const=0)
    p.add_argument("--dry-run", action="store_true", help="Validate all inputs without importing vLLM")
    args = p.parse_args()
    if args.method == "dflash" and not args.draft:
        p.error("DF2-7 requires --draft")
    if args.repetitions < 1 or args.warmup_tokens < 0 or args.chunk < 1:
        p.error("Invalid repetitions, warmup or prefill chunk")
    if not isinstance(args.kernel_config, dict):
        p.error("--kernel-config must be an inline JSON object")
    return args


def token_hash(ids):
    # Matches benchmark-cat.py and the historical code fixture digest.
    return hashlib.sha256(",".join(map(str, ids)).encode("ascii")).hexdigest()


def read_suite(path, capacity):
    payload = path.read_bytes()
    suite = json.loads(payload)
    sample = suite["sampling"]
    budget = sample["max_completion_tokens"]
    require(sample["temperature"] == 0 and sample["thinking_budget"] is None and
            type(budget) is int and 2 <= budget <= 65536, f"Invalid greedy sampling in {path}")
    require(type(sample.get("ignore_eos", False)) is bool, f"Invalid ignore_eos in {path}")
    require(not sample["enable_thinking"] or sample["reasoning_effort"] == "xhigh",
            f"Only XHigh and off prompts supported in {path}")
    tasks = suite["requests"]
    require(tasks and len(set(x["id"] for x in tasks)) == len(tasks), f"Empty or duplicate tasks in {path}")
    for task in tasks:
        ids = task["prompt_token_ids"]
        require(0 < len(ids) == task["prompt_tokens"] and len(ids) + budget <= capacity and
                all(type(n) is int and 0 <= n < 248320 for n in ids),
                f"Invalid token IDs, count or capacity in {path} task {task['id']}")
        task["prompt_ids_sha256"] = token_hash(ids)
    return {"path": str(path), "name": suite.get("name", path.stem), "sampling": sample,
            "sha256": hashlib.sha256(payload).hexdigest(), "requests": tasks}


def llm_config(args):
    spec = {"method": args.method, "num_speculative_tokens": 7 if args.method == "dflash" else 4,
            "kv_cache_dtype": "float16"}
    if args.method == "dflash":
        spec["model"] = args.draft
    return {
        "model": args.model, "tensor_parallel_size": 4, "decode_context_parallel_size": 1,
        "skip_tokenizer_init": True, "dtype": "half", "max_model_len": args.capacity,
        "max_num_seqs": 1, "max_num_batched_tokens": args.chunk, "enable_chunked_prefill": True,
        "enable_prefix_caching": False, "kv_cache_dtype": "float16", "attention_backend": "FLASH_ATTN_V100",
        "speculative_config": spec, "kernel_config": args.kernel_config,
        "limit_mm_per_prompt": {"image": 0, "video": 0, "audio": 0},
        "gpu_memory_utilization": args.memory_fraction, "ple_offload": "auto",
        "trust_remote_code": True, "disable_log_stats": False, "seed": 0,
    }


def resolved_config(engine):
    cfg = engine.vllm_config
    spec = cfg.speculative_config
    kc = cfg.kernel_config
    layer = kc.layer_execution
    sparse = kc.sm70_sparse
    budget = getattr(cfg.model_config.hf_text_config, "indexer_budget", None)
    return {
        "dtype": str(cfg.model_config.dtype), "max_model_len": cfg.model_config.max_model_len,
        "tp": cfg.parallel_config.tensor_parallel_size, "dcp": cfg.parallel_config.decode_context_parallel_size,
        "concurrency": cfg.scheduler_config.max_num_seqs, "chunk": cfg.scheduler_config.max_num_batched_tokens,
        "chunked_prefill": cfg.scheduler_config.enable_chunked_prefill,
        "prefix_caching": cfg.cache_config.enable_prefix_caching,
        "target_kv": cfg.cache_config.cache_dtype, "draft_kv": spec.kv_cache_dtype,
        "method": spec.method, "mtp_drafts": spec.num_speculative_tokens,
        "local_argmax": spec.use_local_argmax_reduction, "graph": str(cfg.compilation_config.cudagraph_mode),
        "draft_model": spec.model, "ngram_assist": spec.ngram_assist,
        "sm70_dflash2": dataclasses.asdict(spec.sm70_dflash2),
        "draft_dtype": str(spec.draft_model_config.dtype),
        "draft_parallel_size": spec.draft_parallel_config.tensor_parallel_size,
        "kernel_config": {
            "qsa_dense_short_context": kc.qsa_dense_short_context,
            "layer_execution": {
                "hc_prefill_sequence_parallel": layer.hc_prefill_sequence_parallel,
                "hc_prefill_peer_norm": layer.hc_prefill_peer_norm,
            },
            "sm70_sparse": {"qsa_prefill_tp_rows": sparse.qsa_prefill_tp_rows},
        },
        "indexer_budget": budget,
        "qsa_dense_short_context_budget": budget if kc.qsa_dense_short_context else None,
        "auto_profile": getattr(cfg, "sm70_auto_profile_report", None),
        "generation_eos": engine.input_processor.generation_config_fields.get("eos_token_id"),
    }


def check_resolved(args, cfg):
    checks = {"max_model_len": args.capacity, "tp": 4, "dcp": 1, "concurrency": 1,
              "chunk": args.chunk, "chunked_prefill": True, "prefix_caching": False,
              "target_kv": "float16", "draft_kv": "float16", "method": args.method,
              "mtp_drafts": 7 if args.method == "dflash" else 4}
    for key, value in checks.items():
        require(cfg[key] == value, f"Resolved {key}={cfg[key]!r}, requested {value!r}")
    require("NONE" not in cfg["graph"], "Expected CUDA Graphs")
    actual = cfg["kernel_config"]
    for name in ["qsa_dense_short_context", "layer_execution", "sm70_sparse"]:
        if name not in args.kernel_config:
            continue
        want = args.kernel_config[name]
        got = actual[name]
        if isinstance(got, dict):
            for subkey in got.keys() & want.keys():
                require(got[subkey] == want[subkey],
                        f"Resolved {name}.{subkey}={got[subkey]}, requested {want[subkey]}")
        else:
            require(got == want, f"Resolved {name}={got}, requested {want}")


def snapshot(llm):
    values = {}
    for metric in llm.get_metrics():
        if metric.name.startswith(SPEC):
            key = metric.name[len(SPEC):]
            if key in COUNTERS:
                require(key not in values, f"Duplicate speculative metric {key}")
                values[key] = list(metric.values) if hasattr(metric, "values") else metric.value
    return values


def delta(before, after, width):
    counters = {}
    for key in COUNTERS:
        value = after[key]
        if isinstance(value, list):
            counters[key] = [a - b for a, b in zip(value, before.get(key, [0] * len(value)), strict=True)]
        else:
            counters[key] = value - before.get(key, 0)
    pos = counters["num_accepted_tokens_per_pos"]
    total = counters["num_draft_tokens"]
    accepted = counters["num_accepted_tokens"]
    require(len(pos) == width and 0 <= accepted <= total <= width * counters["num_drafts"],
            f"Inconsistent speculative counters {counters}")
    return {"draft_window": width, "rounds": counters["num_drafts"], "drafted_tokens": total,
            "accepted_tokens": accepted, "accepted_per_position": pos, **counters}


def sampling_options(sample, stop_policy, warmup_tokens):
    cap = warmup_tokens or sample["max_completion_tokens"]
    fixed = sample.get("ignore_eos", False)
    # With skip_tokenizer_init, 1Cat can still extend stop IDs from generation_config.
    # To reproduce the NInfer harness exactly, suppress that automatic extension
    # and retain its explicit stop ID. Explicit IDs work independently of ignore_eos.
    return {"temperature": 0, "max_tokens": cap, "min_tokens": cap if fixed else 0,
            "ignore_eos": fixed or stop_policy == "ninfer",
            "stop_token_ids": [] if fixed else [MODEL_STOP], "detokenize": False, "seed": 0}


def cpu_cgroup_snapshot():
    """Read aggregate cgroup-v2 CPU counters, including all engine workers."""
    try:
        membership = Path("/proc/self/cgroup").read_text().splitlines()
        group = next(line[3:] for line in membership if line.startswith("0::"))
        directory = Path("/sys/fs/cgroup") / group.lstrip("/")
        counters = dict(line.split() for line in (directory / "cpu.stat").read_text().splitlines())
        return {"path": group, "cpu_max": (directory / "cpu.max").read_text().strip(),
                "counters": {key: int(value) for key, value in counters.items()}}
    except (OSError, StopIteration, ValueError):
        return None


def cpu_cgroup_delta(before, after):
    if before is None or after is None or before["path"] != after["path"]:
        return None
    return {key: after["counters"][key] - value for key, value in before["counters"].items()
            if key in after["counters"]}


def measure(llm, request_id, task, sample, args, warmup=0):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    engine = llm.llm_engine
    ids = task["prompt_token_ids"]
    prompt = TokensPrompt(prompt_token_ids=ids)
    kwargs = sampling_options(sample, args.stop_policy, warmup)
    params = SamplingParams(**copy.deepcopy(kwargs))
    # Resolve the same fields as InputProcessor on an independent copy for the report.
    probe = copy.deepcopy(params)
    probe.update_from_generation_config(engine.input_processor.generation_config_fields, None)
    stops = sorted(set(probe.stop_token_ids or []))
    fixed = sample.get("ignore_eos", False)
    if not fixed and args.stop_policy == "ninfer":
        require(stops == [MODEL_STOP], f"Unexpected NInfer comparison stops {stops}")
    require(not engine.has_unfinished_requests(), "Unexpected concurrent request")
    first = final = first_cpu = None
    steps = []
    before = snapshot(llm)
    before_cpu = cpu_cgroup_snapshot()
    started = time.perf_counter()
    internal = engine.add_request(request_id, prompt, params)
    while engine.has_unfinished_requests():
        batch = engine.step()
        now = time.perf_counter()
        for item in batch:
            require(item.request_id in (request_id, internal), "Unexpected request identity")
            count = len(item.outputs[0].token_ids)
            if count and first is None:
                require(count == 1, "First publication must contain exactly one token")
                first = now
                first_cpu = cpu_cgroup_snapshot()
            if count:
                steps.append([count, now - started])
            if item.finished:
                final = item
    ended = time.perf_counter()
    after_cpu = cpu_cgroup_snapshot()
    after = snapshot(llm)
    require(first is not None and final is not None, f"Missing output for {request_id}")
    require(list(final.prompt_token_ids) == ids and token_hash(ids) == task["prompt_ids_sha256"],
            "Engine changed the frozen input")
    require(final.num_cached_tokens == 0 and not final.metrics.is_corrupted, "Cached or corrupt output")
    output = final.outputs[0]
    generated = list(output.token_ids)
    n = len(generated)
    budget = kwargs["max_tokens"]
    require(0 < n <= budget and (not fixed or n == budget), f"Unexpected completion length {n}/{budget}")
    require(warmup or (n > 1 and ended > first), "Scored task has no decode interval")
    width = 7 if args.method == "dflash" else 4
    counters = delta(before, after, width)
    if fixed and not warmup:
        require(counters["drafted_tokens"] > 0, "No speculative work in fixed-length measurement")
    decode = ended - first
    total = ended - started
    stop_count = sum(token in EOS_IDS for token in generated)
    return {
        "id": task["id"], "request_id": request_id, "scored": not warmup,
        "prompt_tokens": len(ids), "prompt_ids_sha256": task["prompt_ids_sha256"],
        "requested_output_tokens": budget, "output_tokens": n, "timed_output_tokens": n - 1,
        "nonterminal_output_tokens": n - stop_count, "stop_token_present": bool(stop_count),
        "ids": generated, "finish_reason": output.finish_reason, "stop_reason": output.stop_reason,
        "truncated": output.finish_reason == "length", "semantic_quality_evaluated": False,
        "reused_tokens": final.num_cached_tokens, "first_token_s": first - started,
        "total_s": total, "decode_wall_s": decode, "host_request_s": total,
        "committed_wall_tok_s": (n - 1) / decode if decode else 0,
        "host_request_tok_s": n / total, "metrics": dataclasses.asdict(final.metrics),
        "sampling": kwargs, "effective_stop_token_ids": stops,
        "counters": counters, "step_positions": steps,
        "cpu_cgroup": {"before": before_cpu, "first_publication": first_cpu, "after": after_cpu,
                       "request_delta": cpu_cgroup_delta(before_cpu, after_cpu),
                       "decode_delta": cpu_cgroup_delta(first_cpu, after_cpu),
                       "note": "Aggregate engine/worker cgroup counters, not wall durations. "
                               "One first-publication snapshot is included in decode timing; "
                               "before/after snapshots are outside the request timer."},
    }

def aggregate(rows):
    n = sum(row["output_tokens"] for row in rows)
    timed = sum(row["timed_output_tokens"] for row in rows)
    decode = sum(row["decode_wall_s"] for row in rows)
    host = sum(row["host_request_s"] for row in rows)
    width = rows[0]["counters"]["draft_window"]
    counters = {key: sum(row["counters"][key] for row in rows)
                for key in ("rounds", "drafted_tokens", "accepted_tokens")}
    counters["draft_window"] = width
    counters["accepted_per_position"] = [
        sum(row["counters"]["accepted_per_position"][i] for row in rows) for i in range(width)]
    return {"completed_tasks": len(rows), "output_tokens": n, "timed_output_tokens": timed,
            "decode_wall_s": decode, "host_request_s": host, "engine_total_s": host,
            "committed_wall_tok_s": timed / decode, "host_request_tok_s": n / host,
            "counters": counters, "semantic_quality_evaluated": False}


def run(args, suites):
    from vllm import LLM

    version = importlib.metadata.version("1cat-vllm")
    require(version == VERSION, f"Expected {VERSION}, found {version}")
    config = llm_config(args)
    report = {
        "schema": 1, "runtime": "1cat-vllm", "version": version, "mode": args.method,
        "configuration": config, "repetitions": args.repetitions, "stop_policy": args.stop_policy,
        "workloads": [{k: v for k, v in s.items() if k != "requests"} for s in suites],
        "measurement": "sum(output_tokens-1)/sum(total_s-first_token_s), first engine.step publication "
                       "through engine drain. Host timing starts before add_request. Metrics, hashes, "
                       "file output and warmup are excluded. See aggregate_by_workload for each suite.",
        "mixed": [], "aggregate_by_workload": {}, "status": "loading",
    }
    path = args.result
    path.parent.mkdir(parents=True, exist_ok=True)
    # Reserve this output once. Subsequent snapshots replace only this run's report.
    with path.open("x") as out:
        json.dump(report, out)

    def save():
        tmp = path.with_name(path.name + ".partial")
        tmp.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False, default=str) + "\n")
        tmp.replace(path)

    llm = None
    try:
        started = time.perf_counter()
        llm = LLM(**copy.deepcopy(config))
        report["load_seconds"] = time.perf_counter() - started
        actual = report["resolved_configuration"] = resolved_config(llm.llm_engine)
        print("Resolved switches", json.dumps(actual["kernel_config"]), "budget", actual["indexer_budget"], flush=True)
        check_resolved(args, actual)
        report["status"] = "running"
        save()
        if args.warmup_tokens:
            warm = suites[0]
            report["warmup"] = measure(llm, "warmup", warm["requests"][0], warm["sampling"], args,
                                       args.warmup_tokens)
            save()
        for suite_index, suite in enumerate(suites):
            group_start = len(report["mixed"])
            for repetition in range(1, args.repetitions + 1):
                for index, task in enumerate(suite["requests"]):
                    uid = f"s{suite_index}-r{repetition}-t{index}-{task['id']}"
                    row = measure(llm, uid, task, suite["sampling"], args)
                    row.update(workload=suite["name"], workload_index=suite_index, repetition=repetition)
                    report["mixed"].append(row)
                    report["aggregate"] = aggregate(report["mixed"])
                    report["aggregate_by_workload"][str(suite_index)] = aggregate(report["mixed"][group_start:])
                    save()
                    print(f"{uid} {row['committed_wall_tok_s']:.3f} tok/s  "
                          f"out={row['output_tokens']} finish={row['finish_reason']} "
                          f"TTFT={row['first_token_s']:.4f}s", flush=True)
        report["status"] = "complete"
        save()
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        save()
        raise
    finally:
        if llm is not None:
            llm.llm_engine.engine_core.shutdown()


def main():
    args = parse_args()
    suites = [read_suite(path, args.capacity) for path in args.workload]
    require(suites[0]["requests"][0]["prompt_tokens"] + args.warmup_tokens <= args.capacity,
            "Warmup would exceed context capacity")
    if args.dry_run:
        for suite in suites:
            cases = [(t["id"], t["prompt_tokens"], t["prompt_ids_sha256"][:12]) for t in suite["requests"]]
            print(suite["name"], cases, sampling_options(suite["sampling"], args.stop_policy, 0))
        count = sum(len(s["requests"]) for s in suites) * args.repetitions
        print(f"Prepared {count} scored requests. Warmup budget {args.warmup_tokens}.")
        print("Requested kernel config", json.dumps(args.kernel_config))
        return
    run(args, suites)


if __name__ == "__main__":
    main()
