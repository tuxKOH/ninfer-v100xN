"""Stream native RadixArk Qwen4 words into the sole .ninfer product container.

No source tensor is dequantized or requantized. Expert parent scales remain
multipliers, not rounded reciprocals of the existing NVFP4 divisor format.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from math import prod
from pathlib import Path
import re
import struct
from typing import Iterator

from tools.artifact.container import ArtifactIdentity, ArtifactWriter, ResourceSpec, TensorSpec
from tools.convert.qwen4_35b_a3b.pack import pack_codes, pack_scales, pack_hc_up


DTYPES = {"BF16": ("BF16", 2), "F32": ("FP32", 4), "I64": ("I64", 8),
          "U8": ("U8", 1), "F8_E4M3": ("FP8_E4M3FN", 1)}
EXPERT = re.compile(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\."
                    r"(gate_proj|up_proj|down_proj)\.(weight|weight_scale|weight_scale_2|input_scale)$")
RESOURCES = (("model/config.json", "config.json"),
             ("model/quantization.json", "hf_quant_config.json"),
             ("frontend/tiktoken.model", "tiktoken.model"),
             ("frontend/tokenizer_config.json", "tokenizer_config.json"),
             ("frontend/generation_config.json", "generation_config.json"))


@dataclass(frozen=True)
class SourceTensor:
    path: Path
    offset: int
    size: int
    dtype: str
    shape: tuple[int, ...]

    def chunks(self) -> Iterator[bytes]:
        with self.path.open("rb") as source:
            source.seek(self.offset)
            remaining = self.size
            while remaining:
                block = source.read(min(remaining, 8 * 1024 * 1024))
                if not block:
                    raise ValueError(f"truncated source tensor in {self.path}")
                remaining -= len(block)
                yield block


@dataclass(frozen=True)
class ObjectRecipe:
    spec: TensorSpec
    parts: tuple[str, ...]


def source_inventory(directory: Path) -> dict[str, SourceTensor]:
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    result: dict[str, SourceTensor] = {}
    for shard in sorted(set(index.values())):
        path = directory / shard
        with path.open("rb") as source:
            length = struct.unpack("<Q", source.read(8))[0]
            header = json.loads(source.read(length))
        header.pop("__metadata__", None)
        for name, tensor in header.items():
            if index.get(name) != shard or name in result:
                raise ValueError(f"source index disagrees with {shard}: {name}")
            dtype, shape = tensor["dtype"], tuple(tensor["shape"])
            if dtype not in DTYPES:
                raise ValueError(f"unsupported source dtype {name}: {dtype}")
            begin, end = tensor["data_offsets"]
            size = prod(shape) * DTYPES[dtype][1]
            if end - begin != size or 8 + length + end > path.stat().st_size:
                raise ValueError(f"invalid or truncated tensor {name}")
            result[name] = SourceTensor(path, 8 + length + begin, size, dtype, shape)
    if set(result) != set(index):
        raise ValueError("source tensor inventory is incomplete")
    return result


def validate_config(config: dict) -> None:
    if config.get("model_type") != "qwen4_moe":
        raise ValueError("Qwen4 MoE checkpoint required")
    expected = {"hidden_size": 2048, "num_hidden_layers": 40, "num_experts": 256,
                "num_experts_per_tok": 8, "moe_intermediate_size": 512,
                "hc_count": 4, "hc_lowrank": 256, "ngram_size": 3,
                "heads_per_ngram": 8, "indexer_budget": 2048,
                "indexer_compress_ratio": 4, "max_position_embeddings": 1048576}
    for name, value in expected.items():
        if config["text_config"].get(name) != value:
            raise ValueError(f"Qwen4 source config differs at {name}")
    if config.get("quantization_config", {}).get("quant_method") != "modelopt":
        raise ValueError("native ModelOpt NVFP4 source required")


def recipes(source: dict[str, SourceTensor]) -> tuple[ObjectRecipe, ...]:
    result = []
    used: set[str] = set()
    for layer in range(40):
        for projection in ("gate_up", "down"):
            source_projections = ("gate_proj", "up_proj") if projection == "gate_up" else ("down_proj",)
            for field in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
                parts = tuple(f"model.language_model.layers.{layer}.mlp.experts.{expert}.{p}.{field}"
                              for expert in range(256) for p in source_projections)
                first = source[parts[0]]
                expected_shape = ((512, 1024) if projection == "gate_up" else (2048, 256)) \
                    if field == "weight" else ((512, 128) if projection == "gate_up" else (2048, 32)) \
                    if field == "weight_scale" else ()
                expected_dtype = "U8" if field == "weight" else "F8_E4M3" if field == "weight_scale" else "F32"
                if any(source[name].shape != expected_shape or source[name].dtype != expected_dtype for name in parts):
                    raise ValueError(f"invalid expert tensor shape/dtype at {layer}/{projection}/{field}")
                # Original code/scale words are stored in N32/K16 QPN order.
                # TP gate/up slices complete N tiles; down slices K groups.
                # Scalar controls remain independent original FP32 parents.
                if field in ("weight", "weight_scale"):
                    word_bytes = 8 if field == "weight" else 1
                    shape = (256, 2, 16, 128 * 32 * word_bytes) if projection == "gate_up" \
                        else (256, 64, 32, 32 * word_bytes)
                else:
                    shape = (256, len(source_projections), *expected_shape) if projection == "gate_up" \
                        else (256, *expected_shape)
                result.append(ObjectRecipe(TensorSpec(
                    f"text/layers/{layer}/moe/{projection}/{field}", shape,
                    DTYPES[first.dtype][0], "contiguous-le-v1"), parts))
                used.update(parts)
    for name in sorted(source):
        if name in used:
            continue
        if EXPERT.fullmatch(name):
            raise ValueError(f"unconsumed expert tensor: {name}")
        tensor = source[name]
        # These native fields are target-private checkpoint bindings. They remain
        # typed tensors, not opaque resources or a second inference artifact lane.
        object_name = "native/" + name.replace(".", "/")
        shape = tensor.shape
        if name.endswith(".input_mix_weight_up.weight"):
            if tensor.dtype != "BF16" or shape != (8192, 256):
                raise ValueError(f"invalid HC up source shape/dtype: {name}")
            shape = (128, 16, 4, 256)
        result.append(ObjectRecipe(TensorSpec(object_name, shape,
            DTYPES[tensor.dtype][0], "contiguous-le-v1"), (name,)))
        used.add(name)
    if used != set(source):
        raise ValueError("source coverage differs from conversion recipe")
    return tuple(result)


def convert(model: Path, output: Path) -> dict:
    validate_config(json.loads((model / "config.json").read_text()))
    source = source_inventory(model)
    plan = recipes(source)
    resources = [(ResourceSpec(name, "raw-bytes-v1", (model / filename).stat().st_size), model / filename)
                 for name, filename in RESOURCES]
    specs = [spec for spec, _ in resources] + [item.spec for item in plan]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".partial")
    with ArtifactWriter(temporary, ArtifactIdentity("qwen4-35b-a3b", "nvfp4"), specs) as writer:
        for spec, path in resources:
            writer.write(spec.name, path.read_bytes())
        for number, recipe in enumerate(plan):
            def chunks():
                for name in recipe.parts:
                    match = EXPERT.fullmatch(name)
                    if match and match[4] in ("weight", "weight_scale"):
                        rows, columns = (2048, 512) if match[3] == "down_proj" else (512, 2048)
                        original = b"".join(source[name].chunks())
                        transform = pack_codes if match[4] == "weight" else pack_scales
                        yield transform(original, rows, columns)
                    elif name.endswith(".input_mix_weight_up.weight"):
                        yield pack_hc_up(b"".join(source[name].chunks()))
                    else:
                        yield from source[name].chunks()
            writer.write(recipe.spec.name, chunks())
            if number % 128 == 0:
                print(f"wrote {number + 1}/{len(plan)} tensors", flush=True)
    temporary.replace(output)
    report = {"model_id": "qwen4-35b-a3b", "weights_id": "nvfp4",
              "source_tensors": len(source), "artifact_tensors": len(plan),
              "artifact_resources": len(resources), "artifact_bytes": output.stat().st_size,
              "source_tensor_bytes": sum(item.size for item in source.values()),
              "conversion": "exact native words; expert N32/K16 and HC up H16/K16/stream permutations without requantization",
              "expert_layout": "qpn-n32-k16-v1", "hc_up_layout": "h16-k16-stream4-v1"}
    output.with_suffix(output.suffix + ".conversion.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(convert(args.model, args.out), indent=2))


if __name__ == "__main__":
    main()
