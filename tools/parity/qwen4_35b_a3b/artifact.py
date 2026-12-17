"""Compare every Qwen4 source word with its bound .ninfer tensor location.

This checker derives expert offsets directly from the source tensor name and
logical bank axes. It does not import the converter's inventory or recipe.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from math import prod
import mmap
from pathlib import Path
import re
import struct

import numpy as np

from tools.artifact.container import Artifact, ArtifactIdentity, TensorObject


EXPERT = re.compile(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\."
                    r"(gate_proj|up_proj|down_proj)\.(weight|weight_scale|weight_scale_2|input_scale)$")
TYPES = {"U8": ("U8", 1), "F8_E4M3": ("FP8_E4M3FN", 1),
         "BF16": ("BF16", 2), "F32": ("FP32", 4), "I64": ("I64", 8)}
RESOURCES = {"model/config.json": "config.json", "model/quantization.json": "hf_quant_config.json",
             "frontend/tiktoken.model": "tiktoken.model",
             "frontend/tokenizer_config.json": "tokenizer_config.json",
             "frontend/generation_config.json": "generation_config.json"}


def verify(model: Path, artifact: Path) -> dict:
    weight_map = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    covered: dict[str, list[tuple[int, int]]] = {}
    tensors = tensor_bytes = 0
    with Artifact(artifact) as target, ExitStack() as stack:
        if target.identity != ArtifactIdentity("qwen4-35b-a3b", "nvfp4"):
            raise ValueError("wrong artifact identity")
        destination = stack.enter_context(artifact.open("rb"))
        for shard in sorted(set(weight_map.values())):
            source = stack.enter_context((model / shard).open("rb"))
            mapping = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                length = struct.unpack_from("<Q", mapping)[0]
                header = json.loads(mapping[8:8 + length])
                for name, descriptor in header.items():
                    if name == "__metadata__":
                        continue
                    if weight_map.get(name) != shard:
                        raise ValueError(f"source index disagrees at {name}")
                    fmt, width = TYPES[descriptor["dtype"]]
                    shape = tuple(descriptor["shape"])
                    size = prod(shape) * width
                    begin, end = descriptor["data_offsets"]
                    if end - begin != size:
                        raise ValueError(f"source size differs at {name}")
                    match = EXPERT.fullmatch(name)
                    if match:
                        layer, expert, projection, field = match.groups()
                        layer, expert = int(layer), int(expert)
                        if not (0 <= layer < 40 and 0 <= expert < 256):
                            raise ValueError(f"invalid expert index {name}")
                        down = projection == "down_proj"
                        bank = "down" if down else "gate_up"
                        object_name = f"text/layers/{layer}/moe/{bank}/{field}"
                        bank_shape = (256, *shape) if down else (256, 2, *shape)
                        if field in ("weight", "weight_scale"):
                            word_bytes = 8 if field == "weight" else 1
                            bank_shape = (256, 64, 32, 32 * word_bytes) if down else (256, 2, 16, 128 * 32 * word_bytes)
                        offset = size * (expert if down else 2 * expert + int(projection == "up_proj"))
                    else:
                        object_name = "native/" + name.replace(".", "/")
                        bank_shape, offset = shape, 0
                        if name.endswith(".input_mix_weight_up.weight"):
                            if descriptor["dtype"] != "BF16" or shape != (8192, 256):
                                raise ValueError(f"invalid HC up source: {name}")
                            bank_shape = (128, 16, 4, 256)
                    obj = target.find(object_name)
                    if not isinstance(obj, TensorObject) or obj.format != fmt or obj.shape != bank_shape:
                        raise ValueError(f"native tensor format/axes differ at {name}")
                    if obj.layout != "contiguous-le-v1" or offset + size > obj.bytes:
                        raise ValueError(f"native tensor layout/range differs at {name}")
                    destination.seek(target.payload_offset + obj.offset + offset)
                    if match and field in ("weight", "weight_scale"):
                        rows, columns = (2048, 512) if down else (512, 2048)
                        word_bytes = 8 if field == "weight" else 1
                        # Invert the physical lane placement from logical source rows.
                        # This checker does not call the converter's forward packing.
                        row = np.arange(32)
                        lane = row % 4 + (row // 4 % 2) * 16 + (row // 8) * 4
                        physical = np.frombuffer(destination.read(size), dtype=np.uint8).reshape(
                            rows // 32, columns // 16, 32, word_bytes)
                        restored = physical[:, :, lane, :].transpose(0, 2, 1, 3).tobytes()
                        original = mapping[8 + length + begin:8 + length + end]
                        if restored != original:
                            raise ValueError(f"original expert code/scale words differ at {name}")
                    elif name.endswith(".input_mix_weight_up.weight"):
                        # Independently gather logical [stream,hidden,k] words
                        # from the artifact's H16/K16/stream tile coordinates.
                        physical = np.frombuffer(destination.read(size), dtype="<u2")
                        row = np.arange(8192, dtype=np.intp)[:, None]
                        column = np.arange(256, dtype=np.intp)[None, :]
                        hidden, stream = row % 2048, row // 2048
                        indices = (((hidden // 16 * 16 + column // 16) * 4 + stream)
                                   * 16 + hidden % 16) * 16 + column % 16
                        if physical[indices].tobytes() != mapping[8 + length + begin:8 + length + end]:
                            raise ValueError(f"original HC up BF16 words differ at {name}")
                    else:
                        for chunk in range(0, size, 8 * 1024 * 1024):
                            count = min(8 * 1024 * 1024, size - chunk)
                            original = mapping[8 + length + begin + chunk:8 + length + begin + chunk + count]
                            if destination.read(count) != original:
                                raise ValueError(f"source words differ at {name}, byte {chunk}")
                    covered.setdefault(object_name, []).append((offset, size))
                    tensors += 1
                    tensor_bytes += size
            finally:
                mapping.close()
                source.close()
            print(f"verified {shard}: {tensors} tensors, {tensor_bytes} bytes", flush=True)
        if tensors != len(weight_map):
            raise ValueError("source coverage is incomplete")
        for name, intervals in covered.items():
            cursor = 0
            for offset, size in sorted(intervals):
                if offset != cursor:
                    raise ValueError(f"source overlap or hole in {name}")
                cursor += size
            if cursor != target.find(name).bytes:
                raise ValueError(f"uncovered destination bytes in {name}")
        for name, filename in RESOURCES.items():
            with target.payload(name) as payload:
                if payload.tobytes() != (model / filename).read_bytes():
                    raise ValueError(f"resource words differ in {name}")
        if set(obj.name for obj in target.objects) != covered.keys() | RESOURCES.keys():
            raise ValueError("unexpected or missing artifact object")
    return {"source_tensors": tensors, "compared_tensor_bytes": tensor_bytes,
            "artifact_tensors": len(covered), "resources": len(RESOURCES),
            "result": "PASS: every native source word preserved at its logical bank position"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.model, args.artifact), indent=2))


if __name__ == "__main__":
    main()
