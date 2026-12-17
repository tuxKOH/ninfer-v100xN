"""Append offline TP4 MoE instruction operands to a Qwen4 W16 .ninfer artifact."""

from __future__ import annotations

import argparse
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.artifact.container import (
    Artifact, MAGIC, PREFIX, PAYLOAD_ALIGNMENT, TensorObject, TensorSpec,
    align_up, encode_directory, plan_objects,
)
from tools.convert.qwen4_35b_a3b.hcx_w16 import (
    DESTINATION as W16, reflink_payload, write_exact,
)
from tools.convert.qwen4_35b_a3b.mtp_fc32 import DESTINATION as W16_FC
from tools.convert.qwen4_35b_a3b.pack import pack_moe_controls


def banks():
    for layer in range(40):
        yield f"native/model/language_model/layers/{layer}/mlp", f"experimental/moe-controls/layers/{layer}"
    yield "native/mtp/layers/0/mlp", "experimental/moe-controls/draft"


def source_bytes(artifact, name, rows):
    obj = artifact.find(name)
    if (not isinstance(obj, TensorObject) or obj.shape != (rows, 2048) or
            obj.format != "BF16" or obj.layout != "contiguous-le-v1"):
        raise ValueError(f"{name} requires original BF16 [{rows},2048]")
    with artifact.payload(obj) as payload:
        return bytes(payload)


def packed_bank(artifact, prefix):
    return pack_moe_controls(*(
        source_bytes(artifact, f"{prefix}/{leaf}/weight", rows)
        for leaf, rows in (("gate", 256), ("shared_expert_gate", 1),
                           ("shared_expert/gate_proj", 512), ("shared_expert/up_proj", 512))
    ))


def convert(source_path: Path, output_path: Path):
    if output_path.exists():
        raise FileExistsError(output_path)
    if source_path.stat().st_dev != output_path.parent.stat().st_dev:
        raise ValueError("source and destination must share the reflink filesystem")
    with Artifact(source_path) as source, source_path.open("rb") as original:
        if source.identity not in (W16, W16_FC):
            raise ValueError("offline controls require the registered Qwen4 W16 profile")
        inventory = tuple(banks())
        existing = {obj.name for obj in source.objects}
        if any(name in existing for _, name in inventory):
            raise ValueError("source already contains offline MoE controls")
        payload_bytes = source.file_bytes - source.payload_offset
        start = align_up(payload_bytes, PAYLOAD_ALIGNMENT)
        added = tuple(replace(obj, offset=obj.offset + start) for obj in plan_objects(tuple(
            TensorSpec(name, (4, 65, 128, 8, 16), "FP16", "contiguous-le-v1")
            for _, name in inventory
        )))
        directory = encode_directory(source.identity, source.objects + added)
        destination_base = align_up(PREFIX.size + len(directory), PAYLOAD_ALIGNMENT)
        file_bytes = destination_base + added[-1].offset + added[-1].bytes
        fs = os.statvfs(output_path.parent)
        if fs.f_bavail * fs.f_frsize < file_bytes - payload_bytes + (24 << 30):
            raise OSError("offline controls would leave less than 24 GiB free")
        with TemporaryDirectory(prefix=".qwen4-moe-controls-", dir=output_path.parent) as pending:
            stage = Path(pending) / output_path.name
            with stage.open("w+b") as target:
                target.truncate(file_bytes)
                write_exact(target.fileno(), PREFIX.pack(MAGIC, len(directory)) + directory, 0)
                reflink_payload(original.fileno(), target.fileno(), source.payload_offset,
                                destination_base, payload_bytes, fs.f_frsize)
                for (prefix, _), obj in zip(inventory, added):
                    write_exact(target.fileno(), packed_bank(source, prefix), destination_base + obj.offset)
                os.fsync(target.fileno())
            with Artifact(stage) as converted:
                if converted.identity != source.identity or converted.objects != source.objects + added:
                    raise ValueError("converted control inventory differs")
                for prefix, name in inventory:
                    with converted.payload(name) as payload:
                        if payload != packed_bank(source, prefix):
                            raise ValueError(f"{name} read-back differs")
            os.link(stage, output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.source, args.output)
