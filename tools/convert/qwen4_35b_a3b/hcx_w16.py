"""Convert the packed Qwen4 W13 and draft W2 artifact to the TP4 W16 HC profile."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from fcntl import ioctl
from struct import pack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools.artifact.container import (
    Artifact, ArtifactIdentity, MAGIC, PAYLOAD_ALIGNMENT, PREFIX, TensorSpec,
    encode_directory, plan_objects,
)
from tools.artifact.layout_metadata import align_up
from tools.convert.qwen4_35b_a3b.pack import VOLTA_K4_PAIRS
from tools.convert.qwen4_35b_a3b.w8g128 import (
    PACKED_DRAFT_W2, ROW_LAYOUT, ROW_PERMUTATION, TILE_LAYOUT,
)


DESTINATION = ArtifactIdentity("qwen4-35b-a3b", "nvfp4-w8g128-n8k16-w13k32-mtp-w2k4-hcx-w16-draft")
NATIVE = "native/model/language_model"
DRAFT = "native/mtp"
EXPERIMENT = "experimental/hcx-w16"
DIRECT = "contiguous-le-v1"
QPN_K = (0, 2, 4, 6, 1, 3, 5, 7)
INVERSE_ROW = np.argsort(ROW_PERMUTATION)
INVERSE_VOLTA = np.argsort(VOLTA_K4_PAIRS)
INVERSE_QPN = np.argsort(QPN_K)


def connections():
    for layer in range(40):
        before = f"{NATIVE}/layers/{layer}"
        after = f"{EXPERIMENT}/layers/{layer}"
        yield f"{before}/mlp_hyper_connection", f"{after}/moe", True
        if layer >= 2:
            yield f"{before}/attn_hyper_connection", f"{after}/attention", True
    yield f"{NATIVE}/hyper_connection_mixer", f"{EXPERIMENT}/final", False
    yield f"{DRAFT}/layers/0/attn_hyper_connection", f"{EXPERIMENT}/draft/attention", True
    yield f"{DRAFT}/layers/0/mlp_hyper_connection", f"{EXPERIMENT}/draft/moe", True
    yield f"{DRAFT}/hyper_connection_mixer", f"{EXPERIMENT}/draft/final", False


def projection_layers():
    for layer in range(40):
        leaf = "self_attn/o_proj" if layer % 4 == 3 else "linear_attn/out_proj"
        yield f"{NATIVE}/layers/{layer}/{leaf}/weight", f"{EXPERIMENT}/layers/{layer}/projection"
    yield f"{DRAFT}/layers/0/self_attn/o_proj/weight", f"{EXPERIMENT}/draft/projection"


def inventory():
    draft_prefix = f"{EXPERIMENT}/draft/"
    for draft_objects in (False, True):
        for _, target, _ in connections():
            if target.startswith(draft_prefix) != draft_objects:
                continue
            for field, shape in (
                ("norm", (8192,)), ("down", (4, 524288)),
                ("up", (4, 524288)), ("injection", (4, 8192)),
            ):
                yield TensorSpec(f"{target}/{field}", shape, "FP16", DIRECT)
        for _, target in projection_layers():
            if target.startswith(draft_prefix) != draft_objects:
                continue
            yield TensorSpec(f"{target}/codes", (4, 2097152), "U8", DIRECT)
            yield TensorSpec(f"{target}/scales", (4, 16384), "FP16", DIRECT)


def read_words(model, name, fmt, layout, shape, dtype, *, offset=0):
    obj = model.find(name)
    if (obj.format, obj.layout, obj.shape) != (fmt, layout, shape):
        raise ValueError(f"unexpected descriptor for {name}: {obj}")
    with model.payload(obj) as payload:
        return np.frombuffer(payload, dtype, count=np.prod(shape), offset=offset).reshape(shape).copy()


def hc_source(model, name, has_injection):
    def child(field, shape):
        return read_words(model, f"{name}/{field}/weight", "BF16", DIRECT, shape, "<u2")

    norm = child("hc_norm", (8192,))
    down = child("input_mix_weight_down", (256, 8192))
    up = child("input_mix_weight_up", (128, 16, 4, 256))
    injection = child("block_inject_weight", (4, 8192)) if has_injection else np.zeros((4, 8192), "<u2")
    return norm, down, up, injection


def to_half(words, rounding):
    values = (words.astype("<u4") << 16).view("<f4")
    half = values.astype("<f2")
    if not np.isfinite(half).all():
        raise ValueError("nonfinite HCX FP16 operand")
    difference = np.abs(half.astype("<f4") - values)
    error = float(difference.max())
    if error > 2**-25:
        raise ValueError(f"HC FP16 rounding exceeds half a subnormal unit: {error}")
    rounding["changed_words"] += int(np.count_nonzero(difference))
    rounding["max_absolute_error"] = max(rounding["max_absolute_error"], error)
    return half


def pack_connection(reference):
    norm, down, up, injection = reference
    down_packed = down.reshape(4, 2, 32, 2, 2, 64, 4, 8).transpose(0, 5, 1, 3, 4, 6, 2, 7)
    down_packed = down_packed.reshape(4, 64, 8, 4, 32, 8)[:, :, :, :, ROW_PERMUTATION]
    up_natural = up.reshape(128, 16, 4, 16, 16).transpose(2, 0, 3, 1, 4)
    up_packed = up_natural.reshape(4, 64, 4, 8, 8, 4, 8).transpose(2, 1, 4, 5, 0, 3, 6)
    up_packed = up_packed.reshape(4, 64, 8, 4, 32, 8)[:, :, :, :, ROW_PERMUTATION]
    return (
        norm, down_packed.reshape(4, 524288), up_packed.reshape(4, 524288),
        injection.reshape(4, 4, 64, 32).transpose(0, 2, 1, 3).reshape(4, 8192),
    )


def require_equal(expected, actual, name):
    if not np.array_equal(expected.view("u1"), actual.view("u1")):
        raise ValueError(f"layout verification failed for {name}")


def verify_connection(reference, packed, name):
    norm, down, up, injection = packed
    down = down.reshape(4, 64, 8, 4, 32, 8)[:, :, :, :, INVERSE_ROW]
    down = down.reshape(4, 64, 2, 2, 2, 4, 32, 8).transpose(0, 2, 6, 3, 4, 1, 5, 7)
    up = up.reshape(4, 64, 8, 4, 32, 8)[:, :, :, :, INVERSE_ROW]
    up = up.reshape(4, 64, 8, 4, 4, 8, 8).transpose(4, 1, 0, 5, 2, 3, 6)
    up = up.reshape(4, 128, 16, 16, 16).transpose(1, 3, 0, 2, 4)
    injection = injection.reshape(4, 64, 4, 32).transpose(0, 2, 1, 3)
    for field, expected, actual in zip(("norm", "down", "up", "injection"), reference,
                                      (norm, down, up, injection), strict=True):
        require_equal(expected, np.ascontiguousarray(actual).reshape(expected.shape), f"{name}/{field}")


def projection_source(model, name):
    obj = model.find(name)
    layout = ROW_LAYOUT if name.startswith(f"{DRAFT}/") else TILE_LAYOUT
    if (obj.format, obj.layout, obj.shape) != ("W8G128_F16S", layout, (2048, 4096)):
        raise ValueError(f"unexpected projection descriptor for {name}: {obj}")
    with model.payload(obj) as payload:
        code_view = np.frombuffer(payload, "u1", count=2048 * 4096)
        if layout == TILE_LAYOUT:
            code_view = code_view.reshape(256, 256, 8, 16).transpose(0, 2, 1, 3)
        codes = code_view.reshape(2048, 4096).copy()
        del code_view
        scales = np.frombuffer(payload, "<u2", count=2048 * 32, offset=2048 * 4096).reshape(2048, 32).copy()
    return codes, scales


def pack_projection(codes, scales):
    lanes = codes.reshape(2048, 4, 128, 8).transpose(1, 0, 2, 3)
    natural = lanes[:, :, :, INVERSE_VOLTA]
    qpn = natural[:, :, :, QPN_K].reshape(4, 64, 32, 64, 16).transpose(0, 1, 3, 2, 4)
    qpn = qpn[:, :, :, ROW_PERMUTATION].reshape(4, 2097152)
    scale_plane = scales.reshape(2048, 4, 8).transpose(1, 2, 0).reshape(4, 16384)
    return qpn, scale_plane


def verify_projection(reference, packed, name):
    codes, scales = packed
    codes = codes.reshape(4, 64, 64, 32, 16)[:, :, :, INVERSE_ROW].transpose(0, 1, 3, 2, 4)
    codes = codes.reshape(4, 2048, 128, 8)[:, :, :, INVERSE_QPN]
    codes = codes[:, :, :, VOLTA_K4_PAIRS].transpose(1, 0, 2, 3).reshape(2048, 4096)
    scales = scales.reshape(4, 8, 2048).transpose(2, 0, 1)
    require_equal(reference[0], np.ascontiguousarray(codes), f"{name}/codes")
    require_equal(reference[1], np.ascontiguousarray(scales).reshape(2048, 32), f"{name}/scales")


def emit(source, target, destination_base, objects, rounding):
    def write(name, values):
        descriptor = objects[name]
        if values.shape != descriptor.shape or values.nbytes != descriptor.bytes:
            raise ValueError(f"invalid packed dimensions for {name}")
        write_exact(target, memoryview(np.ascontiguousarray(values)).cast("B"),
                    destination_base + descriptor.offset)

    for original, target_name, has_injection in connections():
        represented = tuple(to_half(words, rounding) for words in hc_source(source, original, has_injection))
        for field, data in zip(("norm", "down", "up", "injection"), pack_connection(represented), strict=True):
            write(f"{target_name}/{field}", data)
    for original, target_name in projection_layers():
        codes, scales = pack_projection(*projection_source(source, original))
        write(f"{target_name}/codes", codes)
        write(f"{target_name}/scales", scales)


def verify(source, artifact):
    def read(name):
        obj = artifact.find(name)
        return read_words(artifact, name, obj.format, obj.layout, obj.shape, "<u2" if obj.format == "FP16" else "u1")

    for original, target_name, has_injection in connections():
        represented = tuple((words.astype("<u4") << 16).view("<f4").astype("<f2").view("<u2")
                            for words in hc_source(source, original, has_injection))
        packed = tuple(read(f"{target_name}/{field}") for field in ("norm", "down", "up", "injection"))
        verify_connection(represented, packed, target_name)
    for original, target_name in projection_layers():
        verify_projection(projection_source(source, original),
                          (read(f"{target_name}/codes"), read(f"{target_name}/scales")), target_name)


FICLONERANGE = 0x4020940D


def write_exact(file, data, offset):
    with memoryview(data) as view:
        while view:
            count = os.pwrite(file, view, offset)
            if not count:
                raise OSError("incomplete file write")
            offset += count
            view = view[count:]


def reflink_payload(source, destination, from_offset, to_offset, size, block):
    if from_offset % block != to_offset % block:
        raise ValueError("source and destination payload alignment differs")
    head = min((-from_offset) % block, size)
    body = (size - head) // block * block
    if body:
        ioctl(destination, FICLONERANGE,
              pack("qQQQ", source, from_offset + head, body, to_offset + head))
    for start, count in ((0, head), (head + body, size - head - body)):
        if count:
            data = os.pread(source, count, from_offset + start)
            if len(data) != count:
                raise OSError("incomplete file read")
            write_exact(destination, data, to_offset + start)
    return body




def convert(source_path: Path, output_path: Path):
    if output_path.exists():
        raise FileExistsError(output_path)
    if source_path.stat().st_dev != output_path.parent.stat().st_dev:
        raise ValueError("source and output must share the reflink filesystem")
    rounding = {"changed_words": 0, "max_absolute_error": 0.0}
    with Artifact(source_path) as source, source_path.open("rb") as original:
        if source.identity != PACKED_DRAFT_W2:
            raise ValueError(f"expected {PACKED_DRAFT_W2} source artifact, received {source.identity}")
        old_payload = source.file_bytes - source.payload_offset
        start = align_up(old_payload, PAYLOAD_ALIGNMENT)
        added = tuple(replace(obj, offset=obj.offset + start) for obj in plan_objects(tuple(inventory())))
        directory = encode_directory(DESTINATION, source.objects + added)
        destination_base = align_up(PREFIX.size + len(directory), PAYLOAD_ALIGNMENT)
        file_bytes = destination_base + added[-1].offset + added[-1].bytes
        fs = os.statvfs(output_path.parent)
        if fs.f_bavail * fs.f_frsize < file_bytes - old_payload + fs.f_frsize:
            raise OSError("insufficient space for the HCX weight bank")
        with TemporaryDirectory(prefix=".hcx-w16-", dir=output_path.parent) as pending:
            stage = Path(pending) / output_path.name
            with stage.open("w+b") as target:
                target.truncate(file_bytes)
                fd = target.fileno()
                write_exact(fd, PREFIX.pack(MAGIC, len(directory)) + directory, 0)
                reflinked = reflink_payload(original.fileno(), fd, source.payload_offset, destination_base,
                                          old_payload, fs.f_frsize)
                emit(source, fd, destination_base, {obj.name: obj for obj in added}, rounding)
                os.fsync(fd)
            with Artifact(stage) as converted:
                if converted.identity != DESTINATION or converted.objects != source.objects + added:
                    raise ValueError("read-back inventory differs")
                verify(source, converted)
            os.link(stage, output_path)
    return {
        "artifact": str(output_path), "logical_bytes": file_bytes, "reflinked_bytes": reflinked,
        "added_bytes": file_bytes - destination_base - start, "added_tensors": len(added),
        "new_half_operands_rounding": rounding,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(convert(args.input, args.output), indent=2))
