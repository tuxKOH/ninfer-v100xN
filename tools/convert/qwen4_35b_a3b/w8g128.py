"""Convert the native Qwen4 checkpoint into the single-file W8G128 profile."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import os

import numpy as np

from tools.artifact.container import (
    Artifact,
    ArtifactIdentity,
    ArtifactWriter,
    ResourceSpec,
    TensorObject,
    TensorSpec,
)
from tools.convert.qwen4_35b_a3b.pack import VOLTA_K4_PAIRS, pack_draft_w2, repack_tp4_w13

HEAD = "native/lm_head/weight"
MTP_HEAD = "native/mtp/lm_head/weight"
HEAD_SHAPE = (248320, 2048)
NATIVE = ArtifactIdentity("qwen4-35b-a3b", "nvfp4")
PACKED = ArtifactIdentity("qwen4-35b-a3b", "nvfp4-w8g128")
PACKED_N8K16 = ArtifactIdentity("qwen4-35b-a3b", "nvfp4-w8g128-n8k16")
PACKED_W13 = ArtifactIdentity("qwen4-35b-a3b", "nvfp4-w8g128-n8k16-w13k32")
PACKED_DRAFT_W2 = ArtifactIdentity("qwen4-35b-a3b", "nvfp4-w8g128-n8k16-w13k32-mtp-w2k4")
DRAFT_W2 = "native/mtp/layers/0/mlp/experts/down_proj"
DRAFT_W2_SHAPE = (256, 2048, 512)
DRAFT_W2_PACKED = DRAFT_W2 + "_fp16_k4pair"
DRAFT_W2_SPEC = TensorSpec(DRAFT_W2_PACKED, (256, 2048, 64, 16), "U8", "contiguous-le-v1")
FORMAT = "W8G128_F16S"
HEAD_LAYOUT = "volta-w8-n32k16-v1"
ROW_LAYOUT = "volta-w8-row-k8-v1"
TILE_LAYOUT = "volta-w8-n8-k16-v1"
ROW_PERMUTATION = np.argsort([
    row % 4 + (row // 8 % 4) * 4 + (row // 4 % 2) * 16 for row in range(32)
])


def encode_tile_rows(words: np.ndarray, *, layout: str) -> tuple[np.ndarray, np.ndarray]:
    rows, width = words.shape
    if words.dtype != np.dtype("<u2") or rows <= 0 or width <= 0 or width % 128:
        raise ValueError("W8 encoding requires nonempty BF16 rows with complete K128 groups")
    if layout not in (HEAD_LAYOUT, ROW_LAYOUT, TILE_LAYOUT):
        raise ValueError(f"unsupported W8 layout {layout}")
    if layout == HEAD_LAYOUT and (rows % 32 or width != 2048):
        raise ValueError("LM head encoding requires complete N32 rows of BF16 K2048")
    if layout == TILE_LAYOUT and rows % 8:
        raise ValueError("W8 N8/K16 encoding requires complete N8 tiles")
    values = (words.astype("<u4") << 16).view("<f4").reshape(rows, -1, 128)
    if not np.isfinite(values).all():
        raise ValueError("W8 source contains nonfinite BF16 weights")
    maximum = np.abs(values).max(axis=2)
    with np.errstate(over="ignore"):
        scales = np.maximum(maximum / np.float32(127), np.float32(2**-24)).astype("<f2")
    if not np.isfinite(scales).all():
        raise ValueError("W8 scale exceeds FP16 range")
    quantized = np.rint(values / scales.astype("<f4")[:, :, None])
    codes = (np.clip(quantized, -127, 127).astype(np.int16) + 128).astype(np.uint8)
    lanes = codes.reshape(rows, width // 8, 8)[:, :, VOLTA_K4_PAIRS]
    if layout == ROW_LAYOUT:
        return lanes.reshape(rows, width), scales
    if layout == TILE_LAYOUT:
        return lanes.reshape(-1, 8, width // 16, 16).transpose(0, 2, 1, 3), scales
    tiles = lanes.reshape(-1, 32, width // 16, 16).transpose(0, 2, 1, 3)
    return tiles[:, :, ROW_PERMUTATION, :], scales


def packed_payload(artifact: Artifact, obj: TensorObject, *, layout: str):
    rows, width = obj.shape
    scale_plane = np.empty((rows, width // 128), dtype="<f2")
    with artifact.payload(obj) as payload:
        for first in range(0, rows, 256):
            count = min(rows - first, 256)
            words = np.frombuffer(payload, dtype="<u2", count=count * width,
                                  offset=first * width * 2).reshape(count, width)
            codes, scales = encode_tile_rows(words, layout=layout)
            del words
            scale_plane[first : first + count] = scales
            yield codes.tobytes()
    yield scale_plane.tobytes()


def original_payload(artifact, obj):
    with artifact.payload(obj) as payload:
        chunk = 16 * 1024 * 1024
        for first in range(0, len(payload), chunk):
            with payload[first : first + chunk] as part:
                yield part


def tp4_w13_payload(artifact, obj, word_bytes):
    expert_bytes = 2 * 512 * 128 * word_bytes
    with artifact.payload(obj) as payload:
        for first in range(0, obj.bytes, 8 * expert_bytes):
            with payload[first:first + 8 * expert_bytes] as experts:
                yield repack_tp4_w13(experts, word_bytes)


def draft_w2_source(artifact: Artifact) -> TensorObject:
    obj = artifact.find(DRAFT_W2)
    if (not isinstance(obj, TensorObject) or obj.shape != DRAFT_W2_SHAPE or
            obj.format != "BF16" or obj.layout != "contiguous-le-v1"):
        raise ValueError(f"{DRAFT_W2} requires native BF16 {DRAFT_W2_SHAPE}")
    return obj


def draft_w2_payload(artifact: Artifact, obj: TensorObject):
    with artifact.payload(obj) as payload:
        expert_bytes = DRAFT_W2_SHAPE[1] * DRAFT_W2_SHAPE[2] * 2
        for first in range(0, obj.bytes, expert_bytes):
            with payload[first:first + expert_bytes] as expert:
                yield pack_draft_w2(expert)


def gdn_shapes():
    projections = {"in_proj_qkv": (8192, 2048), "in_proj_z": (4096, 2048), "out_proj": (2048, 4096)}
    for layer in range(40):
        if layer % 4 == 3:
            continue
        prefix = f"native/model/language_model/layers/{layer}/linear_attn"
        for projection, shape in projections.items():
            yield f"{prefix}/{projection}/weight", shape


def attention_shapes():
    projections = {
        "q_proj": (8192, 2048), "k_proj": (512, 2048), "v_proj": (512, 2048),
        "indexer/index_qk_proj": (640, 2048), "o_proj": (2048, 4096),
    }
    parents = [f"native/model/language_model/layers/{layer}/self_attn" for layer in range(3, 40, 4)]
    parents.append("native/mtp/layers/0/self_attn")
    for prefix in parents:
        for projection, shape in projections.items():
            yield f"{prefix}/{projection}/weight", shape
    yield "native/mtp/fc_embedding/weight", (2048, 2048)
    yield "native/mtp/fc_hidden/weight", (2048, 2048)


def convert(source: Path, output: Path, *, tile_main_projections: bool = False,
            pack_w13: bool = False, pack_mtp_w2: bool = False,
            preserve_target_head: bool = False):
    if source.resolve() == output.resolve() or output.exists():
        raise FileExistsError(f"output exists: {output}")
    pack_w13 |= pack_mtp_w2
    tile_main_projections |= pack_w13
    with Artifact(source) as artifact:
        prepacked_w13 = artifact.identity == PACKED_W13
        if artifact.identity != NATIVE and not (prepacked_w13 and pack_mtp_w2):
            raise ValueError("source requires native Qwen4 NVFP4, or packed W13 when adding draft W2")
        if preserve_target_head and prepacked_w13:
            raise ValueError("retaining the BF16 target head requires its original native source")
        if pack_mtp_w2:
            draft_w2_source(artifact)
        shapes = {} if prepacked_w13 else {HEAD: HEAD_SHAPE, **dict(gdn_shapes()), **dict(attention_shapes())}
        layouts = {name: ROW_LAYOUT for name in shapes}
        if not prepacked_w13:
            layouts[HEAD] = HEAD_LAYOUT
        if tile_main_projections:
            for name in shapes:
                if name.startswith("native/model/language_model/layers/"):
                    layouts[name] = TILE_LAYOUT
        identity = PACKED_DRAFT_W2 if pack_mtp_w2 else (
            PACKED_W13 if pack_w13 else PACKED_N8K16 if tile_main_projections else PACKED)
        w13 = {}
        if pack_w13 and not prepacked_w13:
            for layer in range(40):
                bank = f"text/layers/{layer}/moe/gate_up"
                w13[f"{bank}/weight"] = (8, "U8")
                w13[f"{bank}/weight_scale"] = (1, "FP8_E4M3FN")
        for name, (word_bytes, numeric_format) in w13.items():
            obj = artifact.find(name)
            if (not isinstance(obj, TensorObject) or obj.shape != (256, 2, 16, 4096 * word_bytes)
                    or obj.format != numeric_format or obj.layout != "contiguous-le-v1"):
                raise ValueError(f"{name} requires the native QPN gate/up bank")
        for name, shape in shapes.items():
            obj = artifact.find(name)
            if (not isinstance(obj, TensorObject) or obj.shape != shape or
                    obj.format != "BF16" or obj.layout != "contiguous-le-v1"):
                raise ValueError(f"{name} requires native BF16 {shape}")
        objects = artifact.objects
        specs = []
        for obj in objects:
            if pack_mtp_w2 and obj.name == DRAFT_W2:
                specs.append(DRAFT_W2_SPEC)
            elif obj.name in shapes:
                if preserve_target_head and obj.name == HEAD:
                    specs.append(TensorSpec(obj.name, obj.shape, obj.format, obj.layout, obj.bytes))
                    specs.append(TensorSpec(MTP_HEAD, obj.shape, FORMAT, HEAD_LAYOUT))
                else:
                    specs.append(TensorSpec(obj.name, obj.shape, FORMAT, layouts[obj.name]))
            elif obj.name in w13:
                word_bytes, numeric_format = w13[obj.name]
                specs.append(TensorSpec(obj.name, (256, 4, 32768 * word_bytes), numeric_format,
                                        "contiguous-le-v1"))
            elif isinstance(obj, TensorObject):
                specs.append(TensorSpec(obj.name, obj.shape, obj.format, obj.layout, obj.bytes))
            else:
                specs.append(ResourceSpec(obj.name, obj.encoding, obj.bytes))
        with TemporaryDirectory(prefix=".qwen4-w8-head-", dir=output.parent) as directory:
            staged = Path(directory) / "model.ninfer"
            with ArtifactWriter(staged, identity, specs) as writer:
                for obj in objects:
                    if preserve_target_head and obj.name == HEAD:
                        writer.write(HEAD, original_payload(artifact, obj))
                        writer.write(MTP_HEAD, packed_payload(artifact, obj, layout=HEAD_LAYOUT))
                        continue
                    if pack_mtp_w2 and obj.name == DRAFT_W2:
                        writer.write(DRAFT_W2_PACKED, draft_w2_payload(artifact, obj))
                        continue
                    if obj.name in shapes:
                        stream = packed_payload(artifact, obj, layout=layouts[obj.name])
                    elif obj.name in w13:
                        stream = tp4_w13_payload(artifact, obj, w13[obj.name][0])
                    else:
                        stream = original_payload(artifact, obj)
                    writer.write(obj.name, stream)
            os.link(staged, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tile-main-projections", action="store_true",
                        help="write target GDN and QSA projections in N8/K16 order")
    parser.add_argument("--pack-w13", action="store_true",
                        help="write the TP4 K32 expert gate/up image and N8/K16 target projections")
    parser.add_argument("--pack-mtp-w2", action="store_true",
                        help="write one FP16 K4-pair native draft W2 image with the packed-W13 profile")
    parser.add_argument("--preserve-target-head", action="store_true",
                        help="retain the original BF16 target head and write a separate native MTP W8 head")
    args = parser.parse_args()
    convert(args.source, args.output, tile_main_projections=args.tile_main_projections,
            pack_w13=args.pack_w13, pack_mtp_w2=args.pack_mtp_w2,
            preserve_target_head=args.preserve_target_head)
