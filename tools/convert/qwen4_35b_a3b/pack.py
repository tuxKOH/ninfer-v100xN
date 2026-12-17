"""Instruction layouts for the original Qwen4 weights and their FP16 operands."""
from __future__ import annotations
import numpy as np

# QPN's B operand: row = quadpair*8 + (lane&3) + 4*(lane>>4).
_LANE_ROWS = np.array([((lane >> 2) & 3) * 8 + (lane & 3) + 4 * (lane >> 4)
                       for lane in range(32)], dtype=np.intp)
VOLTA_K4_PAIRS = (0, 4, 1, 5, 2, 6, 3, 7)


def pack_moe_controls(router: bytes, shared_gate: bytes, gate: bytes, up: bytes) -> bytes:
    """Offline TP4 operands for the existing scaled-FP16 router/shared controls."""
    parents = []
    for source, rows in ((router, 256), (shared_gate, 1), (gate, 512), (up, 512)):
        if len(source) != rows * 2048 * 2:
            raise ValueError("MoE controls require complete original BF16 K2048 rows")
        values = (np.frombuffer(source, dtype="<u2").astype("<u4") << 16).view("<f4")
        with np.errstate(over="ignore", invalid="ignore"):
            represented = (values * np.float32(256)).astype("<f2").reshape(rows, 2048)
        if not np.isfinite(represented).all():
            raise ValueError("MoE control operands exceed finite scaled FP16 range")
        parents.append(represented)
    rows = np.zeros((4, 520, 2048), dtype="<f2")
    rows[:, :256] = parents[0]
    rows[:, 256:257] = parents[1]
    for rank in range(4):
        rows[rank, 264:392] = parents[2][rank * 128:(rank + 1) * 128]
        rows[rank, 392:520] = parents[3][rank * 128:(rank + 1) * 128]
    permutation = tuple(VOLTA_K4_PAIRS) + tuple(x + 8 for x in VOLTA_K4_PAIRS)
    return rows.reshape(4, 65, 8, 128, 16).transpose(0, 1, 3, 2, 4)[
        :, :, :, :, permutation].tobytes(order="C")


def pack_draft_w2(words: memoryview) -> bytes:
    """Store the fast draft W2 kernel's rounded FP16 operands in K4 register pairs."""
    if not words.nbytes or words.nbytes % (512 * 2):
        raise ValueError("draft W2 requires complete K512 BF16 rows")
    values = (np.frombuffer(words, dtype="<u2").astype("<u4") << 16).view("<f4")
    if not np.isfinite(values).all():
        raise ValueError("draft W2 source contains nonfinite BF16 weights")
    with np.errstate(over="ignore"):
        represented = values.astype("<f2").reshape(-1, 8)
    return represented[:, VOLTA_K4_PAIRS].tobytes()


def pack_hc_up(words: bytes) -> bytes:
    """Preserve all BF16 words in H16/K16/four-stream tile order."""
    if len(words) != 8192 * 256 * 2:
        raise ValueError("HC up requires the complete BF16 [8192,256] source")
    return np.frombuffer(words, dtype="<u2").reshape(4, 128, 16, 16, 16).transpose(
        1, 3, 0, 2, 4).tobytes(order="C")


def pack_codes(words: bytes, rows: int, columns: int) -> bytes:
    if rows <= 0 or rows % 32 or columns <= 0 or columns % 16 or len(words) != rows * columns // 2:
        raise ValueError("NVFP4 QPN codes require complete N32/K16 source blocks")
    source = np.frombuffer(words, dtype=np.uint8).reshape(rows // 32, 32, columns // 16, 8)
    return source.transpose(0, 2, 1, 3)[:, :, _LANE_ROWS, :].tobytes(order="C")


def pack_scales(words: bytes, rows: int, columns: int) -> bytes:
    if rows <= 0 or rows % 32 or columns <= 0 or columns % 16 or len(words) != rows * columns // 16:
        raise ValueError("NVFP4 QPN scales require complete N32/K16 source blocks")
    source = np.frombuffer(words, dtype=np.uint8).reshape(rows // 32, 32, columns // 16)
    return source.transpose(0, 2, 1)[:, :, _LANE_ROWS].tobytes(order="C")


def _tp4_w13_indices() -> np.ndarray:
    tile, warp, lane, part = np.indices((64, 4, 32, 16), dtype=np.int32)
    quadpair = (lane >> 2) & 3
    row = tile * 8 + (lane & 3) + ((lane & 16) >> 2)
    group = (warp * 2 + (quadpair & 1)) * 16 + part
    qpn_lane = (row & 3) | ((row & 4) << 2) | (((row >> 3) & 3) << 2)
    return (((quadpair // 2) * 16 + row // 32) * 128 + group) * 32 + qpn_lane


_TP4_W13_SCALES = _tp4_w13_indices().reshape(-1)
_TP4_W13_CODES = _TP4_W13_SCALES.reshape(64, 4, 32, 8, 2).transpose(0, 1, 3, 2, 4).ravel()


def repack_tp4_w13(words: memoryview, word_bytes: int) -> bytes:
    """Reorder complete QPN experts into four contiguous TP4 slices."""
    if word_bytes == 8:
        indices, dtype = _TP4_W13_CODES, "<u8"
    elif word_bytes == 1:
        indices, dtype = _TP4_W13_SCALES, np.uint8
    else:
        raise ValueError("TP4 W13 requires eight-byte codes or one-byte scales")
    if not words.nbytes or words.nbytes % (indices.size * word_bytes):
        raise ValueError("TP4 W13 requires complete packed experts")
    source = np.frombuffer(words, dtype=dtype).reshape(-1, indices.size)
    return source[:, indices].tobytes(order="C")
