from __future__ import annotations

import struct

import pytest
import torch

from tools.artifact.layouts import (
    RowPlanes,
    assemble_row_planes,
    block_scale_geometry,
    decode_direct,
    decode_nvfp4_words,
    decode_row_split_codes,
    dequantize_row_split,
    encode_direct,
    encode_nvfp4,
    encode_row_split,
    encoded_size,
    gather_row_planes,
    row_split_geometry,
    split_row_planes,
)


def _signed_word(word: int, bits: int) -> int:
    return word if word < 1 << (bits - 1) else word - (1 << bits)


@pytest.mark.parametrize(
    ("format_name", "tensor", "words", "word_format", "word_view"),
    [
        (
            "BF16",
            torch.tensor(
                [_signed_word(word, 16) for word in (0x0000, 0x8000, 0x0001, 0x7FC1)],
                dtype=torch.int16,
            ).view(torch.bfloat16),
            (0x0000, 0x8000, 0x0001, 0x7FC1),
            "H",
            torch.int16,
        ),
        (
            "FP32",
            torch.tensor(
                [
                    _signed_word(word, 32)
                    for word in (0x00000000, 0x80000000, 0x00000001, 0x7FC01234)
                ],
                dtype=torch.int32,
            ).view(torch.float32),
            (0x00000000, 0x80000000, 0x00000001, 0x7FC01234),
            "I",
            torch.int32,
        ),
        (
            "I64",
            torch.tensor((0, -1, -(1 << 63), (1 << 63) - 1), dtype=torch.int64),
            (0, -1, -(1 << 63), (1 << 63) - 1),
            "q",
            torch.int64,
        ),
        (
            "U8",
            torch.tensor((0, 127, 128, 255), dtype=torch.uint8),
            (0, 127, 128, 255),
            "B",
            torch.uint8,
        ),
        (
            "FP8_E4M3FN",
            torch.tensor(tuple(range(256)), dtype=torch.uint8).view(torch.float8_e4m3fn),
            tuple(range(256)),
            "B",
            torch.uint8,
        ),
        (
            "I32",
            torch.tensor((0, -1, -(1 << 31), (1 << 31) - 1), dtype=torch.int32),
            (0, -1, -(1 << 31), (1 << 31) - 1),
            "i",
            torch.int32,
        ),
    ],
)
def test_direct_layout_preserves_exact_little_endian_words(
    format_name, tensor, words, word_format, word_view
):
    expected = struct.pack("<" + word_format * len(words), *words)
    payload = encode_direct(tensor, format_name)
    assert payload == expected
    decoded = decode_direct(payload, format_name, tensor.shape)
    assert torch.equal(decoded.view(word_view), tensor.view(word_view))

    if format_name == "BF16":
        with pytest.raises(TypeError):
            encode_direct(tensor.float(), format_name)


def test_row_split_geometry_and_encoded_size_are_derived_from_format_and_shape():
    geometry = row_split_geometry("Q5G64_F16S", (2, 130))
    assert (
        geometry.k_pad,
        geometry.groups_per_row,
        geometry.base_bytes,
        geometry.high_offset,
        geometry.high_bytes,
        geometry.scale_offset,
        geometry.scale_bytes,
        geometry.payload_bytes,
    ) == (256, 4, 256, 256, 64, 512, 16, 528)
    assert encoded_size("row-split-k128-v1", "Q5G64_F16S", (2, 130)) == 528

    q4 = row_split_geometry("Q4G64_F16S", (1, 4304))
    w8 = row_split_geometry("W8G32_F16S", (1, 4304))
    assert (q4.k_pad, q4.groups_per_row, q4.base_row_bytes, q4.high_row_bytes) == (
        4352,
        68,
        2176,
        0,
    )
    assert (w8.k_pad, w8.groups_per_row, w8.base_row_bytes, w8.high_row_bytes) == (
        4352,
        136,
        4352,
        0,
    )


@pytest.mark.parametrize(
    ("format_name", "k", "prefix", "base_prefix", "high_prefix"),
    [
        ("Q4G64_F16S", 65, (-8, -7, -1, 0, 1, 7), b"\x98\x0f\x71", b""),
        ("Q5G64_F16S", 65, (-16, -15, -1, 0, 1, 15), b"\x10\x0f\xf1", b"\x07"),
        (
            "Q6G64_F16S",
            65,
            (-32, -31, -17, -16, -1, 0, 15, 31),
            b"\x10\x0f\x0f\xff",
            b"\xea\x43",
        ),
        ("W8G32_F16S", 33, (-127, -1, 0, 1, 127), b"\x81\xff\x00\x01\x7f", b""),
    ],
)
def test_row_split_plane_bit_order_and_round_trip(
    format_name, k, prefix, base_prefix, high_prefix
):
    geometry = row_split_geometry(format_name, (1, k))
    group_size = geometry.k_pad // geometry.groups_per_row
    codes = torch.zeros((1, geometry.groups_per_row, group_size), dtype=torch.int8)
    codes[0, 0, : len(prefix)] = torch.tensor(prefix, dtype=torch.int8)
    scales = torch.zeros((1, geometry.groups_per_row), dtype=torch.float16)
    scales[0, 0] = 1.5
    scales[0, 1] = 0.25

    payload = encode_row_split(codes, scales, format_name, (1, k))
    assert len(payload) == geometry.payload_bytes
    planes = split_row_planes(payload, geometry)
    assert bytes(planes.base[: len(base_prefix)]) == base_prefix
    assert bytes(planes.high[: len(high_prefix)]) == high_prefix
    assert payload[geometry.base_bytes : geometry.high_offset] == bytes(
        geometry.high_offset - geometry.base_bytes
    )
    assert payload[
        geometry.high_offset + geometry.high_bytes : geometry.scale_offset
    ] == bytes(geometry.scale_offset - geometry.high_offset - geometry.high_bytes)

    decoded_scales, decoded_codes = decode_row_split_codes(
        payload, format_name, (1, k)
    )
    assert torch.equal(decoded_scales, scales)
    assert torch.equal(decoded_codes, codes)


def test_consecutive_views_arbitrary_gathers_and_standalone_assembly():
    format_name = "Q5G64_F16S"
    shape = (4, 130)
    geometry = row_split_geometry(format_name, shape)
    codes = (
        torch.arange(geometry.n * geometry.groups_per_row * 64, dtype=torch.int32)
        .remainder(32)
        .sub(16)
        .to(torch.int8)
        .reshape(geometry.n, geometry.groups_per_row, 64)
    )
    codes.reshape(geometry.n, geometry.k_pad)[:, geometry.k :] = 0
    scales = torch.tensor(
        [
            [0.25, 0.5, 1.0, 0.0],
            [0.5, 1.0, 1.5, 0.0],
            [1.0, 1.5, 2.0, 0.0],
            [1.5, 2.0, 2.5, 0.0],
        ],
        dtype=torch.float16,
    )
    payload = encode_row_split(codes, scales, format_name, shape)

    consecutive = split_row_planes(payload, geometry, 1, 2)
    assert isinstance(consecutive.base, memoryview)
    assert consecutive.base.obj is payload
    standalone = assemble_row_planes(consecutive, format_name, shape[1])
    consecutive_scales, consecutive_codes = decode_row_split_codes(
        standalone, format_name, (2, shape[1])
    )
    assert torch.equal(consecutive_scales, scales[1:3])
    assert torch.equal(consecutive_codes, codes[1:3])

    gathered = gather_row_planes(payload, geometry, [3, 1])
    assert isinstance(gathered, RowPlanes)
    gathered_payload = assemble_row_planes(gathered, format_name, shape[1])
    gathered_scales, gathered_codes = decode_row_split_codes(
        gathered_payload, format_name, (2, shape[1])
    )
    assert torch.equal(gathered_scales, scales[[3, 1]])
    assert torch.equal(gathered_codes, codes[[3, 1]])
    expected = (
        codes[[3, 1]].float() * scales[[3, 1]].float().unsqueeze(-1)
    ).reshape(2, geometry.k_pad)[:, : shape[1]]
    actual = dequantize_row_split(
        gathered, format_name, (2, shape[1]), dtype=torch.float32
    )
    assert torch.equal(actual, expected)

    resident = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
    tensor_gather = gather_row_planes(
        resident, geometry, torch.tensor([2, 0], dtype=torch.long)
    )
    assert all(
        isinstance(plane, torch.Tensor)
        for plane in (tensor_gather.base, tensor_gather.high, tensor_gather.scale)
    )
    tensor_payload = assemble_row_planes(tensor_gather, format_name, shape[1])
    tensor_scales, tensor_codes = decode_row_split_codes(
        tensor_payload, format_name, (2, shape[1])
    )
    assert torch.equal(tensor_scales, scales[[2, 0]])
    assert torch.equal(tensor_codes, codes[[2, 0]])


def test_nvfp4_known_vector_geometry_swizzle_tail_and_round_trip():
    shape = (128, 64)
    geometry = block_scale_geometry("NVFP4", shape)
    assert (
        geometry.code_plane_bytes,
        geometry.scale_plane_offset,
        geometry.scale_plane_bytes,
        geometry.weight_divisor_offset,
        geometry.payload_bytes,
    ) == (4096, 4096, 512, 4608, 4612)

    packed = (
        torch.arange(geometry.code_plane_bytes, dtype=torch.int64)
        .remainder(256)
        .to(torch.uint8)
        .reshape(128, 32)
    )
    packed[0, 0] = 0x10
    scales = (
        torch.arange(128 * 4, dtype=torch.int64)
        .remainder(0x7F)
        .to(torch.uint8)
        .reshape(128, 4)
    )
    divisor = struct.pack("<f", 2.5)
    payload = encode_nvfp4(packed, scales, divisor, shape)

    assert len(payload) == 4612
    assert payload[0] == 0x10  # low nibble is K=0; high nibble is K=1.
    for row, lane in ((0, 0), (31, 3), (32, 0), (127, 3)):
        offset = (
            geometry.scale_plane_offset
            + (row % 32) * 16
            + (row // 32) * 4
            + lane
        )
        assert payload[offset] == int(scales[row, lane])
    assert payload[geometry.weight_divisor_offset :] == divisor

    decoded_packed, decoded_scales, decoded_divisor = decode_nvfp4_words(
        payload, shape
    )
    assert torch.equal(decoded_packed, packed)
    assert torch.equal(decoded_scales, scales)
    assert bytes(decoded_divisor.reshape(1).view(torch.uint8).numpy()) == divisor


@pytest.mark.parametrize(
    ("layout", "format_name", "shape", "message"),
    [
        ("blockscale-k16-m128x4-v1", "NVFP4", (128,), "rank 2"),
        (
            "blockscale-k16-m128x4-v1",
            "NVFP4",
            (127, 64),
            "N divisible by 128",
        ),
        (
            "blockscale-k16-m128x4-v1",
            "NVFP4",
            (128, 65),
            "K divisible by 64",
        ),
        (
            "blockscale-k16-m128x4-v1",
            "Q4G64_F16S",
            (128, 64),
            "does not accept",
        ),
        (
            "row-split-k128-v1",
            "NVFP4",
            (128, 64),
            "does not accept",
        ),
    ],
)
def test_nvfp4_layout_rejects_out_of_contract_signatures(
    layout, format_name, shape, message
):
    with pytest.raises(ValueError, match=message):
        encoded_size(layout, format_name, shape)


def test_volta_qpn_fp8_exact_words_and_geometry():
    from tools.artifact.layouts import encode_volta_qpn_fp8, decode_volta_qpn_fp8_words
    n,k=64,256
    words=torch.arange(n*k,dtype=torch.int64).remainder(256).to(torch.uint8).reshape(n,k)
    words[(words&127)==127]=0
    scales=torch.arange(1,n+1,dtype=torch.float32).to(torch.bfloat16)
    payload=encode_volta_qpn_fp8(words,scales,(n,k))
    # Independent logical-coordinate oracle, including both signs and E4M3 subnormals.
    for row in range(n):
        for col in range(k):
            q,r=divmod(row%32,8)
            lane=(r%4)+4*q+16*(r//4)
            offset=((((row//32)*(k//128)+col//128)*8+(col%128)//16)*32+lane)*16+col%16
            assert payload[offset]==int(words[row,col])
    decoded,multipliers=decode_volta_qpn_fp8_words(payload,(n,k))
    assert torch.equal(decoded,words)
    assert torch.equal(multipliers.view(torch.int16),scales.view(torch.int16))
    assert payload[n*k:]==scales.view(torch.uint8).numpy().tobytes()
    for bad in ((33,256),(64,129)):
        with pytest.raises(ValueError):encoded_size('volta-qpn-n32-k128-v1','FP8_E4M3FN_ROW_BF16S',bad)


def test_dflash_projection_quantizer_rne_and_zero_rows():
    from tools.convert.qwen4_35b_a3b.dflash2 import quantize_projection
    from tools.artifact.layouts import decode_volta_qpn_fp8_words
    values=torch.zeros((32,128),dtype=torch.bfloat16)
    finite=torch.arange(127,dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    values[0,:127]=finite.to(torch.bfloat16)
    values[1,:126]=((finite[:-1]+finite[1:])/2).to(torch.bfloat16)
    values[1,127]=448
    values[2]=-values[1]
    payload,report=quantize_projection(values.view(torch.uint8).numpy().tobytes(),values.shape)
    codes,scales=decode_volta_qpn_fp8_words(payload,values.shape)
    assert torch.equal(codes[0,:127],torch.arange(127,dtype=torch.uint8))
    assert float(scales[0])==1 and float(scales[1])==1
    assert torch.equal(codes[1,:126],torch.tensor([i if i%2==0 else i+1 for i in range(126)],dtype=torch.uint8))
    assert torch.equal(codes[2],codes[1]|128)
    assert torch.equal(codes[3:],torch.zeros_like(codes[3:]))
    assert report['zero_rows']==29 and report['saturated_values']==0


def test_dflash_projection_profiles_select_only_declared_weights():
    from tools.convert.qwen4_35b_a3b.dflash2 import fp8_projection
    assert fp8_projection('fc.weight','fp8-projections-v1')
    assert fp8_projection('layers.0.mlp.down_proj.weight','fp8-projections-v1')
    assert fp8_projection('layers.4.mlp_conv.kernel_projection.weight','fp8-projections-v1')
    assert not fp8_projection('candidate_selector.hidden_projection.weight','fp8-projections-v1')
    assert not fp8_projection('layers.4.mlp_conv.base_kernel','fp8-projections-v1')
    assert not fp8_projection('layers.0.mlp.down_proj.weight','fp8-qkvo-v1')
    assert fp8_projection('layers.4.self_attn.v_proj.weight','fp8-qkvo-v1')
