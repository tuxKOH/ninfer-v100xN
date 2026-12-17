"""Exact word placement, including the real TP2/TP4 expert slices."""
import unittest
import struct
import numpy as np
from tools.convert.qwen4_35b_a3b.pack import pack_codes, pack_scales, pack_hc_up, repack_tp4_w13, pack_moe_controls
from tools.convert.qwen4_35b_a3b.w8g128 import ROW_LAYOUT, TILE_LAYOUT, encode_tile_rows


def scalar_oracle(source, rows, columns, code):
    width = 8 if code else 1
    groups = columns // 16
    output = bytearray(len(source))
    for row in range(rows):
        local = row % 32
        lane = (local & 3) | ((local & 4) << 2) | ((local >> 3) << 2)
        for group in range(groups):
            src = (row * groups + group) * width
            dst = ((row // 32 * groups + group) * 32 + lane) * width
            output[dst:dst+width] = source[src:src+width]
    return bytes(output)


class PackTest(unittest.TestCase):
    def test_offline_controls_preserve_scaled_bf16_operands_and_rank_rows(self):
        rng = np.random.default_rng(9907)
        originals = []
        for rows in (256, 1, 512, 512):
            values = rng.uniform(-0.1, 0.1, (rows, 2048)).astype("<f4")
            originals.append((values.view("<u4") >> 16).astype("<u2"))
        packed = np.frombuffer(pack_moe_controls(*(x.tobytes() for x in originals)), dtype="<u2")
        self.assertEqual(packed.size, 4 * 65 * 128 * 8 * 16)
        for rank in range(4):
            for parent, rows in enumerate(originals):
                for row in range(rows.shape[0]):
                    if parent >= 2 and row // 128 != rank:
                        continue
                    logical = row if parent == 0 else 256 if parent == 1 else 264 + (parent - 2) * 128 + row % 128
                    for k in (0, 3, 4, 15, 16, 511, 1024, 2047):
                        value = struct.unpack("<f", struct.pack("<I", int(rows[row, k]) << 16))[0]
                        expected = struct.unpack("<H", struct.pack("<e", value * 256))[0]
                        within = (k % 4) * 2 + (k // 4) % 2 + (k // 8) % 2 * 8
                        at = ((((rank * 65 + logical // 8) * 128 + k // 16) * 8 + logical % 8) * 16 + within)
                        self.assertEqual(int(packed[at]), expected)
            image = packed.reshape(4, 65, 128, 8, 16)
            self.assertTrue((image[rank, 32, :, 1:] == 0).all())

    def test_tp4_w13_preserves_each_rank_and_parent_word(self):
        shape = (2, 512, 128)
        for word_bytes in (1, 8):
            dtype = np.dtype(f"<u{word_bytes}")
            source = np.random.default_rng(11290).integers(
                0, np.iinfo(dtype).max, size=shape, dtype=dtype, endpoint=True)
            qpn = bytearray()
            for parent in source:
                transform = pack_scales if word_bytes == 1 else pack_codes
                qpn.extend(transform(parent.tobytes(), 512, 2048))
            packed = np.frombuffer(repack_tp4_w13(memoryview(qpn), word_bytes), dtype=dtype)
            restored = np.empty_like(source)
            for parent in range(2):
                for row in range(512):
                    for group in range(128):
                        pair = parent * 2 + (group // 16) % 2
                        lane = (row % 8 // 4) * 16 + pair * 4 + row % 4
                        record = row // 8 * 4 + group // 32
                        if word_bytes == 8:
                            index = ((record * 8 + group % 16 // 2) * 32 + lane) * 2 + group % 2
                        else:
                            index = (record * 32 + lane) * 16 + group % 16
                        restored[parent, row, group] = packed[index]
            np.testing.assert_array_equal(restored, source)

    def test_w8_n8k16_preserves_represented_codes_and_scales(self):
        rows, columns = 24, 256
        rng = np.random.default_rng(9105)
        source = (rng.standard_normal((rows, columns), dtype=np.float32).view("<u4") >> 16).astype("<u2")
        row_codes, row_scales = encode_tile_rows(source, layout=ROW_LAYOUT)
        tiled_codes, tiled_scales = encode_tile_rows(source, layout=TILE_LAYOUT)
        packed = tiled_codes.reshape(-1)
        for row in range(rows):
            for first in range(0, columns, 16):
                offset = (row // 8) * 8 * columns + (first // 16) * 128 + (row % 8) * 16
                np.testing.assert_array_equal(packed[offset:offset + 16], row_codes[row, first:first + 16])
        self.assertEqual(row_scales.tobytes(), tiled_scales.tobytes())

    def test_hc_up_original_bf16_words(self):
        # Include every 16-bit pattern, preserving NaN payloads and signed zero
        # as words. The scalar oracle enumerates physical tile coordinates.
        source = np.arange(8192 * 256, dtype=np.uint32).astype("<u2").reshape(8192, 256)
        expected = np.empty_like(source).reshape(-1)
        index = 0
        for h_tile in range(128):
            for k_tile in range(16):
                for stream in range(4):
                    for h in range(16):
                        for k in range(16):
                            expected[index] = source[stream * 2048 + h_tile * 16 + h, k_tile * 16 + k]
                            index += 1
        self.assertEqual(pack_hc_up(source.tobytes()), expected.tobytes())
        # Random words distinguish repeated row/tile coordinates as well.
        source = np.random.default_rng(9104).integers(0, 65536, (8192, 256), dtype="<u2")
        packed = np.frombuffer(pack_hc_up(source.tobytes()), dtype="<u2").reshape(128, 16, 4, 16, 16)
        for row in range(8192):
            for k_tile in range(16):
                np.testing.assert_array_equal(
                    packed[row % 2048 // 16, k_tile, row // 2048, row % 16],
                    source[row, k_tile * 16:(k_tile + 1) * 16])

    def test_original_words_and_intermediate_shards(self):
        for rows, columns in ((512, 2048), (2048, 512)):
            for code, transform in ((True, pack_codes), (False, pack_scales)):
                width = 8 if code else 1
                source = np.random.default_rng(9103).integers(0, 256, (rows, columns // 16, width), dtype=np.uint8)
                packed = transform(source.tobytes(), rows, columns)
                self.assertEqual(packed, scalar_oracle(source.tobytes(), rows, columns, code))
                image = np.frombuffer(packed, dtype=np.uint8).reshape(rows // 32, columns // 16, 32, width)
                for ranks in (1, 2, 4):
                    for rank in range(ranks):
                        if rows == 512:
                            local_rows = rows // ranks
                            expected = transform(source[rank*local_rows:(rank+1)*local_rows].tobytes(), local_rows, columns)
                            actual = image[rank*(rows//32//ranks):(rank+1)*(rows//32//ranks)].tobytes()
                        else:
                            local_columns = columns // ranks
                            begin = rank * (local_columns // 16)
                            expected = transform(source[:, begin:begin+local_columns//16].tobytes(), rows, local_columns)
                            actual = image[:, begin:begin+local_columns//16].tobytes()
                        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
