"""Append an offline BF16 vocabulary bound index; original head words stay intact.

The index is auxiliary search metadata. Every retained winner is recomputed
from the original BF16 head. It is not a replacement quantized target head.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from tools.artifact.container import (
    Artifact, MAGIC, PREFIX, PAYLOAD_ALIGNMENT, TensorObject, TensorSpec,
    align_up, encode_directory, plan_objects,
)
from tools.convert.qwen4_35b_a3b.hcx_w16 import reflink_payload, write_exact

PREFIX_NAME = 'native/lm_head/bound_index/'
ROWS, HIDDEN, GROUPS = 62080, 2048, 64


def encode_rows(words: np.ndarray):
    """One N32 block, original BF16 words -> packed bound metadata."""
    if words.dtype != np.dtype('<u2') or words.shape != (32, HIDDEN):
        raise ValueError('head index requires N32/K2048 BF16 words')
    values = (words.astype('<u4') << 16).view('<f4').reshape(32, GROUPS, 32)
    if not np.isfinite(values).all():
        raise ValueError('head index requires finite original BF16 weights')
    scales = np.maximum(np.abs(values).max(axis=2) / np.float32(7), np.float32(2**-24)).astype('<f2')
    if not np.isfinite(scales).all():
        raise ValueError('head index scale exceeds FP16')
    codes = np.clip(np.rint(values / scales.astype('<f4')[:, :, None]), -7, 7).astype(np.int8)
    error = values.astype('<f8') - codes.astype('<f8') * scales.astype('<f8')[:, :, None]
    # Match the frozen sequential FP64 sum and round the error norm upward.
    norm = np.sqrt(np.cumsum(error * error, axis=2)[:, :, -1])
    upper = norm.astype('<f2')
    upper = np.where(upper.astype('<f8') < norm, np.nextafter(upper, np.float16(np.inf)), upper).astype('<f2')
    factors = np.stack((scales, upper), axis=2).transpose(1, 0, 2).copy()
    bank = codes.reshape(32, HIDDEN)
    low = np.array([0, 1, 2, 3, 8, 9, 10, 11])
    high = np.array([4, 5, 6, 7, 12, 13, 14, 15])
    lane = np.arange(32)
    row = ((lane // 4) % 4) * 8 + (lane & 3) + ((lane & 16) >> 2)
    bank = bank[row].reshape(32, HIDDEN // 16, 16).transpose(1, 0, 2)
    packed = (bank[:, :, low] + 8).astype(np.uint8) | ((bank[:, :, high] + 8).astype(np.uint8) << 4)
    square_error = np.cumsum(upper.astype('<f8') ** 2, axis=1)[:, -1]
    square_scale = np.cumsum(scales.astype('<f8') ** 2, axis=1)[:, -1]
    # The frozen upper-bound implementation deliberately pads the FP64 root.
    roots = np.sqrt(np.stack((square_error, square_scale), axis=1)) * float.fromhex('0x1.000000000001p0')
    row_norms = np.nextafter(roots.astype('<f4'), np.float32(np.inf))
    return packed.tobytes(), factors.tobytes(), row_norms.tobytes()


def rank_rows(rank):
    return np.concatenate([np.arange(a + rank * ((b-a)//4), a + (rank+1) * ((b-a)//4))
                           for a, b in ((0, 16384), (16384, 98304), (98304, 248320))])


def convert(source_path: Path, output_path: Path):
    if output_path.exists():
        raise FileExistsError(output_path)
    if source_path.stat().st_dev != output_path.parent.stat().st_dev:
        raise ValueError('head index requires the same reflink filesystem')
    with Artifact(source_path) as source, source_path.open('rb') as original:
        head = source.find('native/lm_head/weight')
        if (source.identity.model_id != 'qwen4-35b-a3b' or not isinstance(head, TensorObject)
                or head.format != 'BF16' or head.shape != (248320, HIDDEN)
                or head.layout != 'contiguous-le-v1'):
            raise ValueError('head index requires the registered original BF16 target head')
        if any(o.name.startswith(PREFIX_NAME) for o in source.objects):
            raise ValueError('head index already exists')
        specs = (TensorSpec(PREFIX_NAME+'codes', (4, ROWS//32, HIDDEN//16, 32, 8), 'U8', 'contiguous-le-v1'),
                 TensorSpec(PREFIX_NAME+'factors', (4, ROWS//32, GROUPS, 32, 2), 'FP16', 'contiguous-le-v1'),
                 TensorSpec(PREFIX_NAME+'row_norms', (4, ROWS, 2), 'FP32', 'contiguous-le-v1'))
        payload_bytes = source.file_bytes-source.payload_offset
        start = align_up(payload_bytes, PAYLOAD_ALIGNMENT)
        added = tuple(replace(o, offset=o.offset+start) for o in plan_objects(specs))
        directory = encode_directory(source.identity, source.objects+added)
        base = align_up(PREFIX.size+len(directory), PAYLOAD_ALIGNMENT)
        fs = os.statvfs(output_path.parent)
        if fs.f_bavail*fs.f_frsize < sum(o.bytes for o in added)+(24<<30):
            raise OSError('head index would leave less than 24 GiB free')
        with TemporaryDirectory(prefix='.qwen4-head-index-', dir=output_path.parent) as pending:
            staged = Path(pending)/output_path.name
            with staged.open('w+b') as target:
                target.truncate(base+added[-1].offset+added[-1].bytes)
                write_exact(target.fileno(), PREFIX.pack(MAGIC,len(directory))+directory,0)
                reflink_payload(original.fileno(),target.fileno(),source.payload_offset,base,payload_bytes,fs.f_frsize)
                with source.payload(head) as payload:
                    words=np.frombuffer(payload,dtype='<u2').reshape(248320,HIDDEN)
                    for rank in range(4):
                        logical=rank_rows(rank)
                        for tile in range(ROWS//32):
                            parts=encode_rows(words[logical[tile*32:(tile+1)*32]])
                            for obj,part in zip(added,parts):
                                rank_bytes=obj.bytes//4
                                write_exact(target.fileno(),part,base+obj.offset+rank*rank_bytes+tile*len(part))
                        print(f'encoded head bound index rank{rank}',flush=True)
                    del words
                os.fsync(target.fileno())
            with Artifact(staged) as converted:
                if converted.objects != source.objects+added:
                    raise ValueError('head index inventory read-back differs')
            os.link(staged,output_path)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();convert(args.source,args.output)
