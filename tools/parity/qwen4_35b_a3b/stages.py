"""Locate text-decoder error using the actual represented input to each stage.

This isolates HC, mixer and MoE formulas from accumulated model drift. It does
not replace the independent complete-trajectory gate in text.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tools.parity.qwen4_35b_a3b.text import compare, values
from tools.reference.qwen4_35b_a3b.text import Checkpoint, attention, gdn, hc, inject, moe, ple


def run(source: Path, output: Path, ranks: int, layers: int, start_layer: int = 0):
    checkpoint = Checkpoint(source, ranks)
    ids = [248045, 8948, 198, 9707, 248046, 198]

    def read(stage, layer, width, rank=0):
        suffix = f'-rank{rank}' if rank else ''
        bits = np.fromfile(output/f'{stage}-{layer}{suffix}.bf16', dtype='<u2').copy()
        return torch.from_numpy(bits).view(torch.bfloat16).reshape(len(ids), width)

    def check(label, actual, expected):
        a = values(actual.view(torch.uint16).numpy())
        b = values(expected.view(torch.uint16).numpy())
        try:
            result = {'result': 'PASS', **compare(label, a, b)}
        except ValueError as error:
            result = {'result': 'FAIL', 'error': str(error)}
        different=np.flatnonzero(a.ravel()!=b.ravel())
        result['different_bf16_words']=int(different.size)
        if different.size:result['first_different_word']=int(different[0])
        print(json.dumps({'stage': label, **result}), flush=True)

    with torch.no_grad():
        residual = (read('layer', start_layer-1, 8192) if start_layer else
                    checkpoint.tensor('model.language_model.embed_tokens.weight')[ids].repeat(1, 4))
        for layer in range(start_layer, layers):
            prefix = f'model.language_model.layers.{layer}'
            if layer == 1:
                residual = ple(checkpoint, residual, ids, prefix+'.ple')
            actual_mixed = read('mixer-input', layer, 2048)
            expected_mixed, attention_gate = hc(checkpoint, residual, prefix+'.attn_hyper_connection')
            check(f'{layer}: attention HC', actual_mixed, expected_mixed)
            observations = {}
            expected_branch = attention(checkpoint, actual_mixed, prefix+'.self_attn', observations) if layer % 4 == 3 else gdn(checkpoint, actual_mixed, prefix+'.linear_attn', observations)
            if (output/f'attn-query-{layer}.bf16').exists():
                for name, expected in observations.items():
                    owners=list(range(ranks))
                    if name in ('key','value') and ranks==4:owners=[0,2]
                    parts=[read('attn-'+name,layer,expected.shape[-1]//len(owners),rank) for rank in owners]
                    check(f'{layer}: attn-{name}',torch.cat(parts,-1),expected)
            if (output/f'gdn-projection-{layer}.bf16').exists():
                for name, expected in observations.items():
                    parts = [read('gdn-'+name, layer, expected.shape[-1]//ranks, rank) for rank in range(ranks)]
                    if name in ('projection', 'conv'):
                        split = [torch.split(part, [2048//ranks,2048//ranks,4096//ranks], -1) for part in parts]
                        actual = torch.cat([torch.cat([part[section] for part in split], -1) for section in range(3)], -1)
                    else:
                        actual = torch.cat(parts, -1)
                    check(f'{layer}: gdn-{name}', actual, expected)
            actual_branch = read('mixer-output', layer, 2048)
            check(f'{layer}: attention/GDN', actual_branch, expected_branch)
            post_attention = inject(residual, actual_branch, attention_gate)
            expected_moe_input, moe_gate = hc(checkpoint, post_attention, prefix+'.mlp_hyper_connection')
            actual_moe_input = read('moe-input', layer, 2048)
            check(f'{layer}: MoE HC', actual_moe_input, expected_moe_input)
            actual_moe_output = read('moe-output', layer, 2048)
            check(f'{layer}: MoE', actual_moe_output, moe(checkpoint, actual_moe_input, prefix+'.mlp'))
            actual_residual = read('layer', layer, 8192)
            check(f'{layer}: injection', actual_residual, inject(post_attention, actual_moe_output, moe_gate))
            residual = actual_residual
    checkpoint.stack.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ranks', type=int, choices=(2, 4), required=True)
    parser.add_argument('--layers', type=int, default=8)
    parser.add_argument('--start-layer', type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.start_layer < args.layers <= 40:
        parser.error('require 0 <= start-layer < layers <= 40')
    torch.set_num_threads(4)
    run(args.source, args.output, args.ranks, args.layers, args.start_layer)


if __name__ == '__main__':
    main()
