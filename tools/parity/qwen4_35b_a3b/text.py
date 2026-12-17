"""Compare main/MTP decoder images with the independent short CPU reference.

The single full-model criterion is relative L2 <= 1%, and maximum absolute
error <= 1e-3 + 2% of the reference maximum. The tail greedy token must agree.
These are short numerical/state fixture gates, not a model quality evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def values(bits,dtype="bfloat16"):
    if dtype=="float16":return np.asarray(bits,dtype=np.uint16).view(np.float16).astype(np.float64)
    return (bits.astype(np.uint32)<<16).view(np.float32).astype(np.float64)


def compare(label,actual,reference):
    if actual.shape!=reference.shape:raise ValueError(f'{label}: tensor shape mismatch')
    if not np.isfinite(actual).all():raise ValueError(f'{label}: nonfinite decoder output')
    difference=actual-reference
    l2=float(np.linalg.norm(difference.ravel())/max(np.linalg.norm(reference.ravel()),1e-30))
    maximum=float(np.max(np.abs(difference)))
    if l2>1e-2 or maximum>1e-3+.02*float(np.max(np.abs(reference))):
        raise ValueError(f'{label}: independent reference mismatch: relative_l2={l2:.8g}, max_abs={maximum:.8g}')
    return {'relative_l2':l2,'max_abs':maximum}


def verify(reference: Path,output: Path):
    results={}
    with np.load(reference) as golden:
        ids=golden['ids']
        activation_dtype=str(golden['activation_dtype']) if 'activation_dtype' in golden else 'bfloat16'
        if ids.tolist()!=[248045,8948,198,9707,248046,198]:raise ValueError('reference does not describe this explicit short token fixture')
        for layer in range(40):
            expected=values(golden[f'layer_{layer}'],activation_dtype)
            actual=values(np.fromfile(output/f'layer-{layer}.a16',dtype='<u2'),activation_dtype).reshape(expected.shape)
            results[f'layer_{layer}']=compare(f'layer {layer} complete HC',actual,expected)
        for filename,key in [('prefill-tail-logits.bf16','logits'),('verify-tail-logits.bf16','logits'),
                             ('zero-accepted-tail-logits.bf16','logits'),('mtp-prefill-tail-logits.bf16','mtp_logits')]:
            expected=values(golden[key][-1])
            actual=values(np.fromfile(output/filename,dtype='<u2'))
            results[filename]=compare(filename,actual,expected)
            if int(actual.argmax())!=int(expected.argmax()):
                raise ValueError(f'{filename}: greedy token differs: {actual.argmax()} vs {expected.argmax()}')
        hidden=values(np.fromfile(output/'prefill-hidden.a16',dtype='<u2'),activation_dtype).reshape(-1,8192)
        results['complete_target_hidden']=compare('complete target HC tap',hidden,values(golden['hidden'],activation_dtype))
        ranks=int(golden['ranks'])
    return {'result':'PASS','ranks':ranks,'activation_dtype':activation_dtype,'occupied_input_tokens':len(ids),
            'scope':'main/MTP short numerical and state fixture; no quality or throughput claim',
            'worst_relative_l2':max(result['relative_l2'] for result in results.values()),
            'comparisons':results}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(verify(args.reference,args.output),indent=2))


if __name__=='__main__':main()
