"""Check the packed Volta projection against independent FP64 dot products."""

import argparse
import ctypes
import json

import torch

from worker import PackedProjection, quantize_rows


def milliseconds(function):
    for _ in range(4):
        function()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(16):
        function()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library")
    parser.add_argument("--w8", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda:1")
    with torch.cuda.device(device):
        torch.manual_seed(718)
        library = ctypes.CDLL(args.library)
        for n, k in ((6144, 5120), (5120, 4096), (34816, 5120), (5120, 17408)):
            weights = torch.randn((n, k), dtype=torch.float16, device=device).mul_(0.04)
            projection = PackedProjection(weights, library, args.w8)
            if args.w8:
                codes, scales = quantize_rows(weights)
                represented = codes.double() * scales.double()
            else:
                represented = weights.double()
            for m in (8, 16):
                inputs = torch.randn((m, k), dtype=torch.float16, device=device).mul_(0.2)
                result = projection.project(inputs)
                expected = inputs.double() @ represented.T
                torch.testing.assert_close(result.double(), expected, atol=2e-5, rtol=2e-5)
                print(json.dumps({
                    "shape": (m, n, k),
                    "max_error": (result.double() - expected).abs().max().item(),
                    "packed_ms": milliseconds(lambda: projection.project(inputs)),
                    "torch_ms": milliseconds(
                        lambda: torch.mm(inputs, weights.T, out_dtype=torch.float32)),
                }), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
