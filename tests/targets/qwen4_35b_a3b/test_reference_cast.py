"""The CPU oracle must round represented FP64 directly to binary16."""
import math
import struct
import unittest

import numpy as np
import torch

from tools.reference.qwen4_35b_a3b import text


class ReferenceCastTest(unittest.TestCase):
    def test_half_midpoints_and_extremes(self):
        values=[0.,-0.,2.**-25,math.nextafter(2.**-25,math.inf),2.**-24,65504.]
        for exponent in range(-14,15):
            for sign in [-1.,1.]:
                midpoint=sign*math.ldexp(1.+2.**-11,exponent)
                values.extend([math.nextafter(midpoint,-math.inf),midpoint,
                               math.nextafter(midpoint,math.inf),
                               sign*math.ldexp(1.+2.**-11+2.**-24,exponent)])
        expected=np.array([int.from_bytes(struct.pack('<e',v),'little') for v in values],dtype=np.uint16)
        previous=text.ACTIVATION_DTYPE
        try:
            text.ACTIVATION_DTYPE=torch.float16
            result=text.activation_cast(torch.tensor(values,dtype=torch.float64))
            np.testing.assert_array_equal(result.numpy().view(np.uint16),expected)
        finally:
            text.ACTIVATION_DTYPE=previous

    def test_bfloat16_boundary_is_unchanged(self):
        values=torch.tensor([0.,-0.,1.+2.**-8,1.+2.**-8+2.**-25,2.**-125],dtype=torch.float64)
        previous=text.ACTIVATION_DTYPE
        try:
            text.ACTIVATION_DTYPE=torch.bfloat16
            self.assertTrue(torch.equal(text.activation_cast(values).view(torch.uint16),
                                        values.to(torch.bfloat16).view(torch.uint16)))
        finally:
            text.ACTIVATION_DTYPE=previous


if __name__=='__main__':unittest.main()
