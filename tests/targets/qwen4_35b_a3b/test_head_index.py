"""Independent scalar oracle for the offline BF16 vocabulary bound index."""
import math
import struct
import unittest
import numpy as np
from tools.convert.qwen4_35b_a3b.head_index import encode_rows, rank_rows


class HeadIndexTest(unittest.TestCase):
    def test_scalar_codes_and_upward_bounds(self):
        rng=np.random.default_rng(9812)
        values=rng.uniform(-.25,.25,(32,2048)).astype('<f4')
        words=(values.view('<u4')>>16).astype('<u2')
        codes,factors,norms=encode_rows(words)
        codes=np.frombuffer(codes,dtype=np.uint8).reshape(128,32,8)
        factors=np.frombuffer(factors,dtype='<f2').reshape(64,32,2)
        norms=np.frombuffer(norms,dtype='<f4').reshape(32,2)
        low=(0,1,2,3,8,9,10,11);high=(4,5,6,7,12,13,14,15)
        for row in range(32):
            lane=next(i for i in range(32) if ((i//4)%4)*8+(i&3)+((i&16)>>2)==row)
            error_sum=scale_sum=0.
            for group in range(64):
                original=[struct.unpack('<f',struct.pack('<I',int(w)<<16))[0] for w in words[row,group*32:(group+1)*32]]
                scale=struct.unpack('<e',struct.pack('<e',max(max(abs(v) for v in original)/7,2**-24)))[0]
                expected=[max(-7,min(7,round(v/scale))) for v in original]
                self.assertEqual(float(factors[group,row,0]),scale)
                error=math.sqrt(sum((v-q*scale)**2 for v,q in zip(original,expected)))
                self.assertGreaterEqual(float(factors[group,row,1]),error)
                rounded=struct.unpack('<H',struct.pack('<e',error))[0]
                if struct.unpack('<e',struct.pack('<H',rounded))[0]<error:rounded+=1
                self.assertEqual(int(factors[group,row,1:].view('<u2')[0]),rounded)
                for part in range(2):
                    for i,(a,b) in enumerate(zip(low,high)):
                        packed=(expected[part*16+a]+8)|((expected[part*16+b]+8)<<4)
                        self.assertEqual(int(codes[group*2+part,lane,i]),packed)
                error_sum+=float(factors[group,row,1])**2
                scale_sum+=scale**2
            for index,total in enumerate((error_sum,scale_sum)):
                bound=np.float32(math.sqrt(total)*float.fromhex('0x1.000000000001p0'))
                bound=np.nextafter(bound,np.float32(np.inf))
                self.assertEqual(norms[row,index].tobytes(),bound.tobytes())

    def test_vocab_shards_cover_exact_original_rows(self):
        parts=[rank_rows(rank) for rank in range(4)]
        self.assertTrue(all(len(p)==62080 for p in parts))
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)),np.arange(248320))
        self.assertTrue(all(np.all(np.diff(p)>0) for p in parts))


if __name__=='__main__':unittest.main()
