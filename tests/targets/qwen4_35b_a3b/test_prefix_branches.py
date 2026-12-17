"""Run QWEN4_TEST_API=http://127.0.0.1:6198/v1 python3 test_prefix_branches.py.

Use an idle, freshly started TP4 single-lane greedy server with chunk 4096.
"""
import base64
import json
import struct
import zlib
import os
import unittest
import urllib.request

API = os.environ.get('QWEN4_TEST_API', '').rstrip('/')


@unittest.skipUnless(API, 'requires a dedicated Qwen4 server')
class PrefixBranches(unittest.TestCase):
    def test_siblings_after_unrelated_request(self):
        with urllib.request.urlopen(API + '/models', timeout=10) as response:
            model = json.load(response)['data'][0]['id']

        def ask(text):
            payload = dict(model=model, messages=[dict(role='user', content=text)],
                           temperature=0, max_tokens=63)
            request = urllib.request.Request(API + '/chat/completions', data=json.dumps(payload).encode(),
                                             headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(request, timeout=240) as response:
                result = json.load(response)
            usage = result['usage']
            return (result['choices'][0]['message'], usage['prompt_tokens'],
                    usage.get('prompt_tokens_details', {}).get('cached_tokens', 0))

        if os.environ.get('QWEN4_TEST_VISION'):
            def photo(rgb, question='What is the color?'):
                def chunk(kind, data):
                    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))

                header = struct.pack('>IIBBBBB', 224, 224, 8, 2, 0, 0, 0)
                pixels = zlib.compress((bytes(1) + bytes(rgb) * 224) * 224)
                png = bytes.fromhex('89504e470d0a1a0a') + chunk(b'IHDR', header) + chunk(b'IDAT', pixels) + chunk(b'IEND', b'')
                url = 'data:image/png;base64,' + base64.b64encode(png).decode()
                return [dict(type='image_url', image_url=dict(url=url)), dict(type='text', text=question)]

            red = photo([255, 0, 0])
            blue = photo([0, 0, 255])
            first, count, cold = ask(red)
            self.assertEqual(cold, 0)
            second, other, changed = ask(blue)
            self.assertEqual(changed, 0)
            ask('unrelated text')
            self.assertEqual(ask(red), (first, count, count))
            self.assertEqual(ask(blue), (second, other, other))
            self.assertEqual(ask(photo([255, 0, 0], 'Give the exact primary color.'))[2], 0)
            self.assertEqual(ask(red), (first, count, count))

        root = 'Read this reference:' + ' abc' * 4500
        a = root + ' Write a sorting function in Python.'
        b = root + ' Write a queue in C++.'
        first, count, cold = ask(a)
        self.assertEqual(cold, 0)
        self.assertEqual(ask(a), (first, count, count))
        second, other, partial = ask(b)
        self.assertEqual(partial, 4096)
        self.assertEqual(ask('Independent request. Explain two plus two.')[2], 0)
        self.assertEqual(ask(a), (first, count, count))
        self.assertEqual(ask(b), (second, other, other))
        self.assertEqual(ask(a), (first, count, count))


if __name__ == '__main__':
    unittest.main()
