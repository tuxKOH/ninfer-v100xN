"""Exercise direct and prepacked multi-projection companion attachment."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.artifact.container import Artifact, ArtifactIdentity, ArtifactWriter, ResourceSpec
from tools.artifact.layout_metadata import encoded_size
from tools.convert.qwen4_35b_a3b import dflash2


class CompanionAttachmentTest(unittest.TestCase):
    def test_multiple_projections_preserve_target_and_match_prepacked(self):
        names = ['layers.0.self_attn.q_proj.weight', 'layers.0.self_attn.k_proj.weight']
        shape = [32, 128]
        word_bytes = 2 * 32 * 128
        header = {name: {'shape': shape, 'dtype': 'BF16',
                        'data_offsets': [i * word_bytes, (i + 1) * word_bytes]}
                  for i, name in enumerate(names)}
        size = encoded_size('volta-qpn-n32-k128-v1', 'FP8_E4M3FN_ROW_BF16S', shape)
        payloads = [bytes([i + 1]) * size for i in range(2)]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, companion, packed = root / 'target.ninfer', root / 'companion', root / 'packed'
            companion.mkdir()
            packed.mkdir()
            (companion / 'model.safetensors').write_bytes(bytes(word_bytes * 2))
            with ArtifactWriter(source, ArtifactIdentity('qwen4-35b-a3b', 'nvfp4'),
                                [ResourceSpec('original', 'raw-bytes-v1', 7)]) as writer:
                writer.write('original', b'keep-me')
            metrics = {name: {'source_format': 'BF16'} for name in names}
            for name, payload in zip(names, payloads):
                (packed / (name + '.fp8')).write_bytes(payload)
            (packed / 'conversion.json').write_text(json.dumps(metrics))
            with patch.object(dflash2, 'companion_inventory', return_value=({}, header, 0)), \
                 patch.object(dflash2, 'quantize_projection',
                              side_effect=[(p, metrics[n]) for n, p in zip(names, payloads)]) as quantize:
                dflash2.convert(source, companion, root / 'direct.ninfer', 'fp8-projections-v1')
                self.assertEqual(quantize.call_count, 2)
                dflash2.convert(source, companion, root / 'prepared.ninfer', 'fp8-projections-v1', packed)
                self.assertEqual(quantize.call_count, 2)
            with Artifact(root / 'direct.ninfer') as direct, Artifact(root / 'prepared.ninfer') as prepared:
                self.assertEqual(direct.identity, prepared.identity)
                for name, expected in [('original', b'keep-me'), *[
                        (dflash2.PREFIX + n.replace('.', '/'), p) for n, p in zip(names, payloads)]]:
                    with direct.payload(name) as actual, prepared.payload(name) as other:
                        self.assertEqual(bytes(actual), expected)
                        self.assertEqual(bytes(actual), bytes(other))


if __name__ == '__main__':
    unittest.main()
