"""Admit the recovered numerical profile only with its actual artifact contract."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.v100.launcher_command import (QWEN4_FC32, QWEN4_W16, qwen4_configuration,
                                        qwen4_arguments, qwen4_defaults, validate_qwen4)


class FrozenLauncher(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'model.ninfer'
        self.objects = []
        for name, fmt, layout, shape in (
            ('native/lm_head/weight', 'BF16', 'contiguous-le-v1', [248320, 2048]),
            ('native/mtp/lm_head/weight', 'W8G128_F16S', 'volta-w8-n32k16-v1', [248320, 2048]),
            ('experimental/mtp4-fc-delta/down', 'FP32', 'contiguous-le-v1', [32, 2048]),
            ('experimental/mtp4-fc-delta/up_transposed', 'FP32', 'contiguous-le-v1', [32, 2048]),
            ('experimental/mtp4-fc-delta/proposal_gains', 'FP32', 'contiguous-le-v1', [3]),
            ('native/lm_head/bound_index/codes', 'U8', 'contiguous-le-v1', [4, 1940, 128, 32, 8]),
            ('native/lm_head/bound_index/factors', 'FP16', 'contiguous-le-v1', [4, 1940, 64, 32, 2]),
            ('native/lm_head/bound_index/row_norms', 'FP32', 'contiguous-le-v1', [4, 62080, 2]),
        ):
            self.objects.append(dict(name=name, kind='tensor', format=fmt, layout=layout, shape=shape))
        for suffix in [*(f'layers/{i}' for i in range(40)), 'draft']:
            self.objects.append(dict(name='experimental/moe-controls/' + suffix, kind='tensor',
                                     format='FP16', layout='contiguous-le-v1', shape=[4, 65, 128, 8, 16]))

    def write(self, weights=QWEN4_FC32):
        data = json.dumps(dict(identity=dict(model_id='qwen4-35b-a3b', weights_id=weights),
                               objects=self.objects)).encode()
        self.path.write_bytes(struct.pack('<8sQ', b'NINFER\0\3', len(data)) + bytes(16) + data)

    def settings(self, profile):
        return dict(model_profile='35b', **qwen4_configuration(profile))

    def test_default_follows_embedded_index(self):
        with patch.dict('os.environ', NINFER_35B_ARTIFACT=str(self.path)):
            self.write()
            settings = qwen4_defaults(self.path.parent)
            self.assertEqual(settings['qwen4_profile'], 'tp4-mtp4-frozen')
            validate_qwen4(settings, self.path)
            self.objects = [x for x in self.objects if not x['name'].endswith('/row_norms')]
            self.write()
            self.assertNotEqual(qwen4_defaults(self.path.parent)['qwen4_profile'], 'tp4-mtp4-frozen')
            self.write(QWEN4_W16)
            self.assertEqual(qwen4_defaults(self.path.parent)['qwen4_profile'], 'tp4-dflash7')

    def test_native_command_and_missing_index_rejection(self):
        self.write()
        settings = self.settings('tp4-mtp4-frozen')
        validate_qwen4(settings, self.path)
        flags = qwen4_arguments(settings)
        for flag in ('--qwen4-mtp4-long-context', '--qwen4-mtp4-early-verify',
                     '--qwen4-mtp4-draft-dense-attention', '--qwen4-hcx-w16'):
            self.assertIn(flag, flags)
        self.assertEqual((settings['draft_tokens'], settings['draft_selection']), (4, 'fixed'))
        self.assertEqual((settings['max_context'], settings['kv_capacity']), (1048576, '1048576'))
        self.objects = [x for x in self.objects if not x['name'].endswith('/row_norms')]
        self.write()
        with self.assertRaisesRegex(ValueError, 'embedded head bound index'):
            validate_qwen4(settings, self.path)

    def test_adaptive_requires_companion_and_same_native_flags(self):
        self.write()
        settings = self.settings('tp4-adaptive-frozen')
        with self.assertRaisesRegex(ValueError, 'embedded FP8'):
            validate_qwen4(settings, self.path)
        # The existing real companion schema tests cover all 82 objects.
        with patch('tools.v100.launcher_command.validate_df2_companion') as companion:
            validate_qwen4(settings, self.path)
            companion.assert_called_once_with(self.path)
            for policy in ('phase', 'phase-probe'):
                validate_qwen4(settings | {'draft_selection': policy}, self.path)
                with self.assertRaisesRegex(ValueError, 'indexed TP4'):
                    validate_qwen4(settings | {'draft_selection': policy, 'qwen4_profile':'tp4-adaptive'}, self.path)
        self.assertEqual(qwen4_arguments(settings), qwen4_arguments(self.settings('tp4-mtp4-frozen')))
        self.assertEqual((settings['draft_tokens'], settings['draft_selection']), (7, 'phase'))
        self.assertEqual((settings['max_context'], settings['kv_capacity']), (262144, '262144'))

    def test_changed_artifact_and_unsupported_runtime_rejected(self):
        settings = self.settings('tp4-mtp4-frozen')
        self.write(QWEN4_W16)
        with self.assertRaisesRegex(ValueError, 'requires FC32'):
            validate_qwen4(settings, self.path)
        self.write()
        validate_qwen4(settings | {'vision': True, 'vision_device': 'gpu'}, self.path)
        for key, bad in [('greedy', False), ('max_concurrency', 2),
                         ('draft_tokens', 5), ('cuda_graph', False)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_qwen4(settings | {key: bad}, self.path)
        self.objects[-1]['shape'] = [4, 64, 128, 8, 16]
        self.write()
        with self.assertRaisesRegex(ValueError, 'offline MoE controls'):
            validate_qwen4(settings, self.path)


if __name__ == '__main__':
    unittest.main()
