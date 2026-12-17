"""Launcher command/admission and owned-child lifecycle checks, without CUDA."""
from pathlib import Path
import json
import os
import pty
import select
import fcntl
import struct
import termios
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.v100.launcher_command import QWEN4_FC32, QWEN4_N8K16, QWEN4_W8, QWEN4_W16
from tools.v100.launcher_command import qwen4_defaults, qwen4_df2_configuration
from tools.v100.ninfer_tui import Launcher, Server, Settings, default_settings, main, model_settings_path


class LaunchContract(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.artifact = Path(self.directory.name) / 'model.ninfer'
        self.artifact.touch()
        self.settings = Settings(binary=sys.executable, artifact=str(self.artifact),
                                 log=str(Path(self.directory.name) / 'request.jsonl'))

    def test_coding_and_dflash_commands(self):
        for profile, drafts, context in [('quasar-mtp4', '4', '180000'),
                                          ('quasar-long', '4', '180000'),
                                          ('quasar-dflash7', '7', '98304')]:
            with self.subTest(profile=profile):
                self.settings.apply_profile(profile)
                self.settings.artifact = str(self.artifact)
                self.settings.validate()
                command = self.settings.command()
                self.assertEqual(command[command.index('--draft-tokens') + 1], drafts)
                self.assertEqual(command[command.index('--max-context') + 1], context)
                self.assertEqual('--volta-long-attention' in command, profile == 'quasar-long')
                self.assertEqual('--lm-head-draft' in command, profile != 'quasar-dflash7')
                if profile == 'quasar-long':
                    self.assertIn('--greedy', command)
                    self.assertIn('--no-prefix-reuse', command)

    def test_esp_configuration_round_trip(self):
        self.assertNotIn('--esp-vectors', self.settings.command())
        self.settings.esp_strength_percent = 25
        self.settings.validate()
        command = self.settings.command()
        self.assertTrue(Path(command[command.index('--esp-vectors') + 1]).is_file())
        self.assertEqual(command[command.index('--esp-strength') + 1], '0.25')
        saved = Path(self.directory.name) / 'settings.json'
        self.settings.save(saved)
        self.settings.apply_profile('quasar-mtp4')
        self.assertNotIn('--esp-vectors', self.settings.command())
        self.settings.load(saved)
        self.assertEqual(self.settings.command(), command)
        self.settings.tp, self.settings.devices = 4, '0,1,2,3'
        self.settings.validate()
        tp4_command = self.settings.command()
        self.assertEqual(tp4_command[tp4_command.index('--tp') + 1], '4')
        self.settings.long_attention = True
        with self.assertRaisesRegex(ValueError, 'ESP requires'):
            self.settings.validate()

    def test_vision_switch_and_experimental_admission(self):
        self.assertNotIn('--vision', self.settings.command())
        self.settings.vision = True
        self.settings.validate()
        command = self.settings.command()
        self.assertIn('--vision', command)
        self.assertEqual(command[command.index('--vision-max-tokens') + 1], '1024')
        self.settings.long_attention = True
        self.settings.vision_device = 'cpu'
        self.settings.validate()
        command = self.settings.command()
        self.assertEqual(command[command.index('--vision-device') + 1], 'cpu')
        self.assertEqual(command[command.index('--pending-timeout-ms') + 1], '600000')
        self.settings.fast_decode = True
        self.settings.validate()
        self.assertIn('--volta-fast-decode', self.settings.command())
        self.settings.fast_decode = False
        self.settings.long_attention = False
        self.settings.backend = 'dflash'
        with self.assertRaises(ValueError):
            self.settings.validate()
        self.settings.apply_profile('quasar-vision')
        self.settings.artifact = str(self.artifact)
        self.settings.validate()
        self.assertTrue(self.settings.vision)
        self.assertEqual(self.settings.drafts, 4)
        self.assertFalse(self.settings.prefix_reuse)
        self.settings.fast_decode = True
        self.settings.validate()
        self.assertIn('--volta-fast-decode', self.settings.command())
        self.settings.tp = 4
        self.settings.devices = '0,1,2,3'
        self.settings.validate()
        self.settings.apply_profile('quasar-long')
        self.settings.artifact = str(self.artifact)
        self.settings.validate()
        self.assertFalse(self.settings.vision)
        self.assertIn('--volta-fast-decode', self.settings.command())

    def test_history_budget_round_trip_and_long_attention_concurrency(self):
        self.assertEqual(self.settings.prefix_cache_tokens, 384000)
        self.settings.prefix_cache_tokens = 123456
        self.settings.long_attention = True
        for tp in (2, 4):
            self.settings.tp = tp
            self.settings.devices = ','.join(map(str, range(tp)))
            for concurrency in (1, 2, 4, 8):
                self.settings.max_concurrency = concurrency
                self.settings.validate()
            self.assertIn('--volta-long-attention', self.settings.command())
        path = Path(self.directory.name) / 'history.json'
        self.settings.save(path)
        restored = Settings(binary='', artifact='')
        restored.load(path)
        self.assertEqual(restored.prefix_cache_tokens, 123456)
        command = restored.command()
        self.assertEqual(command[command.index('--prefix-cache-tokens') + 1], '123456')
        for budget in (0, 1000000):
            restored.prefix_cache_tokens = budget
            restored.validate()
        restored.prefix_cache_tokens = -1
        with self.assertRaises(ValueError):
            restored.validate()

    def test_plain_decode_omits_speculative_options(self):
        self.settings.backend = 'none'
        command = self.settings.command()
        self.assertNotIn('--spec', command)
        self.assertNotIn('--draft-tokens', command)
        self.assertNotIn('--lm-head-draft', command)

    def test_settings_round_trip_excludes_secret_and_cli_overrides(self):
        path = Path(self.directory.name) / 'settings.json'
        self.settings.vision = True
        self.settings.prefix_reuse = True
        self.settings.top_p = '0.85'
        self.settings.api_key = 'private-test-secret'
        self.settings.save(path)
        self.assertNotIn('private-test-secret', path.read_text())
        restored = Settings(binary='', artifact='')
        self.assertTrue(restored.load(path))
        self.assertTrue(restored.vision)
        self.assertTrue(restored.prefix_reuse)
        self.assertEqual(restored.top_p, '0.85')
        self.assertEqual(restored.api_key, '')
        self.assertNotIn('private-test-secret', self.settings.display_command())
        self.assertIn('<API_KEY>', self.settings.display_command())
        self.assertIn('private-test-secret', self.settings.command())
        from io import StringIO
        with patch.object(sys, 'argv', ['tui', '--settings', str(path), '--profile', 'quasar-long',
                                       '--binary', sys.executable, '--artifact', str(self.artifact), '--print-command']), \
                patch('sys.stdout', new_callable=StringIO) as output:
            self.assertEqual(main(), 0)
        self.assertIn('--volta-fast-decode', output.getvalue())
        self.assertNotIn('--vision ', output.getvalue())
        self.assertNotIn('--top-p', output.getvalue())

    def test_qwen4_native_and_tp4_mtp4_command_admission(self):
        settings, _ = default_settings(Path(sys.executable), '35b')
        settings.apply_profile('native')
        settings.binary = sys.executable
        settings.artifact = str(self.artifact)

        def write_identity(weights, model='qwen4-35b-a3b'):
            directory = json.dumps({'identity': {'model_id': model, 'weights_id': weights}}).encode()
            self.artifact.write_bytes(struct.pack('<8sQ', b'NINFER\0\3', len(directory)) + bytes(16) + directory)

        write_identity('nvfp4')
        settings.context, settings.chunk = 372000, 7680
        settings.vision = True
        settings.validate()
        native = settings.command()
        self.assertIn('--vision', native)
        self.assertNotIn('--no-prefix-reuse', native)
        self.assertIn('--prefix-cache-tokens', native)
        self.assertFalse(any(arg.startswith('--qwen4-') for arg in native))
        write_identity(QWEN4_FC32)
        settings.apply_profile('tp4-mtp4')
        self.assertTrue(settings.fast_decode)
        self.assertFalse(settings.greedy)
        settings.validate()
        tp4 = settings.command()
        for flag in ('--qwen4-short-dense-attention', '--qwen4-hcx-w16', '--qwen4-mtp4-draft-dense-attention',
                     '--qwen4-mtp4-early-verify'):
            self.assertIn(flag, tp4)
        self.assertNotIn('--qwen4-mtp4-long-context', tp4)
        self.assertEqual(tp4[tp4.index('--tp') + 1], '4')
        self.assertEqual(tp4[tp4.index('--draft-tokens') + 1], '4')
        settings.pp, settings.devices = 2, '0,1,2,3,4,5,6,7'
        with self.assertRaisesRegex(ValueError, 'PP1'):
            settings.validate()
        settings.pp, settings.devices = 1, '0,1,2,3'
        for name in ('max_concurrency', 'esp_strength_percent'):
            original = getattr(settings, name)
            setattr(settings, name, 2 if type(original) is int else True)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'PP1'):
                settings.validate()
            setattr(settings, name, original)
        settings.ram_kv = True
        with self.assertRaisesRegex(ValueError, 'RAM-KV requires TP2'):
            settings.validate()
        settings.ram_kv = False
        write_identity('nvfp4', model='qwen3.8-27b')
        with self.assertRaisesRegex(ValueError, 'requires a registered Qwen4'):
            settings.validate()

    def test_qwen4_tp2_w8_ram_kv_command(self):
        settings, _ = default_settings(Path(sys.executable), '35b')
        settings.apply_profile('native')
        settings.artifact = str(self.artifact)
        settings.context, settings.chunk = 1048576, 8192
        settings.fast_decode, settings.ram_kv = True, True
        settings.ram_window = 131072
        for weights in (QWEN4_W8, QWEN4_N8K16):
            directory = json.dumps({'identity': {'model_id': 'qwen4-35b-a3b',
                                                  'weights_id': weights}}).encode()
            self.artifact.write_bytes(struct.pack('<8sQ', b'NINFER\0\3', len(directory)) + bytes(16) + directory)
            settings.validate()
            command = settings.command()
            for flag, expected in (('--tp', '2'), ('--max-context', '1048576'),
                                   ('--ram-kv-window', '131072'), ('--draft-tokens', '4')):
                self.assertEqual(command[command.index(flag) + 1], expected)
            self.assertIn('--volta-fast-decode', command)
            self.assertIn('--no-prefix-reuse', command)
            self.assertNotIn('--kv-capacity', command)
        settings.vision = True
        settings.vision_device = 'cpu'
        settings.validate()
        command = settings.command()
        self.assertEqual(command[command.index('--vision-device') + 1], 'cpu')
        self.assertIn('--no-prefix-reuse', command)
        settings.vision_device = 'gpu'
        with self.assertRaisesRegex(ValueError, 'RAM-KV requires TP2'):
            settings.validate()
        settings.vision = False
        settings.ram_window = 8192
        with self.assertRaisesRegex(ValueError, 'RAM-KV window'):
            settings.validate()
        settings.ram_window = 131072
        settings.fast_decode = False
        with self.assertRaisesRegex(ValueError, 'W8 requires TP2/TP4 Fast Decode'):
            settings.validate()

    def test_qwen4_tp2_w16_profile(self):
        settings, _ = default_settings(Path(sys.executable), '35b')
        directory = json.dumps({'identity': {'model_id': 'qwen4-35b-a3b',
                                              'weights_id': QWEN4_W16}}).encode()
        self.artifact.write_bytes(struct.pack('<8sQ', b'NINFER\0\3', len(directory)) + bytes(16) + directory)
        settings.artifact = str(self.artifact)
        settings.context, settings.chunk = 262144, 8192
        settings.ram_kv, settings.ram_window = True, 131072
        settings.apply_profile('tp2-mtp4')
        settings.validate()
        command = settings.command()
        self.assertEqual(command[command.index('--tp') + 1], '2')
        self.assertEqual(command[command.index('--draft-tokens') + 1], '4')
        self.assertIn('--qwen4-hcx-w16', command)
        self.assertNotIn('--qwen4-short-dense-attention', command)
        self.assertNotIn('--qwen4-mtp4-early-verify', command)
        settings.vision = True
        with self.assertRaisesRegex(ValueError, 'TP2 W16 MTP4 requires'):
            settings.validate()

    def test_qwen4_df2_preset_adaptive_and_companion_admission(self):
        settings, _ = default_settings(Path(sys.executable), '35b')
        settings.binary, settings.artifact = sys.executable, str(self.artifact)
        settings.vision, settings.ram_kv = True, True
        settings.apply_profile('tp4-mtp4')
        settings.apply_profile('tp4-dflash7')
        self.assertEqual((settings.backend, settings.drafts, settings.draft_selection,
                          settings.draft_selection_interval), ('dflash', 7, 'fixed', 512))
        self.assertFalse(settings.vision or settings.ram_kv)
        self.assertTrue(settings.greedy)
        objects = [dict(name='dflash2/config.json', kind='resource', encoding='raw-bytes-v1')]
        shapes = {'fc/weight': [2048, 10240],
                  'candidate_selector/hidden_projection/weight': [256, 2048],
                  'candidate_selector/predecessor_codebook': [248320, 256],
                  'candidate_selector/successor_codebook': [248320, 256]}
        shapes.update({f'fixture/{i}': [1] for i in range(77)})
        objects.extend(dict(name='dflash2/' + name, kind='tensor', shape=shape,
                            format='BF16', layout='contiguous-le-v1') for name, shape in shapes.items())

        def write(weights=QWEN4_W16, entries=objects):
            directory = json.dumps({'identity': {'model_id': 'qwen4-35b-a3b', 'weights_id': weights},
                                    'objects': entries}).encode()
            self.artifact.write_bytes(struct.pack('<8sQ', b'NINFER\0\3', len(directory)) + bytes(16) + directory)

        write()
        settings.validate()
        for policy in ('fixed', 'acceptance', 'throughput'):
            settings.draft_selection, settings.draft_selection_interval = policy, 256
            settings.qwen4_short_dense_attention = False
            settings.qwen4_df2_long_context = False
            settings.validate()
            command = settings.command()
            self.assertEqual(command[command.index('--draft-selection') + 1], policy)
            self.assertEqual(command[command.index('--draft-selection-interval') + 1], '256')
            self.assertIn('--qwen4-hcx-w16', command)
            self.assertIn('--greedy', command)
            self.assertIn('--lm-head-draft', command)
            self.assertFalse(any(flag.startswith(('--qwen4-mtp4-', '--qwen4-short-')) for flag in command))
        saved = Path(self.directory.name) / 'df2.json'
        settings.save(saved)
        settings.apply_profile('native')
        self.assertEqual((settings.backend, settings.drafts, settings.draft_selection), ('mtp', 4, 'fixed'))
        settings.load(saved)
        self.assertEqual(settings.draft_selection, 'throughput')
        for key, invalid in (('greedy', False), ('vision', True), ('ram_kv', True),
                             ('drafts', 4), ('tp', 2), ('draft_selection_interval', 0),
                             ('draft_selection', 'invalid'), ('presence_penalty', '1'),
                             ('frequency_penalty', '-1')):
            original = getattr(settings, key)
            setattr(settings, key, invalid)
            with self.subTest(key=key), self.assertRaises(ValueError):
                settings.validate()
            setattr(settings, key, original)
        write(entries=objects[:-1])
        with self.assertRaisesRegex(ValueError, 'BF16 companion'):
            settings.validate()
        write(entries=[obj | {'format': 'FP16'} if obj.get('kind') == 'tensor' else obj for obj in objects])
        with self.assertRaisesRegex(ValueError, 'BF16 companion'):
            settings.validate()
        write(weights=QWEN4_FC32)
        with self.assertRaisesRegex(ValueError, 'requires W16'):
            settings.validate()
        # The optional embedded companion must not force native MTP users onto DF2.
        write()
        settings.apply_profile('tp4-mtp4')
        for drafts in range(1, 6):
            settings.qwen4_profile, settings.drafts = 'native', drafts
            settings.validate()
            self.assertNotIn('--draft-selection', settings.command())

    def test_adaptive_selection_rejects_27b_and_plain_mtp(self):
        self.settings.draft_selection = 'throughput'
        with self.assertRaisesRegex(ValueError, 'Qwen4 DFlash2-7'):
            self.settings.validate()

    def test_qwen4_fp8_companion_and_eight_lane_profiles(self):
        settings, _ = default_settings(Path(sys.executable), '35b')
        settings.binary, settings.artifact = sys.executable, str(self.artifact)
        settings.context, settings.kv_capacity = 1048576, '1048576'
        settings.vision, settings.ram_kv, settings.presence_penalty = True, True, '1'

        def write_companion(full, bad_layout=False, missing_projection=False):
            objects = [dict(id='dflash2/config.json', kind='resource', encoding='raw-bytes-v1')]

            def tensor(name, shape, fp8=False):
                objects.append(dict(id='dflash2/' + name, kind='tensor', shape=shape,
                                    format='FP8_E4M3FN_ROW_BF16S' if fp8 else 'BF16',
                                    layout='volta-qpn-n32-k128-v1' if fp8 and not bad_layout else 'contiguous-le-v1'))

            tensor('fc/weight', [2048, 10240], full)
            tensor('hidden_norm/weight', [2048])
            tensor('norm/weight', [2048])
            tensor('candidate_selector/hidden_projection/weight', [256, 2048])
            for name in ('predecessor', 'successor'):
                tensor('candidate_selector/' + name + '_codebook', [248320, 256])
            for i in range(5):
                root = f'layers/{i}/'
                for key in ('input_layernorm', 'post_attention_layernorm'):
                    tensor(root + key + '/weight', [2048])
                for key in ('q', 'k'):
                    tensor(root + 'self_attn/' + key + '_norm/weight', [128])
                for key in ('q', 'k', 'v', 'o'):
                    tensor(root + 'self_attn/' + key + '_proj/weight', [2048 if key in ('q', 'o') else 256, 2048], True)
                for key in ('gate', 'up', 'down'):
                    tensor(root + 'mlp/' + key + '_proj/weight', [2048, 6144] if key == 'down' else [6144, 2048], full)
                for key in ('attention_conv', 'mlp_conv'):
                    tensor(root + key + '/base_kernel', [2, 2, 2048])
                    tensor(root + key + '/kernel_projection/weight', [512, 2048], full and not missing_projection)
            directory = json.dumps({'identity': {'model_id': 'qwen4-35b-a3b', 'weights_id': QWEN4_W16},
                                    'objects': objects}).encode()
            self.artifact.write_bytes(struct.pack('<8sQ', b'NINFER\0\3', len(directory)) + bytes(16) + directory)

        write_companion(True)
        for profile, selection, lanes in (('tp4-dflash7-c8', 'fixed', 8), ('tp4-adaptive-c8', 'throughput', 8),
                                          ('tp4-adaptive', 'throughput', 1), ('tp4-dflash7', 'fixed', 1)):
            with self.subTest(profile=profile):
                settings.apply_profile(profile)
                settings.validate()
                command = settings.command()
                self.assertEqual(settings.artifact, str(self.artifact))
                for key, value in (('--spec', 'dflash'), ('--draft-tokens', '7'), ('--draft-selection', selection),
                                   ('--draft-selection-interval', '512'), ('--max-concurrency', str(lanes)),
                                   ('--prefill-chunk', '2048' if lanes == 8 else '4096'),
                                   ('--max-context', '4096' if lanes == 8 else '262144'),
                                   ('--kv-capacity', '4096' if lanes == 8 else '262144')):
                    self.assertEqual(command[command.index(key) + 1], value)
                self.assertNotIn('--no-prefix-reuse', command)
                self.assertIn('--greedy', command)
                self.assertEqual('--qwen4-df2-row-prefill' in command, lanes == 8 or selection == 'fixed')
                self.assertEqual('--qwen4-short-dense-attention' in command, selection == 'fixed')
                self.assertFalse(any(arg.startswith('--qwen4-mtp4') for arg in command))
        settings.apply_profile('tp4-dflash7')
        self.assertTrue(settings.qwen4_df2_long_context)
        settings.qwen4_df2_long_context = False
        self.assertNotIn('--qwen4-df2-long-context', settings.command())
        settings.qwen4_df2_long_context = True
        settings.validate()
        self.assertIn('--qwen4-df2-long-context', settings.command())
        for name, value in (('max_concurrency', 8), ('draft_selection', 'throughput'), ('tp', 2),
                            ('fast_decode', False), ('vision', True), ('ram_kv', True)):
            with self.subTest(long_df2=name), patch.object(settings, name, value), self.assertRaises(ValueError):
                settings.validate()
        settings.apply_profile('tp4-adaptive')
        self.assertFalse(settings.qwen4_df2_long_context)
        self.assertNotIn('--qwen4-df2-long-context', settings.command())
        write_companion(False)
        settings.validate()
        for invalid in ({'bad_layout': True}, {'missing_projection': True}):
            write_companion(True, **invalid)
            with self.assertRaisesRegex(ValueError, 'companion'):
                settings.validate()
        write_companion(True)
        settings.apply_profile('tp4-adaptive-c8')
        for name, value in (('max_concurrency', 9), ('max_concurrency', 0), ('vision', True), ('ram_kv', True),
                            ('qwen4_short_dense_attention', True), ('chunk', 256), ('draft_selection_interval', 2**31)):
            with self.subTest(name=name), patch.object(settings, name, value), self.assertRaises(ValueError):
                settings.validate()
        settings.apply_profile('tp4-mtp4')
        settings.max_concurrency = 8
        settings.validate()
        self.assertNotIn('--qwen4-df2-row-prefill', settings.command())
        settings.apply_profile('tp2-mtp4')
        settings.max_concurrency = 2
        with self.assertRaisesRegex(ValueError, 'TP4 text'):
            settings.validate()

    def test_webui_df2_preset_uses_same_command_contract(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/v100'))
        self.addCleanup(sys.path.pop, 0)
        import ninfer_web as web
        defaults = web.DEFAULTS | qwen4_defaults(Path(self.directory.name))
        from types import SimpleNamespace
        app = SimpleNamespace(defaults={'35b': defaults})
        result = web.Handler.action(None, app, '/api/generate',
                                    {'model_profile': '35b', 'profile': 'tp4-dflash7'})
        settings = web.normalize(result['settings'], defaults)
        for key, value in qwen4_df2_configuration().items():
            self.assertEqual(settings[key], value)
        settings['draft_selection'], settings['draft_selection_interval'] = 'throughput', 256
        from tools.v100.launcher_command import build_command
        command = build_command(Path(self.directory.name), settings, self.artifact, {})
        self.assertEqual(command[command.index('--draft-selection') + 1], 'throughput')
        self.assertIn('--qwen4-hcx-w16', command)
        self.assertNotIn('--qwen4-mtp4-early-verify', command)
        for values in ({'draft_selection': 'unknown'}, {'draft_selection_interval': 0},
                       {'draft_selection_interval': '512'}, {'qwen4_df2_row_prefill': 'false'}, {'qwen4_df2_long_context': 'true'}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                web.normalize(settings | values, defaults)
        for profile in ('tp4-dflash7-c8', 'tp4-adaptive-c8', 'tp4-adaptive', 'tp4-mtp4'):
            result = web.Handler.action(None, app, '/api/generate',
                                        {'model_profile': '35b', 'profile': profile, 'settings': settings})
            settings = web.normalize(result['settings'], defaults)
            command = build_command(Path(self.directory.name), settings, self.artifact, {})
            self.assertEqual(settings['max_concurrency'], 8 if profile.endswith('-c8') else 1)
            self.assertEqual('--qwen4-df2-row-prefill' in command, profile.endswith('-c8'))
            self.assertEqual('--qwen4-short-dense-attention' in command, profile in ('tp4-mtp4', 'tp4-dflash7-c8'))
            self.assertEqual('throughput' in command, 'adaptive' in profile)
        with self.assertRaises(ValueError):
            web.normalize({'qwen4_df2_row_prefill': True}, web.DEFAULTS)

    def test_model_switch_keeps_settings_and_secrets_independent(self):
        preferences = Path(self.directory.name) / 'tui.json'
        # Old TUI preferences had no family key.
        preferences.write_text(json.dumps({'artifact': self.settings.artifact, 'context': 98304}))
        self.assertTrue(self.settings.load(preferences))
        self.settings.api_key = '27b secret'
        qwen4, profile = default_settings(Path(sys.executable), '35b')
        launcher = Launcher(self.settings, 'custom', preferences, {'35b': (qwen4, profile)})
        launcher.switch_model('35b')
        self.assertEqual(launcher.settings.context, 262144)
        self.assertEqual(launcher.settings.api_key, '')
        self.assertNotIn('pp', [key for key, _, _ in launcher.visible_fields])
        launcher.settings.context = 262144
        launcher.settings.api_key = '35b secret'
        launcher.switch_model('27b')
        self.assertEqual(launcher.settings.context, 98304)
        self.assertEqual(launcher.settings.api_key, '27b secret')
        self.assertIn('pp', [key for key, _, _ in launcher.visible_fields])
        launcher.switch_model('35b')
        self.assertEqual(launcher.settings.context, 262144)
        self.assertEqual(launcher.settings.api_key, '35b secret')
        qwen4_path = model_settings_path(preferences, '35b')
        self.assertEqual(json.loads(qwen4_path.read_text())['context'], 262144)
        self.assertNotIn('35b secret', qwen4_path.read_text())
        self.assertEqual(json.loads(preferences.read_text())['context'], 98304)
        self.assertNotIn('27b secret', preferences.read_text())

    def test_sampling_and_service_options(self):
        self.settings.api_key = 'local secret'
        self.settings.preserve_thinking = self.settings.cors = True
        self.settings.kv_capacity = 'auto'
        self.settings.temperature = '0.7'
        self.settings.seed = '18446744073709551615'
        self.settings.validate()
        command = self.settings.command()
        self.assertIn('--cors', command)
        self.assertIn('--preserve-thinking', command)
        self.assertEqual(command[command.index('--kv-capacity') + 1], 'auto')
        for name, value in (('seed', '18446744073709551616'), ('temperature', 'nan'),
                            ('top_p', '1.1'), ('top_k', '3.5')):
            before = getattr(self.settings, name)
            setattr(self.settings, name, value)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                self.settings.validate()
            setattr(self.settings, name, before)

    def test_pipeline_and_ram_kv_admission_and_restore(self):
        self.settings.pp, self.settings.tp = 2, 1
        self.settings.ram_kv = True
        self.settings.validate()
        command = self.settings.command()
        for option, value in (('--pp', '2'), ('--pipeline-chunks', '8'),
                              ('--ram-kv-window', 'auto'), ('--ram-kv-ratio', '1.7')):
            self.assertEqual(command[command.index(option) + 1], value)
        self.assertNotIn('--kv-capacity', command)
        self.settings.ram_window = 8192
        with self.assertRaisesRegex(ValueError, 'window'):
            self.settings.validate()
        self.settings.ram_window = 32768
        self.settings.vision = True
        with self.assertRaisesRegex(ValueError, 'PP2'):
            self.settings.validate()
        self.settings.apply_profile('quasar-mtp4')
        self.settings.artifact = str(self.artifact)
        self.settings.validate()
        self.assertEqual(self.settings.pp, 1)
        self.assertFalse(self.settings.ram_kv)
        self.assertNotIn('--pp', self.settings.command())
        self.settings.ram_kv = self.settings.adaptive_mtp = True
        self.settings.max_concurrency = 2
        self.settings.validate()
        self.assertIn('--mtp-adaptive', self.settings.command())

    def test_session_metrics_skip_historical_log_and_reset_on_start(self):
        path = Path(self.settings.log)
        path.write_text(json.dumps({'event': 'request_done', 'result': {
            'prompt_tokens': 99999, 'prefix_cache_hit_tokens': 0}}) + '\n')
        server = Server()
        self.addCleanup(server.close)
        script = 'import time; time.sleep(30)'
        with patch.object(self.settings, 'command', return_value=[sys.executable, '-c', script]):
            server.start(self.settings)
        records = [
            {'event': 'throughput', 'interval_seconds': 1.0,
             'speculative': {'drafted_tokens': 40, 'accepted_tokens': 30}},
            {'event': 'request_done', 'result': {'prompt_tokens': 1000,
                'prefix_cache_hit_tokens': 800, 'completion_tokens': 101},
             'timings_seconds': {'prefill': 0.5, 'decode': 2.0},
             'speculative': {'drafted_tokens': 120, 'accepted_tokens': 80}},
        ]
        with path.open('a') as stream:
            for record in records:
                stream.write(json.dumps(record) + '\n')
        server.poll(self.settings)
        launcher = Launcher(self.settings, 'custom')
        launcher.server = server
        display = '\n'.join(launcher.metrics_lines())
        for expected in ('75.0%', '80.0%', '400.0 tok/s', '50.0 tok/s', '66.7%', '1 requests'):
            self.assertIn(expected, display)
        self.assertEqual(server.stats.requests, 1)
        server.close()
        with patch.object(self.settings, 'command', return_value=[sys.executable, '-c', script]):
            server.start(self.settings)
        server.poll(self.settings)
        self.assertEqual(server.stats.requests, 0)

    def test_explicit_paths_and_cuda_mapping(self):
        self.settings.artifact = str(Path(self.directory.name) / 'model with spaces.ninfer')
        Path(self.settings.artifact).touch()
        self.settings.devices = '4,6'
        self.settings.validate()
        command = self.settings.command()
        self.assertEqual(command[1], self.settings.artifact)
        self.assertEqual(command[command.index('--devices') + 1], '4,6')
        self.settings.devices = '0,0'
        with self.assertRaisesRegex(ValueError, 'distinct'):
            self.settings.validate()

    def test_tp4_dflash_long_attention(self):
        self.settings.tp = 4
        self.settings.devices = '0,1,2,3'
        self.settings.backend = 'dflash'
        self.settings.long_attention = self.settings.fast_decode = True
        self.settings.validate()
        self.assertIn('--volta-long-attention', self.settings.command())

    def test_tp1_long_attention_is_unsupported(self):
        self.settings.tp = 1
        self.settings.devices = '0'
        self.settings.long_attention = True
        with self.assertRaises(ValueError):
            self.settings.validate()

    def test_dflash_tp2_experimental_profiles(self):
        self.settings.apply_profile('quasar-dflash7')
        self.settings.artifact = str(self.artifact)
        self.settings.long_attention = self.settings.fast_decode = True
        self.settings.validate()
        self.assertIn('--volta-long-attention', self.settings.command())
        self.assertIn('--volta-fast-decode', self.settings.command())

    def test_owned_child_stop_and_logs(self):
        external = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
        self.addCleanup(lambda: external.poll() is None and external.terminate())
        server = Server()
        self.addCleanup(server.close)
        script = "print('owned child ready', flush=True); import time; time.sleep(30)"
        with patch.object(self.settings, 'command', return_value=[sys.executable, '-u', '-c', script]):
            server.start(self.settings)
        child = server.process
        lines = []
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and 'owned child ready' not in lines:
            lines.extend(server.drain())
            time.sleep(0.01)
        self.assertIn('owned child ready', lines)
        server.close()
        self.assertIsNotNone(child.poll())
        self.assertIsNone(external.poll())
        external.terminate()
        external.wait(timeout=3)

    def test_interval_rates_do_not_use_request_average(self):
        server = Server()
        server.lines.put('throughput interval=1.000s prefill=1234.5tok/s decode=143.5tok/s')
        server.drain()
        self.assertEqual((server.prefill, server.decode), (1234.5, 143.5))
        server.lines.put('[req 1] done prefill=900.0tok/s decode=100.0tok/s')
        server.drain()
        self.assertEqual((server.prefill, server.decode), (1234.5, 143.5))

    def test_restart_waits_for_previous_child_to_exit(self):
        server = Server()
        self.addCleanup(server.close)
        with patch.object(self.settings, 'command', return_value=[sys.executable, '-c', 'import time; time.sleep(30)']):
            server.start(self.settings)
            first = server.process
            server.restart()
            deadline = time.monotonic() + 3
            while server.process is first and time.monotonic() < deadline:
                server.poll(self.settings)
                time.sleep(0.01)
            self.assertIsNotNone(first.poll())
            self.assertTrue(server.running)
            self.assertIsNot(server.process, first)
            self.assertFalse(server.restart_pending)

    def test_terminal_start_metrics_stop_and_saved_preferences(self):
        root = Path(self.directory.name)
        fake = root / 'fake-serve'
        records = [
            {'event': 'throughput', 'interval_seconds': 1.0,
             'speculative': {'drafted_tokens': 40, 'accepted_tokens': 30}},
            {'event': 'request_done', 'result': {'prompt_tokens': 1000,
                'prefix_cache_hit_tokens': 800, 'completion_tokens': 101},
             'timings_seconds': {'prefill': 0.5, 'decode': 2.0},
             'speculative': {'drafted_tokens': 120, 'accepted_tokens': 80}},
        ]
        fake.write_text(f'#!{sys.executable}\n'
            'import sys, pathlib, time\n'
            'log = pathlib.Path(sys.argv[sys.argv.index("--request-log-jsonl") + 1])\n'
            'print("listening on http://127.0.0.1", flush=True)\n'
            f'with log.open("a") as stream: stream.write({repr("".join(json.dumps(r) + chr(10) for r in records))})\n'
            'time.sleep(15)\n')
        fake.chmod(0o700)
        self.settings.binary = str(fake)
        preferences = root / 'tui.json'
        self.settings.save(preferences)
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack('HHHH', 30, 140, 0, 0))
        env = dict(os.environ, TERM='xterm-256color')
        process = subprocess.Popen([sys.executable, '-m', 'tools.v100.ninfer_tui',
                                    '--settings', str(preferences)],
                                   cwd=Path(__file__).resolve().parents[1], env=env,
                                   stdin=slave, stdout=slave, stderr=slave)
        os.close(slave)
        def cleanup():
            if process.poll() is None:
                os.write(master, b'q')
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
        self.addCleanup(cleanup)
        captured = bytearray()
        def expect(text):
            deadline = time.monotonic() + 5
            while text not in captured and time.monotonic() < deadline:
                if select.select([master], [], [], 0.1)[0]:
                    try:
                        captured.extend(os.read(master, 65536))
                    except OSError:
                        break
            self.assertIn(text, captured, captured.decode(errors='replace'))
        expect(b'NInfer V100')
        os.write(master, b'fj\n')
        expect('推荐 · TP4 固定 DF2-7'.encode())
        os.write(master, b'f\n')
        expect(b'Profile: custom')
        os.write(master, b's')
        expect(b'listening on http')
        os.write(master, b'fj\n')
        os.write(master, b'v')
        expect(b'Last prefix cache: 80.0%')
        expect(b'Decode: 50.0 tok/s')
        expect(b'Live draft acceptance: 75.0%')
        os.write(master, b'x')
        os.write(master, b's')
        expect(b'EXIT')
        os.write(master, b'q')
        self.assertEqual(process.wait(timeout=3), 0)
        restored = Settings(binary='', artifact='')
        restored.load(preferences)
        self.assertEqual(restored.binary, str(fake))


if __name__ == '__main__':
    unittest.main()
