"""Shared argument construction for the graphical launchers."""

import os
import shlex
from pathlib import Path

if __package__:
    from .launcher_sampling import SAMPLING_LIMITS
else:
    from launcher_sampling import SAMPLING_LIMITS

ESP_VECTORS = Path(__file__).resolve().with_name('esp') / 'quasar-v3.f32'


def esp_arguments(percent: int) -> list[str]:
    if not percent:
        return []
    return ['--esp-vectors', str(ESP_VECTORS), '--esp-strength', format(percent / 100, '.2g')]


def validate_esp(percent: int, tp: int, pp: int, concurrency: int, backend: str,
                 *, vision: bool, ram_kv: bool, fast_decode: bool, long_attention: bool) -> None:
    if not 0 <= percent <= 100:
        raise ValueError('ESP strength must be 0–100%')
    if not percent:
        return
    if tp not in (2, 4) or (pp, concurrency) != (1, 1) or backend not in ('none', 'mtp') or (
            vision or ram_kv or fast_decode or long_attention):
        raise ValueError('ESP requires QUASAR v3 TP2 or TP4 / PP1, one text request, None or MTP, '
                         'full GPU KV and standard attention/decode')
    if not ESP_VECTORS.is_file():
        raise ValueError(f'ESP calibration file is missing: {ESP_VECTORS}')


def local_path(repo: Path, value: str) -> Path:
    path = Path(value.strip()).expanduser()
    return path if path.is_absolute() else repo / path


def runtime_environment(repo: Path, binary: Path) -> dict[str, str]:
    environment = os.environ.copy()
    libraries = [repo / 'build/_deps/install/lib', Path('/usr/local/cuda-12.8/lib64')]
    cache = binary.parent.parent / 'CMakeCache.txt'
    if cache.is_file():
        for line in cache.read_text(encoding='utf-8').splitlines():
            if line.startswith('CMAKE_PREFIX_PATH:'):
                libraries.extend(Path(prefix) / 'lib' for prefix in line.split('=', 1)[1].split(';') if prefix)
                break
    parts = list(dict.fromkeys(str(path) for path in libraries if path.is_dir()))
    if environment.get('LD_LIBRARY_PATH'):
        parts.append(environment['LD_LIBRARY_PATH'])
    environment['LD_LIBRARY_PATH'] = ':'.join(parts)
    return environment


def build_command(repo: Path, settings: dict, request_log: Path, secrets: dict) -> list[str]:
    value = settings.__getitem__
    command = [str(local_path(repo, value('binary'))), str(local_path(repo, value('artifact'))),
               '--request-log-jsonl', str(request_log), '--log-stats-interval-ms', '1000']

    def option(flag, item):
        command.extend((flag, str(item)))

    for key, flag in (('host', '--host'), ('port', '--port'), ('tp', '--tp'),
                      ('devices', '--devices'), ('max_context', '--max-context'),
                      ('kv_dtype', '--kv-dtype'), ('prefill_chunk', '--prefill-chunk'),
                      ('max_concurrency', '--max-concurrency'), ('default_max_tokens', '--default-max-tokens'),
                      ('prefix_cache_tokens', '--prefix-cache-tokens')):
        option(flag, str(value(key)).strip())
    if str(value('pp')) != '1':
        option('--pp', value('pp'))
        option('--pipeline-chunks', value('pipeline_chunks'))
    if value('ram_kv'):
        option('--ram-kv-window', value('ram_window') or 'auto')
        option('--ram-kv-ratio', value('ram_ratio').strip())
        option('--ram-kv-budget-bytes', value('ram_budget').strip())
    elif value('kv_capacity').strip():
        option('--kv-capacity', value('kv_capacity').strip())
    spec = value('spec')
    if spec != 'none':
        option('--spec', spec)
        option('--draft-tokens', value('draft_tokens'))
        if spec == 'mtp' and value('adaptive_mtp'):
            command.append('--mtp-adaptive')
        if value('lm_head_draft'):
            command.append('--lm-head-draft')
    if value('vision'):
        command.append('--vision')
        option('--vision-device', value('vision_device'))
        option('--vision-max-tokens', value('vision_max_tokens'))
        if value('vision_device') == 'cpu':
            option('--pending-timeout-ms', 600000)
    if value('vision_api_base_url').strip():
        option('--vision-api-base-url', value('vision_api_base_url').strip())
        option('--vision-api-model', value('vision_api_model').strip())
        if secrets.get('vision_api_key'):
            option('--vision-api-key', secrets['vision_api_key'])
    if secrets.get('api_key'):
        option('--api-key', secrets['api_key'])
    if value('thinking_budget'):
        option('--thinking-budget', value('thinking_budget'))
    command.extend(esp_arguments(value('esp_strength_percent')))
    for enabled, flag in ((not value('cuda_graph'), '--no-cuda-graph'),
                          (not value('prefix_reuse'), '--no-prefix-reuse'),
                          (value('volta_long_attention'), '--volta-long-attention'),
                          (value('volta_fast_decode'), '--volta-fast-decode'),
                          (value('no_thinking'), '--no-thinking'),
                          (value('preserve_thinking'), '--preserve-thinking'),
                          (value('greedy'), '--greedy'), (value('cors'), '--cors')):
        if enabled:
            command.append(flag)
    for key in SAMPLING_LIMITS:
        if value(key).strip():
            option('--' + key.replace('_', '-'), value(key).strip())
    return command


def display_command(command: list[str], *, portable: bool = False) -> str:
    redacted = list(command)
    if portable and '--request-log-jsonl' in redacted:
        index = redacted.index('--request-log-jsonl')
        del redacted[index:index + 2]
    for flag in ('--api-key', '--vision-api-key'):
        if flag in redacted:
            redacted[redacted.index(flag) + 1] = '<API_KEY>'
    return shlex.join(redacted)
