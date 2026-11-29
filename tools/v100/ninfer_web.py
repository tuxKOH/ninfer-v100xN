#!/usr/bin/env python3
"""Local browser control panel for the owned ninfer-serve process."""

import argparse
from collections import deque
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import threading
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener

from gui_cache import CacheMonitor
from launcher_command import build_command, display_command, local_path, runtime_environment, validate_esp
from launcher_configs import ConfigurationLibrary, HARDWARE_PROFILES, hardware_configuration
from launcher_model import ModelControl
from launcher_resources import (DEFAULT_RAM_RATIO, LoadStage, MemoryOptions, estimate_memory,
                                query_gpu_memory, ram_kv_cap)
from launcher_sampling import SAMPLING_LIMITS, validate_sampling

ASSETS = Path(__file__).with_name('web')
DEFAULTS = {
    'binary': '', 'artifact': '', 'host': '127.0.0.1', 'port': 6200,
    'tp': '2', 'pp': '1', 'devices': '0,1', 'pipeline_chunks': 8,
    'max_context': 180000, 'kv_capacity': '', 'kv_dtype': 'int8', 'prefill_chunk': 2560,
    'spec': 'mtp', 'draft_tokens': 4, 'adaptive_mtp': False, 'lm_head_draft': True,
    'cuda_graph': True, 'prefix_reuse': True, 'prefix_cache_tokens': 384000,
    'vision': False, 'vision_device': 'gpu', 'vision_max_tokens': 1024,
    'vision_api_base_url': '', 'vision_api_model': '', 'default_max_tokens': 65536,
    'max_concurrency': 1, 'no_thinking': False, 'thinking_budget': 0,
    'preserve_thinking': False, 'greedy': False, 'cors': False,
    'volta_long_attention': False, 'volta_fast_decode': False, 'ram_kv': False,
    'esp_strength_percent': 0,
    'ram_window': 0, 'ram_ratio': DEFAULT_RAM_RATIO, 'ram_budget': '32000000000',
    **dict.fromkeys(SAMPLING_LIMITS, ''),
}
CHOICES = {'tp': ('1', '2', '4'), 'pp': ('1', '2'), 'kv_dtype': ('int8', 'bf16'),
           'spec': ('none', 'mtp', 'dflash'), 'vision_device': ('gpu', 'cpu')}
LIMITS = {'port': (1, 65535), 'max_context': (128, 262144), 'max_concurrency': (1, 8),
          'prefill_chunk': (128, 1048576), 'pipeline_chunks': (1, 8), 'draft_tokens': (0, 15),
          'vision_max_tokens': (1, 32768), 'default_max_tokens': (1, 1048576),
          'prefix_cache_tokens': (0, 100000000), 'thinking_budget': (0, 2147483647),
          'esp_strength_percent': (0, 100),
          'ram_window': (0, 262144)}


def normalize(settings: dict, defaults: dict) -> dict:
    if not isinstance(settings, dict) or settings.keys() - DEFAULTS.keys():
        raise ValueError('配置格式无效')
    result = defaults | settings
    for key, default in DEFAULTS.items():
        value = result[key]
        if type(value) is not type(default):
            raise ValueError(f'参数类型无效：{key}')
        if key in CHOICES and value not in CHOICES[key]:
            raise ValueError(f'选项无效：{key}')
        if key in LIMITS and not LIMITS[key][0] <= value <= LIMITS[key][1]:
            raise ValueError(f'参数超出范围：{key}')
    for key in SAMPLING_LIMITS:
        validate_sampling(key, result[key])
    return result


def validate(repo: Path, values: dict) -> None:
    binary = local_path(repo, values['binary'])
    artifact = local_path(repo, values['artifact'])
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError(f'找不到可执行 ninfer-serve：{binary}')
    if not artifact.is_file() or artifact.suffix != '.ninfer':
        raise ValueError(f'找不到模型文件：{artifact}')
    tp, pp = int(values['tp']), int(values['pp'])
    devices = [item.strip() for item in values['devices'].split(',')]
    if len(devices) != tp * pp or not all(x.isdecimal() for x in devices) or len(set(map(int, devices))) != len(devices):
        raise ValueError(f'需要 {tp * pp} 个不同的 CUDA 设备 ID')
    service_origin(values)
    if values['prefill_chunk'] % 128:
        raise ValueError('Prefill chunk 须为 128 的正整数倍')
    spec = values['spec']
    if (spec == 'mtp' and not 1 <= values['draft_tokens'] <= 5 or
            spec == 'dflash' and not 1 <= values['draft_tokens'] <= 7):
        raise ValueError('27B MTP 草稿数须为 1–5，DFlash 须为 1–7')
    if pp == 2 and (tp != 1 or values['max_concurrency'] != 1 or values['vision'] or
                    spec == 'dflash' or values['volta_long_attention'] or values['volta_fast_decode']):
        raise ValueError('PP2 需要 TP1、并发 1、纯文本 None/MTP，并关闭数值实验')
    if spec == 'dflash' and values['vision']:
        raise ValueError('DFlash 与内置视觉互斥')
    if spec == 'dflash' and tp == 4 and values['max_concurrency'] != 1:
        raise ValueError('QUASAR TP4 DFlash 要求并发 1')
    if values['vision'] and ((tp == 1 and values['vision_device'] != 'cpu') or artifact.name in
                            ('qwen3_8_27b_q4_k_m.ninfer', 'qwen3_8_27b_fp8.ninfer')):
        raise ValueError('内置视觉需要支持视觉的模型，单卡 QUASAR 需选择 CPU 视觉')
    if values['volta_long_attention'] and (tp not in (2, 4) or values['kv_dtype'] != 'int8'):
        raise ValueError('长注意力需要 TP2/TP4 和完整 INT8 KV')
    if artifact.name == 'qwen3_8_27b_fp8.ninfer' and tp != 4:
        raise ValueError('原生 FP8 模型需要 TP4')
    endpoint = values['vision_api_base_url'].strip()
    validate_esp(values['esp_strength_percent'], tp, pp, values['max_concurrency'], spec,
                 vision=values['vision'] or bool(endpoint), ram_kv=values['ram_kv'],
                 fast_decode=values['volta_fast_decode'], long_attention=values['volta_long_attention'])
    if bool(endpoint) != bool(values['vision_api_model'].strip()) or (endpoint and values['vision']):
        raise ValueError('外置视觉需要 API 基地址和模型名，并与内置视觉互斥')
    capacity = values['kv_capacity'].strip()
    if values['ram_kv']:
        if (tp > 2 or (values['max_concurrency'] > 1 and (tp, pp) != (2, 1)) or
                (values['vision'] and values['vision_device'] != 'cpu') or
                spec == 'dflash' or values['volta_long_attention']):
            raise ValueError('RAM-KV 需要 None/MTP，视觉仅支持 CPU，多并发要求 TP2 PP1')
        chunk = values['prefill_chunk'] * (values['pipeline_chunks'] if pp == 2 else 1)
        ram_kv_cap(values['max_context'], chunk, values['ram_window'], values['ram_ratio'])
        budget = values['ram_budget'].strip()
        if not budget.isdecimal() or not 0 < int(budget) < 2**64:
            raise ValueError('RAM archive 预算须为正整数')
    elif capacity and capacity != 'auto' and (not capacity.isdecimal() or int(capacity) < values['max_context']):
        raise ValueError('KV 容量须留空、填 auto，或填写不小于上下文的整数')


def service_origin(settings: dict) -> str:
    host = settings['host'].strip()
    if not host or any(char.isspace() or char in '/?#@' for char in host):
        raise ValueError('监听地址无效')
    host = {'0.0.0.0': '127.0.0.1', '::': '[::1]'}.get(host, host)
    if ':' in host and not host.startswith('['):
        host = '[' + host + ']'
    origin = f"http://{host}:{settings['port']}"
    if urlsplit(origin).port != settings['port']:
        raise ValueError('监听地址无效')
    return origin


class Launcher:
    def __init__(self, repo: Path, library: Path, binary: str, artifact: str):
        self.repo = repo
        self.defaults = DEFAULTS.copy()
        self.defaults['binary'] = binary or str(next(
            (candidate for candidate in (repo / folder / 'apps/ninfer-serve' for folder in
             ('build-v100', 'build-v100-tp4', 'build-release', 'build')) if candidate.is_file()),
            repo / 'build-v100/apps/ninfer-serve'))
        model_paths = (repo / 'models/quasar-v3/qwen3_8_27b_nvfp4.ninfer',
                       Path('/Models/ninfer-V100X2/quasar-v3/qwen3_8_27b_nvfp4.ninfer'))
        self.defaults['artifact'] = artifact or str(next((p for p in model_paths if p.is_file()), model_paths[0]))
        self.library = ConfigurationLibrary(library)
        self.library.initialize(Path(__file__).with_name('configs') / 'defaults.json')
        self.directory = tempfile.TemporaryDirectory(prefix='ninfer-web-')
        self.lock = threading.Lock()
        self.operations = threading.Lock()
        self.process = None
        self.control = None
        self.logs = deque(maxlen=5000)
        self.stage = LoadStage()
        self.monitor = CacheMonitor(Path(self.directory.name) / 'requests-0.jsonl')
        self.starts = 0
        self.origin = ''
        self.running_settings = None
        self.running_keys = {}
        self.last_error = ''
        self.token = secrets.token_urlsafe(32)

    def read_output(self, process):
        for line in process.stdout:
            with self.lock:
                if self.process is process:
                    self.logs.append(line)
                    self.stage.feed(line)
        code = process.wait()
        with self.lock:
            if self.process is process:
                self.logs.append(f'服务退出，状态码 {code}\n')
                self.process = self.control = None
                self.running_settings = None
                self.running_keys = {}
                if code != 0:
                    self.last_error = f'服务异常退出，状态码 {code}，详情见日志'

    def start(self, settings, keys):
        if self.process is not None:
            raise ValueError('服务已启动')
        origin = service_origin(settings)
        self.starts += 1
        monitor = CacheMonitor(Path(self.directory.name) / f'requests-{self.starts}.jsonl')
        command = build_command(self.repo, settings, monitor.path, keys)
        env = runtime_environment(self.repo, Path(command[0]))
        process = subprocess.Popen(command, cwd=self.repo, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        self.monitor = monitor
        self.process = process
        self.origin = origin
        self.running_settings = settings.copy()
        self.running_keys = keys.copy()
        self.stage = LoadStage()
        self.stage.label, self.stage.percent = '初始化进程', None
        self.logs.clear()
        self.logs.append('$ ' + display_command(command) + '\n')
        self.last_error = ''
        self.control = ModelControl(self.origin, keys.get('api_key', ''))
        threading.Thread(target=self.read_output, args=(process,), daemon=True).start()

    def stop(self):
        with self.lock:
            process = self.process
            self.process = self.control = None
            self.running_settings = None
            self.running_keys = {}
            self.last_error = ''
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            with self.lock:
                self.logs.append(f'服务已停止，状态码 {process.returncode}\n')

    def status(self):
        with self.lock:
            self.monitor.poll()
            model = self.control
            if model and self.stage.ready:
                model.poll()
            cache = {key: value for key, value in vars(self.monitor).items() if key != 'path'}
            return {'running': self.process is not None, 'ready': self.stage.ready,
                    'label': self.stage.label, 'progress': self.stage.percent,
                    'origin': self.origin, 'log': ''.join(self.logs),
                    'cache': cache, 'model': model.state if model else 'unknown',
                    'model_label': model.label if model else '',
                    'model_busy': model.busy if model else False,
                    'model_progress': [model.done, model.total] if model else [0, 0],
                    'active': model.active_requests if model else 0,
                    'error': model.error if model and model.error else self.last_error}

    def memory(self, settings):
        value = settings.__getitem__
        wave = value('prefill_chunk') * (value('pipeline_chunks') if value('pp') == '2' else 1)
        cap = ram_kv_cap(value('max_context'), wave, value('ram_window'), value('ram_ratio')) if value('ram_kv') else 0
        options = MemoryOptions(
            context=value('max_context'), capacity=value('kv_capacity'), chunk=value('prefill_chunk'),
            tp=int(value('tp')), pp=int(value('pp')), backend=value('spec'), drafts=value('draft_tokens'),
            kv_dtype=value('kv_dtype'), optimized=value('lm_head_draft'), vision=value('vision'),
            vision_device=value('vision_device'), vision_tokens=value('vision_max_tokens'),
            graphs=value('cuda_graph'), adaptive_mtp=value('adaptive_mtp'),
            concurrency=value('max_concurrency'),
            ram_window=cap,
            volta_long_attention=value('volta_long_attention'), volta_fast_decode=value('volta_fast_decode'))
        artifact = local_path(self.repo, value('artifact'))
        estimates = estimate_memory(artifact, options) if artifact.is_file() else []
        gpu_error = ''
        try:
            gpus = {gpu: asdict(memory) for gpu, memory in query_gpu_memory().items()}
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            gpus, gpu_error = {}, str(error)
        return {'estimated': [asdict(estimate) | {'low': estimate.low, 'high': estimate.high}
                              for estimate in estimates], 'gpus': gpus, 'gpu_error': gpu_error,
                'ram_kv_cap': cap}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def respond(self, code, content, mime):
        self.send_response(code)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(content)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(content)

    def json(self, value, code=200):
        self.respond(code, json.dumps(value, ensure_ascii=False).encode(), 'application/json; charset=utf-8')

    def admit(self):
        return self.headers.get('Host') in self.server.web_hosts

    def do_GET(self):
        if not self.admit():
            self.json({'error': 'Invalid host'}, 403)
            return
        path = urlsplit(self.path).path
        files = {'/': ('index.html', 'text/html'), '/style.css': ('style.css', 'text/css'),
                 '/app.js': ('app.js', 'text/javascript')}
        if path in files:
            name, mime = files[path]
            self.respond(200, (ASSETS / name).read_bytes(), mime + '; charset=utf-8')
        elif path == '/api/bootstrap':
            app = self.server.launcher
            try:
                profiles = app.library.entries()
                with app.lock:
                    active = app.running_settings
                self.json({'token': app.token, 'defaults': app.defaults, 'profiles': profiles,
                           'hardware_profiles': {key: profile[0] for key, profile in HARDWARE_PROFILES.items()},
                           'active': active, 'workspace': str(app.repo)})
            except (OSError, ValueError) as error:
                self.json({'error': str(error)}, 400)
        elif path == '/api/status':
            self.json(self.server.launcher.status())
        else:
            self.json({'error': '找不到页面'}, 404)

    def do_POST(self):
        app = self.server.launcher
        if (not self.admit() or self.headers.get('Origin') not in (None, 'http://' + self.headers['Host']) or
                self.headers.get('X-NInfer-Token') != app.token):
            self.json({'error': 'Invalid launcher session'}, 403)
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 1024 * 1024:
                raise ValueError('请求大小无效')
            body = json.loads(self.rfile.read(length))
            path = urlsplit(self.path).path
            if not isinstance(body, dict):
                raise ValueError('请求格式无效')
            self.json(self.action(app, path, body))
        except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as error:
            self.json({'error': str(error)}, 400)

    def action(self, app, path, body):
        if path == '/api/stop':
            with app.operations:
                app.stop()
            return {}
        settings = normalize(body.get('settings', {}), app.defaults)
        keys = {key: body.get(key, '') for key in ('api_key', 'vision_api_key')}
        if any(type(key) is not str for key in keys.values()):
            raise ValueError('密钥格式无效')
        if path in ('/api/start', '/api/restart'):
            with app.operations:
                if path == '/api/restart':
                    with app.lock:
                        if app.running_settings is None:
                            raise ValueError('服务尚未启动')
                        settings, keys = app.running_settings, app.running_keys
                validate(app.repo, settings)
                if path == '/api/restart':
                    app.stop()
                with app.lock:
                    app.start(settings, keys)
        elif path == '/api/command':
            command = build_command(app.repo, settings, app.monitor.path, keys)
            return {'command': display_command(command, portable=True)}
        elif path == '/api/generate':
            values, note = hardware_configuration(body['profile'], app.defaults['artifact'])
            return {'settings': settings | values, 'note': note}
        elif path == '/api/memory':
            return app.memory(settings)
        elif path == '/api/model':
            with app.lock:
                if not app.stage.ready or app.control is None or not app.control.action(body['action']):
                    raise ValueError('当前模型状态无法执行此操作')
        elif path == '/api/health':
            url = service_origin(settings) + '/health'
            with build_opener(ProxyHandler({})).open(url, timeout=2) as response:
                return {'status': response.status}
        elif path == '/api/profile':
            action, name = body['action'], body['name']
            if not isinstance(name, str):
                raise ValueError('配置名称须为字符串')
            name = name.strip()
            if not name:
                raise ValueError('配置名称不能为空')
            with app.lock:
                if action == 'save':
                    app.library.save(name, settings)
                elif action == 'delete':
                    app.library.delete(name)
                else:
                    raise ValueError('未知配置操作')
                return {'profiles': app.library.entries()}
        elif path == '/api/browse':
            if not isinstance(body.get('path'), str) or body['kind'] not in ('artifact', 'binary'):
                raise ValueError('文件选择参数无效')
            base = local_path(app.repo, body.get('path', ''))
            if not base.is_dir():
                base = base.parent
            kind = body['kind']
            files = [entry.name for entry in base.iterdir() if entry.is_dir() or
                     (kind == 'artifact' and entry.suffix == '.ninfer') or
                     (kind == 'binary' and entry.is_file() and os.access(entry, os.X_OK))]
            return {'directory': str(base), 'parent': str(base.parent),
                    'entries': [{'name': name, 'directory': (base / name).is_dir()}
                                for name in sorted(files, key=str.casefold)]}
        else:
            raise ValueError('未知操作')
        return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--port', type=int, default=6201)
    parser.add_argument('--binary', default='')
    parser.add_argument('--artifact', default='')
    config = Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config')
    parser.add_argument('--profiles', type=Path, default=config / 'NInfer/V100X2Server.profiles.json')
    args = parser.parse_args()
    app = Launcher(args.repo.resolve(), args.profiles, args.binary, args.artifact)
    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        server.web_hosts = {f'127.0.0.1:{server.server_port}', f'localhost:{server.server_port}'}
        server.launcher = app
        print(f'http://127.0.0.1:{server.server_port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            app.stop()
            app.directory.cleanup()


if __name__ == '__main__':
    main()
