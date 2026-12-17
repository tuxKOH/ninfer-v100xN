"""Named local launcher configurations and portable single-configuration files."""

from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

PRIVATE_FIELDS = {'api_key', 'vision_api_key'}
CONTEXT_256K = 262144
HARDWARE_PROFILES = {
    'v100-32': ('1 × 32 GB', 1, 1, 'cpu', 0),
    'v100-16': ('1 × 16 GB', 1, 1, 'cpu', 9216),
    'v100-16x2': ('2 × 16 GB', 2, 1, 'cpu', 0),
    'v100-16x2-c2': ('2 × 16 GB · C2 / KVMem', 2, 2, 'cpu', 100032),
    'v100-16-32': ('16 + 32 GB', 2, 1, 'cpu', 0),
    'v100-16-32-c2': ('16 + 32 GB · C2 / KVMem', 2, 2, 'cpu', 100032),
    'v100-32x2': ('2 × 32 GB', 2, 1, 'gpu', 0),
    'v100-32x2-c2': ('2 × 32 GB · C2', 2, 2, 'gpu', 0),
    'v100-x4': ('4 × V100', 4, 1, 'gpu', 0),
    'v100-x4-c4': ('4 × V100 · C4', 4, 4, 'gpu', 0),
}


def hardware_configuration(profile: str, artifact: str) -> tuple[dict, str]:
    if profile not in HARDWARE_PROFILES:
        raise ValueError('未知的 V100 硬件配置')
    _, tp, concurrency, vision_device, window = HARDWARE_PROFILES[profile]
    long_attention = tp > 1 and not window
    automatic_capacity = tp == 4 and concurrency == 4
    chunk = 512 if automatic_capacity else 1024
    capacity = ''
    if automatic_capacity:
        capacity = 'auto'
    elif not window and concurrency > 1:
        capacity = str(CONTEXT_256K * concurrency)
    values = {
        'artifact': artifact,
        'tp': str(tp), 'pp': '1', 'pipeline_chunks': 8,
        'devices': ','.join(map(str, range(tp))),
        'max_context': CONTEXT_256K, 'max_concurrency': concurrency,
        'kv_capacity': capacity, 'kv_dtype': 'int8',
        'prefill_chunk': chunk, 'spec': 'mtp', 'draft_tokens': 4,
        'draft_selection': 'fixed', 'draft_selection_interval': 512,
        'adaptive_mtp': False, 'lm_head_draft': True, 'cuda_graph': True,
        'volta_fast_decode': True, 'volta_long_attention': long_attention,
        'esp_strength_percent': 0,
        'vision': True, 'vision_device': vision_device, 'vision_max_tokens': 1024,
        'vision_api_base_url': '', 'vision_api_model': '',
        'ram_kv': bool(window), 'ram_window': window, 'ram_ratio': '1.7',
        'ram_budget': '32000000000',
        'prefix_reuse': not window, 'prefix_cache_tokens': 0 if window else 384000,
    }
    if window:
        dense_media = chunk + 8192 - values['draft_tokens']
        note = (f'文本每路 262,144，图片请求总上下文 {dense_media:,}。'
                'KVMem 使用近似检索，长注意力关闭。')
    elif tp == 1:
        note = '文本与图片共用 262,144 上下文。单卡使用标准注意力和 Fast Decode。'
    elif automatic_capacity:
        note = '最多 4 路，单路上限 262,144。共享显存 KV 池按可用显存分配。'
    else:
        note = f'每路 262,144，上下文共享池 {CONTEXT_256K * concurrency:,}。'
    return values, note


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                            prefix=path.name + '.', delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.write('\n')
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


class ConfigurationLibrary:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def _update(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(self.path.suffix + '.lock').open('a') as file:
            fcntl.flock(file, fcntl.LOCK_EX)
            yield

    def initialize(self, defaults: Path) -> None:
        with self._update():
            if not self.path.exists():
                profiles = ConfigurationLibrary(defaults).entries()
                write_json(self.path, {'version': 1, 'profiles': profiles})

    def entries(self) -> dict:
        if not self.path.exists():
            return {}
        data = json.loads(self.path.read_text(encoding='utf-8'))
        if not isinstance(data, dict) or data.get('version') != 1 or not isinstance(data.get('profiles'), dict):
            raise ValueError('配置库格式无效')
        return data['profiles']

    def save(self, name: str, values: dict) -> None:
        name = name.strip()
        if not name:
            raise ValueError('配置名称不能为空')
        with self._update():
            profiles = self.entries()
            profiles[name] = {key: value for key, value in values.items() if key not in PRIVATE_FIELDS}
            write_json(self.path, {'version': 1, 'profiles': profiles})

    def delete(self, name: str) -> None:
        with self._update():
            profiles = self.entries()
            del profiles[name]
            write_json(self.path, {'version': 1, 'profiles': profiles})

    @staticmethod
    def export(path: Path, name: str, values: dict) -> None:
        write_json(path, {'format': 'ninfer-launcher-config', 'version': 1, 'name': name,
                          'settings': {key: value for key, value in values.items() if key not in PRIVATE_FIELDS}})

    @staticmethod
    def read_export(path: Path) -> tuple[str, dict]:
        data = json.loads(path.read_text(encoding='utf-8'))
        if (not isinstance(data, dict) or data.get('format') != 'ninfer-launcher-config' or
                data.get('version') != 1 or not isinstance(data.get('name'), str) or
                not data['name'].strip() or not isinstance(data.get('settings'), dict)):
            raise ValueError('请选择 NInfer 配置 JSON 文件')
        values = {key: value for key, value in data['settings'].items() if key not in PRIVATE_FIELDS}
        return data['name'].strip(), values
