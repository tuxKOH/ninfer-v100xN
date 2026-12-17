const byId = id => document.getElementById(id);
const button = (id, action) => byId(id).addEventListener('click', action);
const fields = new Map();
const form = byId('settings');
const profileMenu = byId('profiles');
let token;
let defaults;
let profiles;
let workspace;
let modelProfile;
let allDefaults;
let allProfiles;
let hardwareProfiles;
let df2Profiles;
let qwen4Presets = {'native': '原生 MTP4', 'tp2-mtp4': '实验 TP2 W16 / MTP4', 'tp4-mtp4': '实验 TP4 / MTP4'};
const qwen4ProfileIds = Object.keys(qwen4Presets);
const drafts = new Map();
let running = false;
let busy = true;
let pickerKind;
let telemetry;
let refreshTimer;
let refreshVersion = 0;

const groups = {
  engine: [
    ['模型与设备', [
      ['binary', 'ninfer-serve', 'path'], ['artifact', '模型文件', 'path'],
      ['tp', '张量并行', ['2', '1', '4']], ['pp', '流水线并行', ['1', '2']],
      ['devices', 'CUDA 设备 ID'], ['pipeline_chunks', 'Prefill 流水线块数', [1, 8]],
      ['max_context', '每请求最大上下文', [128, 262144]], ['prefill_chunk', 'Prefill chunk', [128, 1048576]],
      ['max_concurrency', '最大并发', [1, 8]], ['kv_dtype', 'KV 精度', ['int8', 'bf16']],
      ['cuda_graph', 'CUDA Graph', 'check']
    ]],
    ['推测解码', [
      ['spec', '后端', ['mtp', 'none', 'dflash']], ['draft_tokens', '最大草稿数', [0, 15]],
      ['adaptive_mtp', '动态 MTP 草稿', 'check'], ['lm_head_draft', '优化草稿头', 'check']
    ], '动态 MTP 按各路接受率调整草稿数，可能改变浮点舍入和输出。'],
    ['前缀缓存', [
      ['prefix_reuse', '复用前缀', 'check'], ['prefix_cache_tokens', '主机历史分枝预算（tokens）', [0, 100000000]]
    ]],
    ['API', [
      ['host', '监听地址'], ['port', '端口', [1, 65535]], ['api_key', 'API 密钥', 'password'],
      ['cors', '允许 CORS', 'check']
    ]]
  ],
  generation: [
    ['输出', [
      ['default_max_tokens', '默认最大输出', [1, 1048576]], ['thinking_budget', '思考 token 上限（0 为不限）', [0, 2147483647]],
      ['no_thinking', '默认关闭思考', 'check'], ['preserve_thinking', '保留思考', 'check'],
      ['greedy', '强制 Greedy', 'check']
    ]],
    ['采样', [
      ['temperature', 'Temperature'], ['top_p', 'Top P'], ['top_k', 'Top K'], ['min_p', 'Min P'],
      ['presence_penalty', 'Presence penalty'], ['frequency_penalty', 'Frequency penalty'], ['seed', 'Seed']
    ], '采样留空使用模型默认值或请求中的参数。']
  ],
  media: [
    ['内置视觉', [
      ['vision', '支持图片与视频', 'check'], ['vision_device', '视觉塔设备', ['gpu', 'cpu']],
      ['vision_max_tokens', '每请求视觉 token 上限', [1, 32768]]
    ], 'CPU 视觉塔使用内存，媒体编码会变慢。'],
    ['外置视觉', [
      ['vision_api_base_url', 'API 基地址'], ['vision_api_model', '视觉模型'], ['vision_api_key', '视觉 API 密钥', 'password']
    ], '外置模型描述图片并将描述送入文本模型，与内置视觉互斥。']
  ],
  experiments: [
    ['ESP 残差投影', [
      ['esp_strength_percent', '投影强度（%，0 关闭）', [0, 100]]
    ], '初次试用可设 25%。适用于 QUASAR v3 TP2 或 TP4、单路纯文本、None 或 MTP。使用完整 GPU KV 和标准注意力／解码。重启服务后生效，可能改变输出。'],
    ['数值路径', [
      ['volta_long_attention', '完整历史长注意力', 'check'],
      ['volta_fast_decode', 'NVFP4 快速数值路径', 'check']
    ], '85K / TP2 / DFlash7 实测普通 122.65、仅长注意力 167.49、仅快速数值 128.11、组合 168.15 tok/s。两项都可能改变 logits、草稿接受率和输出，模型质量尚未评估。'],
    ['RAM-KV', [
      ['ram_kv', '近似历史检索', 'check'], ['ram_window', '每路 GPU 窗口上限（0 自动）', [0, 262144]],
      ['ram_ratio', '每个 GPU KV token 对应的上下文 token'],
      ['ram_budget', '全进程 KV 归档预算（字节）']
    ], '默认比例 1:1.7。170,000 个上下文 token 对应约 100,000 个 GPU KV token。检索会改变长 prefill 和 decode 的可见历史。']
  ]
};

const qwen4Groups = {
  ...groups,
  engine: [
    ['模型与设备', [
      ['binary', 'ninfer-serve', 'path'], ['artifact', '模型文件', 'path'],
      ['tp', '张量并行', ['2', '1', '4']], ['devices', 'CUDA 设备 ID'],
      ['max_context', '每请求最大上下文', [128, 1048576]], ['prefill_chunk', 'Prefill chunk', [128, 8192]],
      ['max_concurrency', '最大并发', [1, 8]],
      ['cuda_graph', 'CUDA Graph', 'check']
    ], 'TP4 纯文本可用 1–8 路，每路单独分配 KV。八路建议从每路 4096 token 开始。'],
    ['推测解码', [
      ['spec', '后端', ['mtp', 'none', 'dflash']], ['draft_tokens', '最大草稿数', [1, 7]],
      ['draft_selection', 'DF2 / MTP4 选择', ['fixed', 'acceptance', 'throughput', 'phase', 'phase-probe']],
      ['draft_selection_interval', '选择间隔（提交 token）', [1, 2147483647]],
      ['lm_head_draft', '优化草稿头', 'check']
    ], 'DF2-7 需要内嵌草稿权重、TP4 纯文本、完整 GPU KV 和 Greedy。八路推荐 FP8 投影。fixed 仅用 DF2，throughput 按实测吞吐切换 MTP4 与 DF2，acceptance 按接受率切换。FC32 自适应预设支持 phase（思考结束后切换 DF2）和 phase-probe（思考中也探测 DF2）。'],
    ['前缀缓存', [['prefix_reuse', '复用前缀', 'check'], ['prefix_cache_tokens', '前缀树预算（tokens，0 关闭历史分支）', [0, 100000000]]]],
    groups.engine[3]
  ],
  media: [
    ['内置视觉', [
      ['vision', '支持图片与视频', 'check'],
      ['vision_device', '视觉塔设备', ['cpu', 'gpu']],
      ['vision_max_tokens', '每请求视觉 token 上限', [1, 32768]]
    ]],
    groups.media[1]
  ],
  experiments: [
    ['数值路径', [
      ['qwen4_profile', '35B 执行配置', qwen4ProfileIds],
      ['volta_fast_decode', 'FP16 快速数值路径', 'check'],
      ['qwen4_short_dense_attention', '固定 DF2-7 短稠密注意力', 'check'],
      ['qwen4_df2_row_prefill', 'DF2 按行分配预填充', 'check'],
      ['qwen4_df2_long_context', '实验：DF2 长上下文解码（单请求）', 'check']
    ], 'TP4 MTP4 需要 W16 或 FC32 模型。固定 DF2 短稠密注意力适用于输入不超过 2051 token、位置小于 2560 的部分。W16 行预填充需要 chunk 大于 256。两项实验均可能改变输出。'],
    ['RAM-KV', groups.experiments[2][1], '双卡纯文本可将原始 Q8 KV 暂存到内存。检索限制可见历史，可能降低长上下文质量；启用后不复用前缀。']
  ]
};

function makeField([key, label, kind]) {
  const wrapper = document.createElement('div');
  wrapper.className = 'field';
  const caption = document.createElement('label');
  caption.htmlFor = 'field-' + key;
  caption.textContent = label;
  const select = Array.isArray(kind) && typeof kind[0] === 'string';
  const input = document.createElement(select ? 'select' : 'input');
  input.id = caption.htmlFor;
  if (select) {
    for (const value of kind) input.add(new Option(key === 'qwen4_profile' ? qwen4Presets[value] : value, value));
  } else if (Array.isArray(kind)) {
    input.type = 'number';
    input.min = kind[0];
    input.max = kind[1];
    input.required = true;
  } else if (kind === 'check') {
    input.type = 'checkbox';
    wrapper.classList.add('check');
    caption.prepend(input);
    wrapper.append(caption);
    fields.set(key, input);
    return wrapper;
  } else {
    input.type = kind === 'password' ? 'password' : 'text';
    input.autocomplete = kind === 'password' ? 'new-password' : 'off';
  }
  wrapper.append(caption, input);
  if (kind === 'path') {
    wrapper.classList.add('wide');
    const row = document.createElement('div');
    row.className = 'row';
    const browse = document.createElement('button');
    browse.type = 'button';
    browse.textContent = '浏览';
    browse.setAttribute('aria-label', '浏览' + label);
    browse.addEventListener('click', () => openPicker(key));
    row.append(input, browse);
    wrapper.append(row);
  }
  fields.set(key, input);
  return wrapper;
}

function renderFields(pageGroups) {
  fields.clear();
  for (const fieldset of form.querySelectorAll('fieldset')) fieldset.replaceChildren();
  for (const [tab, sections] of Object.entries(pageGroups)) {
    for (const [name, definitions, hint] of sections) {
      const group = document.createElement('section');
      group.className = 'group';
      const heading = document.createElement('h2');
      heading.textContent = name;
      const grid = document.createElement('div');
      grid.className = 'fields';
      grid.append(...definitions.map(makeField));
      if (definitions.some(([key]) => key === 'max_context')) {
        const details = document.createElement('details');
        details.id = 'kv-options';
        details.className = 'wide';
        const summary = document.createElement('summary');
        summary.textContent = '独立 KV 容量';
        details.append(summary, makeField(['kv_capacity', 'KV 容量']));
        fields.get('kv_capacity').placeholder = '留空跟随上下文，或填 auto';
        details.addEventListener('toggle', () => {
          if (!details.open && fields.get('kv_capacity').value) {
            fields.get('kv_capacity').value = '';
            scheduleRefresh();
          }
        });
        grid.append(details);
      }
      group.append(heading, grid);
      if (hint) {
        const note = document.createElement('p');
        note.className = 'hint';
        note.textContent = hint;
        group.append(note);
      }
      byId(tab).append(group);
    }
  }
}

const tabs = [...byId('tabs').querySelectorAll('button')];
for (const tab of tabs) {
  tab.addEventListener('click', () => {
    for (const item of tabs) {
      const selected = item === tab;
      item.classList.toggle('selected', selected);
      item.setAttribute('aria-current', selected ? 'true' : 'false');
      byId(item.dataset.tab).hidden = !selected;
    }
  });
}

function notice(message, error = false) {
  const target = byId('notice');
  target.hidden = !message;
  target.dataset.error = error;
  target.textContent = message;
}

async function request(path, body) {
  const response = await fetch('/api/' + path, body === undefined ? {} : {
    method: 'POST',
    headers: {'Content-Type': 'application/json', 'X-NInfer-Token': token},
    body: JSON.stringify({model_profile: modelProfile, ...body})
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

function readForm() {
  const settings = {...defaults};
  for (const [key, input] of fields) {
    if (!Object.hasOwn(defaults, key)) continue;
    settings[key] = input.type === 'checkbox' ? input.checked :
      input.type === 'number' ? input.valueAsNumber : input.value;
  }
  return {settings, api_key: fields.get('api_key').value, vision_api_key: fields.get('vision_api_key').value};
}

function applyProfile(values) {
  for (const [key, value] of Object.entries({...defaults, ...values})) {
    const field = fields.get(key);
    if (!Object.hasOwn(defaults, key) || !field) continue;
    if (field.type === 'checkbox') field.checked = value;
    else field.value = value;
  }
  byId('kv-options').open = Boolean(fields.get('kv_capacity').value);
  if (modelProfile === '35b') byId('hardware-profiles').value = fields.get('qwen4_profile').value;
  updateDependencies();
  scheduleRefresh();
}

function updateDependencies() {
  const input = key => fields.get(key);
  const disable = (key, value) => {
    if (input(key)) input(key).disabled = value;
  };
  const spec = input('spec').value;
  const vision = input('vision').checked;
  const ram = Boolean(input('ram_kv')?.checked);
  if (modelProfile === '35b') {
    const frozen = ['tp4-mtp4-frozen', 'tp4-adaptive-frozen'].includes(input('qwen4_profile').value);
    const df2 = spec === 'dflash';
    const dense = df2 && input('draft_selection').value === 'fixed' && input('volta_fast_decode').checked;
    const rows = df2 && Object.hasOwn(df2Profiles, input('qwen4_profile').value) && input('prefill_chunk').valueAsNumber > 256;
    const multi = input('tp').value === '4' && !vision && !ram && !input('vision_api_base_url').value.trim();
    if (!multi) input('max_concurrency').value = '1';
    disable('max_concurrency', !multi);
    if (ram) input('prefix_reuse').checked = false;
    disable('prefix_reuse', ram);
    if (frozen) input('qwen4_short_dense_attention').checked = true;
    else if (!dense) input('qwen4_short_dense_attention').checked = false;
    if (!rows) input('qwen4_df2_row_prefill').checked = false;
    disable('qwen4_short_dense_attention', frozen || !dense);
    disable('qwen4_df2_row_prefill', !rows);
    const longDf2 = dense && input('tp').value === '4' && input('max_concurrency').valueAsNumber === 1 && !vision && !ram && Object.hasOwn(df2Profiles, input('qwen4_profile').value);
    if (!longDf2) input('qwen4_df2_long_context').checked = false;
    disable('qwen4_df2_long_context', !longDf2);
  }
  disable('draft_tokens', spec === 'none');
  disable('adaptive_mtp', spec !== 'mtp');
  disable('draft_selection', spec !== 'dflash');
  disable('draft_selection_interval', spec !== 'dflash' || input('draft_selection')?.value === 'fixed');
  disable('lm_head_draft', spec === 'none');
  disable('pipeline_chunks', input('pp')?.value !== '2');
  disable('vision_device', !vision);
  disable('vision_max_tokens', !vision);
  for (const key of ['ram_window', 'ram_ratio', 'ram_budget']) disable(key, !ram);
  disable('kv_capacity', ram);
}

const gib = bytes => (bytes / 2 ** 30).toFixed(2);
function displayMemory(data, devices) {
  const root = byId('memory');
  root.replaceChildren();
  if (!data.estimated.length) {
    root.textContent = data.estimate_supported ? '选择可用的模型文件后显示预估。' :
      '35B 显示本机实测用量。启动时由引擎计算 KV 容量和显存余量。';
  }
  for (const [rank, estimate] of data.estimated.entries()) {
    const gpuId = devices.split(',')[rank]?.trim();
    const gpu = data.gpus[gpuId];
    const item = document.createElement('div');
    item.className = 'memory-item';
    const title = document.createElement('strong');
    title.textContent = 'GPU ' + (gpuId || rank) + ' · ' + gib(estimate.low) + '–' + gib(estimate.high) + ' GiB';
    const line = document.createElement('div');
    line.textContent = '权重 ' + gib(estimate.weights) + ' · KV ' + gib(estimate.kv) + ' GiB';
    item.append(title, line);
    if (gpu) {
      const used = document.createElement('div');
      used.textContent = '当前已用 ' + gib(gpu.used) + ' / ' + gib(gpu.total) + ' GiB';
      const bar = document.createElement('progress');
      bar.max = gpu.total;
      bar.value = gpu.used;
      bar.setAttribute('aria-label', 'GPU ' + gpuId + ' 当前显存占用');
      item.append(used, bar);
    }
    root.append(item);
  }
  if (!data.estimated.length) {
    for (const [id, gpu] of Object.entries(data.gpus)) {
      const item = document.createElement('p');
      item.textContent = 'GPU ' + id + ' · 已用 ' + gib(gpu.used) + ' / ' + gib(gpu.total) + ' GiB';
      root.append(item);
    }
  }
  if (data.gpu_error) {
    const unavailable = document.createElement('p');
    unavailable.textContent = '实际显存读数不可用';
    unavailable.title = data.gpu_error;
    root.append(unavailable);
  }
  if (data.ram_kv_cap) {
    const cap = document.createElement('p');
    cap.textContent = 'RAM-KV 每路 GPU 窗口上限 ' + data.ram_kv_cap.toLocaleString() + ' tokens';
    root.append(cap);
  }
}

function apiOrigin(settings) {
  let host = settings.host.trim();
  if (host === '0.0.0.0') host = '127.0.0.1';
  if (host === '::') host = '[::1]';
  if (host.includes(':') && !host.startsWith('[')) host = '[' + host + ']';
  try {
    const url = new URL('http://' + host + ':' + settings.port);
    return url.origin + '/health';
  } catch {
    return '';
  }
}

function scheduleRefresh() {
  clearTimeout(refreshTimer);
  const version = ++refreshVersion;
  refreshTimer = setTimeout(async () => {
    const body = readForm();
    const origin = apiOrigin(body.settings);
    if (origin) byId('open-api').href = origin;
    else byId('open-api').removeAttribute('href');
    if (!form.checkValidity()) return;
    const [command, memory] = await Promise.allSettled([
      request('command', body), request('memory', {settings: body.settings})
    ]);
    if (version !== refreshVersion) return;
    if (command.status === 'fulfilled') {
      byId('command').value = command.value.command;
    } else {
      byId('command').value = command.reason.message;
    }
    if (memory.status === 'fulfilled') displayMemory(memory.value, body.settings.devices);
    else byId('memory').textContent = memory.reason.message;
  }, 220);
}

form.addEventListener('submit', event => event.preventDefault());
form.addEventListener('input', event => {
  if (event.target === fields.get('spec')) {
    if (modelProfile === '35b') {
      fields.get('qwen4_profile').value = byId('hardware-profiles').value = 'native';
      fields.get('draft_selection').value = 'fixed';
      fields.get('draft_tokens').value = event.target.value === 'dflash' ? 7 : 4;
      fields.get('lm_head_draft').checked = event.target.value !== 'none';
    } else if (event.target.value !== 'mtp') fields.get('lm_head_draft').checked = false;
  }
  if (modelProfile === '27b' && event.target === fields.get('vision') && event.target.checked) {
    fields.get('ram_kv').checked = false;
    fields.get('prefix_reuse').checked = false;
  }
  updateDependencies();
  saveDraft();
  scheduleRefresh();
});
form.addEventListener('change', event => {
  if (event.target === fields.get('qwen4_profile')) {
    applyPreset(event.target.value);
  }
});

function draftKey(model) {
  return 'ninfer-settings:' + workspace + (model === '35b' ? ':35b' : '');
}

function saveDraft() {
  if (!modelProfile) return;
  const draft = readForm();
  drafts.set(modelProfile, draft);
  if (!form.checkValidity()) return;
  try { localStorage.setItem(draftKey(modelProfile), JSON.stringify(draft.settings)); }
  catch { /* A browser may disable local storage. */ }
}

function retrieveDraft(model) {
  if (drafts.has(model)) return drafts.get(model);
  try { return {settings: JSON.parse(localStorage.getItem(draftKey(model))) || {}}; }
  catch { return {settings: {}}; }
}

function selectModel(model, active) {
  saveDraft();
  modelProfile = model;
  defaults = allDefaults[model];
  const qwen4 = model === '35b';
  for (const tab of byId('models').querySelectorAll('button')) {
    const selected = tab.dataset.model === model;
    tab.classList.toggle('selected', selected);
    if (selected) tab.setAttribute('aria-current', 'true');
    else tab.removeAttribute('aria-current');
  }
  const draft = retrieveDraft(model);
  renderFields(qwen4 ? qwen4Groups : groups);
  byId('hardware-label').textContent = qwen4 ? '35B 执行配置' : 'V100 硬件';
  const presets = qwen4 ? qwen4Presets : hardwareProfiles;
  byId('hardware-profiles').replaceChildren(...Object.entries(presets).map(([id, label]) => new Option(label, id)));
  fields.get('api_key').value = draft.api_key || '';
  fields.get('vision_api_key').value = draft.vision_api_key || '';
  applyProfile(active || draft.settings);
  updateProfiles(allProfiles[model]);
  notice('');
  byId('command').value = '';
  byId('memory').textContent = '读取中…';
  if (telemetry) renderStatus(telemetry);
  history.replaceState(null, '', '#' + model);
}

for (const tab of byId('models').querySelectorAll('button')) {
  tab.addEventListener('click', () => {
    if (!busy && tab.dataset.model !== modelProfile) selectModel(tab.dataset.model);
  });
}

function updateProfiles(entries, selected = '') {
  profiles = entries;
  allProfiles[modelProfile] = entries;
  profileMenu.replaceChildren(new Option('选择已保存配置', ''));
  for (const name of Object.keys(entries).sort((a, b) => a.localeCompare(b))) {
    profileMenu.add(new Option(name, name));
  }
  profileMenu.value = selected;
  updateButtons();
}

function updateButtons() {
  const owned = running && telemetry?.model_profile === modelProfile;
  for (const id of ['restart', 'stop']) byId(id).disabled = busy || !owned;
  byId('start').disabled = busy || running;
  byId('offload').disabled = busy || !owned || telemetry?.model !== 'gpu' || telemetry?.active !== 0 || telemetry?.model_busy;
  byId('reload').disabled = busy || !owned || telemetry?.model !== 'ram' || telemetry?.model_busy;
  for (const id of ['load-profile', 'delete-profile']) byId(id).disabled = busy || owned || !profileMenu.value;
  for (const id of ['import-profile', 'hardware-profiles', 'generate-profile']) byId(id).disabled = busy || owned;
  for (const id of ['save-profile', 'export-profile', 'copy', 'health']) byId(id).disabled = busy;
  for (const tab of byId('models').querySelectorAll('button')) tab.disabled = busy;
  for (const fieldset of form.querySelectorAll('fieldset')) fieldset.disabled = busy || owned;
}
profileMenu.addEventListener('change', updateButtons);

async function act(action) {
  if (busy) return;
  busy = true;
  updateButtons();
  try {
    const message = await action();
    notice(message || '');
  } catch (error) {
    notice(error.message, true);
  } finally {
    busy = false;
    updateButtons();
  }
}

async function showStatus() {
  const state = await request('status');
  const changed = running !== state.running || state.ready !== telemetry?.ready ||
    state.model !== telemetry?.model;
  telemetry = state;
  running = state.running;
  renderStatus(state);
  if (changed) scheduleRefresh();
  return state;
}

function renderStatus(state) {
  const selected = state.model_profile === modelProfile;
  const owned = running && selected;
  const other = running && !owned;
  const label = owned ? (state.ready ? '运行中' : '启动中') :
    other ? state.model_profile.toUpperCase() + ' 本地服务运行中' : '未启动';
  byId('state').textContent = label;
  byId('state').dataset.running = running;
  byId('load-label').textContent = owned ? state.label : label;
  const load = byId('load-progress');
  if (owned && state.progress === null) load.removeAttribute('value');
  else load.value = owned ? state.progress : 0;
  byId('model-label').textContent = (selected && state.model_label) || '—';
  const [done, total] = state.model_progress;
  const modelProgress = byId('model-progress');
  modelProgress.hidden = !owned || !(state.model === 'loading' || state.model === 'offloading');
  if (total) { modelProgress.max = total; modelProgress.value = done; }
  else modelProgress.removeAttribute('value');
  const log = byId('log');
  const logText = selected ? state.log : '';
  if (log.textContent !== logText) {
    const atEnd = log.scrollHeight - log.clientHeight - log.scrollTop < 20;
    log.textContent = logText;
    if (atEnd) log.scrollTop = log.scrollHeight;
  }
  const stats = selected ? state.cache : {};
  const rate = value => value.toFixed(1) + ' tok/s';
  const ratio = (hits, total) => total ? hits.toLocaleString() + ' / ' + total.toLocaleString() +
    ' · ' + (100 * hits / total).toFixed(1) + '%' : '—';
  const phase = (count, seconds) => seconds > 0 ? rate(count / seconds) : '—';
  byId('prefill-rate').textContent = owned && stats.live_interval_seconds ? rate(stats.live_prefill_rate) : '—';
  byId('decode-rate').textContent = owned && stats.live_interval_seconds ? rate(stats.live_decode_rate) : '—';
  byId('draft-rate').textContent = owned ? ratio(stats.live_accepted_tokens, stats.live_drafted_tokens) : '—';
  byId('latest-cache').textContent = ratio(stats.latest_cached_tokens, stats.latest_prompt_tokens);
  byId('total-cache').textContent = ratio(stats.cached_tokens, stats.prompt_tokens);
  byId('last-request').textContent = stats.requests ?
    phase(stats.latest_prefill_tokens, stats.latest_prefill_seconds) + ' / ' +
    phase(stats.latest_decode_tokens, stats.latest_decode_seconds) : '—';
  if (selected && state.error) notice(state.error, true);
  updateButtons();
}

for (const id of ['start', 'restart', 'stop']) button(id, () => {
  if (id === 'start' && !form.reportValidity()) return;
  act(async () => {
    await request(id, id === 'start' ? readForm() : {});
    const state = await showStatus();
    scheduleRefresh();
    if (state.error) throw new Error(state.error);
  });
});
for (const [id, action] of [['offload', 'offload'], ['reload', 'load']]) button(id, () => act(async () => {
  await request('model', {action});
  await showStatus();
  scheduleRefresh();
}));
button('health', () => act(async () => {
  const result = await request('health', {settings: readForm().settings});
  return '连接正常 · HTTP ' + result.status;
}));
button('copy', () => act(async () => {
  await navigator.clipboard.writeText(byId('command').value);
  return '已复制启动命令';
}));

function download(name, content, type) {
  const url = URL.createObjectURL(new Blob([content], {type}));
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 500);
}

button('save-log', () => download('ninfer-serve.log', byId('log').textContent, 'text/plain'));
function applyPreset(profile) {
  return act(async () => {
    const result = await request('generate', {...readForm(), profile});
    applyProfile(result.settings);
    saveDraft();
    profileMenu.value = '';
    return result.note;
  });
}
button('generate-profile', () => applyPreset(byId('hardware-profiles').value));
button('load-profile', () => {
  applyProfile(profiles[profileMenu.value]);
  saveDraft();
  notice('已加载 ' + profileMenu.value);
});
async function saveProfile(name, settings) {
  if (Object.hasOwn(profiles, name) && !confirm('覆盖配置“' + name + '”？')) return '';
  const result = await request('profile', {action: 'save', name, settings});
  updateProfiles(result.profiles, name);
  return '已保存 ' + name;
}
button('save-profile', () => act(async () => {
  const name = prompt('配置名称', profileMenu.value)?.trim();
  if (name) return saveProfile(name, readForm().settings);
}));
button('delete-profile', () => act(async () => {
  const name = profileMenu.value;
  if (!name || !confirm('删除配置“' + name + '”？')) return;
  const result = await request('profile', {action: 'delete', name});
  updateProfiles(result.profiles);
  return '已删除 ' + name;
}));
button('export-profile', () => {
  const name = profileMenu.value || 'NInfer';
  const settings = readForm().settings;
  if (modelProfile === '27b') {
    delete settings.model_profile;
    delete settings.qwen4_profile;
  }
  download(name + '.json', JSON.stringify({
    format: 'ninfer-launcher-config', version: 1, name, settings
  }, null, 2) + '\n', 'application/json');
});
button('import-profile', () => byId('import-file').click());
byId('import-file').addEventListener('change', event => {
  const file = event.target.files[0];
  event.target.value = '';
  if (!file) return;
  act(async () => {
    if (file.size > 1024 * 1024) throw new Error('配置文件超过 1 MiB');
    const data = JSON.parse(await file.text());
    if (data.format !== 'ninfer-launcher-config' || data.version !== 1 ||
        typeof data.name !== 'string' || !data.name.trim() || !data.settings) {
      throw new Error('请选择 NInfer 配置 JSON 文件');
    }
    if ((data.settings.model_profile ?? '27b') !== modelProfile) {
      throw new Error('配置属于另一模型页面');
    }
    const name = data.name.trim();
    if (Object.hasOwn(profiles, name) && !confirm('覆盖配置“' + name + '”？')) return;
    const result = await request('profile', {action: 'save', name, settings: data.settings});
    updateProfiles(result.profiles, name);
    applyProfile(result.profiles[name]);
    saveDraft();
    return '已导入并加载 ' + name;
  });
});

async function browse(path) {
  const errorLabel = byId('picker-error');
  errorLabel.hidden = true;
  try {
    const data = await request('browse', {path, kind: pickerKind});
    const folder = byId('folder-path');
    const list = byId('files');
    folder.value = data.directory;
    list.replaceChildren();
    function add(title, action) {
      const item = document.createElement('button');
      item.textContent = title;
      item.addEventListener('click', action);
      list.append(item);
    }
    if (data.parent !== data.directory) add('上一级', () => browse(data.parent));
    for (const entry of data.entries) {
      const full = data.directory.replace(/\/$/, '') + '/' + entry.name;
      add(entry.name + (entry.directory ? '/' : ''), () => {
        if (entry.directory) browse(full);
        else {
          fields.get(pickerKind).value = full;
          saveDraft();
          byId('picker').close();
          scheduleRefresh();
        }
      });
    }
  } catch (error) {
    errorLabel.textContent = error.message;
    errorLabel.hidden = false;
  }
}
function openPicker(key) {
  pickerKind = key;
  byId('picker-title').textContent = key === 'binary' ? '选择 ninfer-serve' : '选择模型文件';
  byId('files').replaceChildren();
  byId('picker').showModal();
  browse(fields.get(key).value);
}
button('close-picker', () => byId('picker').close());
byId('folder-form').addEventListener('submit', event => {
  event.preventDefault();
  browse(byId('folder-path').value);
});

async function poll() {
  try { await showStatus(); }
  catch (error) { notice(error.message, true); }
  setTimeout(poll, 1100);
}

try {
  const initial = await request('bootstrap');
  token = initial.token;
  workspace = initial.workspace;
  allDefaults = initial.defaults;
  allProfiles = initial.profiles;
  hardwareProfiles = initial.hardware_profiles;
  qwen4Presets = {...initial.recommended, ...qwen4Presets};
  qwen4ProfileIds.unshift(...Object.keys(initial.recommended));
  df2Profiles = initial.df2_profiles;
  for (const [id, [policy, lanes]] of Object.entries(df2Profiles)) {
    const mode = policy === 'fixed' ? 'DF2-7' : 'MTP4 + DF2-7 自适应';
    if (Object.hasOwn(qwen4Presets, id)) continue;
    qwen4Presets[id] = 'TP4 / ' + mode + ' / ' + lanes + ' 路';
    qwen4ProfileIds.push(id);
  }
  const requested = location.hash.slice(1);
  const first = initial.active?.model_profile || (Object.hasOwn(allDefaults, requested) ? requested : '27b');
  busy = false;
  selectModel(first, initial.active);
  poll();
} catch (error) {
  notice(error.message, true);
  updateButtons();
}
