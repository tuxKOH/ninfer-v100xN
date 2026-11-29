"""Causal DSpine reference drafter for the eager QUASAR benchmark."""
import argparse
import ctypes
import json
import math
import mmap
import os
from pathlib import Path
import socket
import struct
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

LAYERS = (1, 16, 31, 46, 61)
WINDOW = 8192
VOCABULARY = 248077
EPS = 1e-6
DEVICE = 'cuda:1'
HEAD_DEVICE = 'cuda:0'


def bf16(tensor):
    return tensor.to(torch.bfloat16)


def half_rows(x):
    rows = x.reshape(-1, x.shape[-1]).float()
    magnitude = rows.abs().amax(dim=-1, keepdim=True).clamp_min(16384.0)
    scale = torch.exp2(torch.ceil(torch.log2(magnitude)) - 14.0)
    return (rows / scale).half(), scale


def linear(x, weight):
    # Keep the BF16 exponent range at the layer boundaries. Scale activation rows by
    # powers of two before the Volta FP16 GEMM and rescale its FP32 result.
    if isinstance(weight, (PackedProjection, PartitionedProjection)):
        return weight(x)
    image, scale = half_rows(x)
    result = torch.mm(image, weight.T, out_dtype=torch.float32) * scale
    return bf16(result.reshape(*x.shape[:-1], weight.shape[0]))


def quantize_rows(weight):
    fp32 = weight.float()
    maxabs = fp32.abs().amax(dim=1, keepdim=True)
    scales = torch.where(maxabs > 0, maxabs / 127, 1.0)
    codes = (fp32 / scales).round().clamp(-127, 127).to(torch.int8)
    return codes, scales.contiguous()


class PackedProjection:
    def __init__(self, weight, library, quantized=False):
        self.rows, self.columns = weight.shape
        if self.rows % 16 or self.columns % 128:
            raise ValueError('unsupported packed DSpine projection shape')
        self.scales = None
        if quantized:
            weight, self.scales = quantize_rows(weight)
        # Within a 16-row tile, the physical lane slot exchanges output-row bits 2 and 3.
        tiles = weight.reshape(self.rows // 16, 2, 2, 4, self.columns // 16, 16)
        self.packed = tiles.permute(0, 4, 2, 1, 3, 5).contiguous()
        self.launch = library.dspine_project_w8 if quantized else library.dspine_project_fp16
        pointers = (ctypes.c_void_p,) * (4 if quantized else 3)
        self.launch.argtypes = (*pointers, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p)

    def project(self, image):
        actual = image.shape[0]
        height = 8 if actual <= 8 else 16
        if actual < height:
            image = F.pad(image, (0, 0, 0, height - actual))
        out = torch.empty((height, self.rows), dtype=torch.float32, device=image.device)
        operands = (out.data_ptr(), image.data_ptr(), self.packed.data_ptr())
        if self.scales is not None:
            operands += (self.scales.data_ptr(),)
        with torch.cuda.device(image.device):
            status = self.launch(*operands, self.rows, self.columns, height,
                                 torch.cuda.current_stream(image.device).cuda_stream)
        if status:
            raise RuntimeError(f'SM70 packed projection failed: CUDA status {status}')
        return out[:actual]

    def __call__(self, x):
        image, scale = half_rows(x)
        return bf16(self.project(image) * scale)



class PartitionedProjection:
    def __init__(self, weight, library, quantized=False):
        split = weight.shape[0] // 2
        self.rank0 = PackedProjection(weight[:split].to(HEAD_DEVICE), library, quantized)
        self.rank1 = PackedProjection(weight[split:], library, quantized)

    def __call__(self, x):
        image, scale = half_rows(x)
        image0 = image.to(HEAD_DEVICE, non_blocking=True)
        result1 = self.rank1.project(image)
        result0 = self.rank0.project(image0)
        result = torch.cat((result0.to(DEVICE, non_blocking=True), result1), dim=-1)
        return bf16(result * scale)

def norm(x, weight):
    value = x.float()
    normalized = bf16(value * torch.rsqrt(value.square().mean(-1, keepdim=True) + EPS))
    return bf16(normalized.float() * weight.float())


class Quasar:
    def __init__(self, path):
        self.file = path.open('rb')
        self.source = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        tag, length = struct.unpack_from('<8sQ', self.source)
        assert tag == b'NINFER\x00\x03'
        self.payload = (32 + length + 4095) // 4096 * 4096
        index = json.loads(self.source[32:32+length])
        self.entries = {entry['id']: entry for entry in index['objects'] if 'id' in entry}

    def w8_storage(self, name):
        entry = self.entries['text/' + name]
        height, width = entry['shape']
        assert width % 128 == 0 and entry['format'] == 'q8_g32_fp16'
        offset = self.payload + entry['offset']
        scale_offset = offset + (height * width + 255) // 256 * 256
        codes = np.ndarray((height, width//32, 32), dtype=np.int8, buffer=self.source, offset=offset)
        scales = np.ndarray((height, width//32, 1), dtype='<f2', buffer=self.source, offset=scale_offset)
        return codes, scales

    def w8_rows(self, name, rows, device=DEVICE):
        codes, scales = self.w8_storage(name)
        # Multiply the represented signed code by the exact stored FP16 scale.
        selected_codes = codes[rows]
        selected_scales = scales[rows].astype(np.float32)
        if (selected_codes == -128).any() or not np.isfinite(selected_scales).all() or (selected_scales < 0).any():
            raise ValueError('invalid represented W8 payload for ' + name)
        decoded = selected_codes.astype(np.float32) * selected_scales
        return torch.from_numpy(decoded.reshape(-1, codes.shape[1] * codes.shape[2])).to(device)


def rope(x, positions):
    width = x.shape[-1]
    freqs = torch.exp(-math.log(1e7) * torch.arange(0, width, 2, device=x.device) / width)
    phase = positions[:, None] * freqs
    left, right = x.float().chunk(2, -1)
    return bf16(torch.cat((left * phase.cos() - right * phase.sin(),
                           right * phase.cos() + left * phase.sin()), -1))



class Vocabulary:
    def __init__(self, target, split):
        self.shards = []
        ranges = ((0, 124160, HEAD_DEVICE), (124160, VOCABULARY, DEVICE)) if split else (
            (0, VOCABULARY, HEAD_DEVICE),
        )
        for first, last, device in ranges:
            weights = torch.empty((last - first, 5120), dtype=torch.float16, device=device)
            for position in range(first, last, 4096):
                end = min(position + 4096, last)
                weights[position - first:end - first].copy_(
                    target.w8_rows('output_head', slice(position, end), device))
            self.shards.append((first, weights))

    def candidates(self, rows):
        values, ids, vectors = [], [], []
        # Enqueue the rank-local projections before importing any results from the other card.
        for offset, weights in reversed(self.shards):
            scores = linear(rows.to(weights.device, non_blocking=True), weights)
            winners, local_ids = scores.float().topk(16, dim=-1)
            torch._assert_async(torch.isfinite(winners).all(), 'nonfinite draft candidates')
            values.append(winners)
            ids.append(local_ids + offset)
            vectors.append(weights[local_ids])
        if len(values) == 1:
            return ids[0].to(DEVICE), bf16(vectors[0]).to(DEVICE)
        merged_values = torch.cat([tensor.to(DEVICE, non_blocking=True) for tensor in values], dim=1)
        merged_ids = torch.cat([tensor.to(DEVICE, non_blocking=True) for tensor in ids], dim=1)
        merged_vectors = torch.cat(
            [tensor.to(DEVICE, non_blocking=True) for tensor in vectors], dim=1)
        top = merged_values.topk(16, dim=1).indices
        return merged_ids.gather(1, top), bf16(merged_vectors.gather(
            1, top.unsqueeze(-1).expand(-1, -1, merged_vectors.shape[-1])))

class Drafter:
    def __init__(self, draft, target):
        self.target = target
        config = json.loads((draft / 'config.json').read_text())
        assert tuple(config['dflash_config']['target_layer_ids']) == LAYERS
        assert config['sliding_window'] == WINDOW and config['block_size'] == 16
        self.mask = config['dflash_config']['mask_token_id']
        self.weights = {}
        with safe_open(draft / 'model.safetensors', framework='pt', device=1) as source:
            for key in source.keys():
                tensor = source.get_tensor(key)
                if key == 'selected_prefix_bridge.codebook':
                    self.weights[key] = tensor.to(device=HEAD_DEVICE, dtype=torch.float16)
                else:
                    self.weights[key] = tensor.half() if tensor.dtype == torch.bfloat16 else tensor
                del tensor
        self.bridge = {name.split('.', 1)[1]: tensor for name, tensor in self.weights.items()
                       if name.startswith('selected_prefix_bridge.')}
        self.bridge_projection = torch.cat([self.bridge[name] for name in
                                          ('gate.weight', 'predecessor_gate.weight', 'prev.weight')])
        self.vocabulary = Vocabulary(target, bool(os.environ.get('NINFER_DSPINE_SPLIT_HEAD')))
        self.rank = self.bridge['gate.bias'].numel()


        projection_path = os.environ.get('NINFER_DSPINE_SMALL_M')
        self.projection_library = ctypes.CDLL(projection_path) if projection_path else None
        self.partitioned = self.projection_library and bool(os.environ.get('NINFER_DSPINE_SPLIT_PROJECTIONS'))
        projection_type = PartitionedProjection if self.partitioned else PackedProjection
        quantized = bool(os.environ.get('NINFER_DSPINE_W8'))
        for layer in range(5):
            prefix = f'layers.{layer}.'
            attention = prefix + 'self_attn.'
            self.weights[attention + 'qkv'] = torch.cat([self.weights[attention + part + '_proj.weight']
                                                        for part in ('q', 'k', 'v')])
            del self.weights[attention + 'q_proj.weight']
            mlp = prefix + 'mlp.'
            self.weights[mlp + 'gate_up'] = torch.cat([self.weights.pop(mlp + part + '_proj.weight')
                                                       for part in ('gate', 'up')])
            if self.projection_library:
                for key in (attention + 'qkv', attention + 'o_proj.weight',
                            mlp + 'gate_up', mlp + 'down_proj.weight'):
                    self.weights[key] = projection_type(self.weights[key], self.projection_library, quantized)

        self.serial_chain = None
        if self.projection_library:
            self.serial_chain = self.projection_library.dspine_refine_chain
            self.serial_chain.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                          ctypes.c_int, ctypes.c_void_p)
        self.sender_table = None
        if os.environ.get('NINFER_DSPINE_REFINE_TABLES'):
            self.sender_table = torch.empty((VOCABULARY, self.rank * 2), dtype=torch.bfloat16,
                                            device=HEAD_DEVICE)
            sender_weight = self.bridge_projection[self.rank:].to(HEAD_DEVICE)
            for start in range(0, VOCABULARY, 4096):
                end = min(start + 4096, VOCABULARY)
                codebook = self.bridge['codebook'][start:end]
                self.sender_table[start:end].copy_(linear(bf16(32 * codebook.float()), sender_weight))

        self.context_kv = torch.cat([self.weights.pop(f'layers.{layer}.self_attn.{kind}_proj.weight')
                                     for layer in range(5) for kind in ('k', 'v')])
        self.context_key_norm = torch.stack([self.weights[f'layers.{layer}.self_attn.k_norm.weight']
                                             for layer in range(5)])[:, None, None, :]
        self.context_projection = (
            PackedProjection(self.weights['fc.weight'], self.projection_library, quantized)
            if self.projection_library else self.weights['fc.weight']
        )

    def context(self, features, start, finish):
        positions = torch.arange(start, finish, device=DEVICE)
        feature_projection = self.context_projection if len(features) <= 16 else self.weights['fc.weight']
        context = norm(linear(features, feature_projection), self.weights['hidden_norm.weight'])
        packed = linear(context, self.context_kv)
        packed = packed.reshape(-1, 5, 2, 8, 128).permute(1, 2, 3, 0, 4)
        keys = rope(norm(packed[:, 0], self.context_key_norm), positions)
        values = packed[:, 1]
        return list(zip(keys.unbind(0), values.unbind(0)))

    def wrapper(self, residual, layer, anchor_code):
        raw = residual.float()
        rms = raw.square().mean(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny).sqrt()
        read = self.bridge['read_weight'] if layer == 4 else self.bridge['early_read_weights'][layer]
        code = linear(bf16(raw / (rms + EPS)), read).float()
        code = bf16(32 * code / (torch.linalg.vector_norm(code, dim=-1, keepdim=True) + EPS))
        code[0] = anchor_code
        packed = linear(code, self.bridge_projection)
        q, predecessor, value = packed.float().split(self.rank, -1)
        message = torch.zeros_like(value)
        message[1:] = torch.sigmoid(q[1:] + predecessor[:-1] + self.bridge['gate.bias'].float()) * value[:-1]
        delta = linear(bf16(message), self.bridge['feature_write_weights'][layer]).float()
        return bf16(raw + rms * delta), (raw, rms, q)

    def anchor_code(self, anchor):
        return bf16(32 * self.bridge['codebook'][anchor].to(DEVICE).float())

    def block(self, contexts, context_start, anchor_position, anchor, width, embeddings):
        first = max(0, anchor_position - WINDOW + 1)
        left = first - context_start
        right = anchor_position - context_start
        qpos = torch.arange(anchor_position, anchor_position + width, device=DEVICE)
        kpos = torch.arange(first, anchor_position + width, device=DEVICE)
        window = [(k[:, left:right], v[:, left:right]) for k, v in contexts]
        return self.block_positions(window, qpos, kpos, 0, self.anchor_code(anchor), embeddings)

    def block_positions(self, contexts, qpos, kpos, context_start, anchor_code, embeddings,
                        graph_context=False):
        width = len(qpos)
        residual = torch.cat((embeddings[:1], embeddings[-1:].expand(width-1, -1)))
        mask = ((kpos[None, :] <= qpos[:, None]) & (kpos[None, :] > qpos[:, None] - WINDOW)
                & (kpos[None, :] >= context_start))
        for layer, (ctx_k, ctx_v) in enumerate(contexts):
            prefix = f'layers.{layer}.'
            w = self.weights
            x = norm(residual, w[prefix+'input_layernorm.weight'])
            attention = prefix+'self_attn.'
            q, k, v = linear(x, w[attention+'qkv']).split((4096, 1024, 1024), dim=-1)
            q = q.reshape(width, 32, 128).transpose(0, 1)
            k = k.reshape(width, 8, 128).transpose(0, 1)
            v = v.reshape(width, 8, 128).transpose(0, 1)
            q = rope(norm(q, w[attention+'q_norm.weight']), qpos)
            k = rope(norm(k, w[attention+'k_norm.weight']), qpos)
            if graph_context:
                ctx_k[:, -width:].copy_(k)
                ctx_v[:, -width:].copy_(v)
                k, v = ctx_k, ctx_v
            else:
                k = torch.cat((ctx_k, k), dim=1).half()
                v = torch.cat((ctx_v, v), dim=1).half()
            scores = torch.bmm(q.reshape(8, 4 * width, 128).half(), k.transpose(1, 2),
                               out_dtype=torch.float32)
            scores = scores.view(8, 4, width, -1) / math.sqrt(128)
            probs = scores.masked_fill(~mask, -torch.inf).softmax(-1).half()
            attn = torch.bmm(probs.view(8, 4 * width, -1), v, out_dtype=torch.float32)
            attn = attn.view(32, width, 128).transpose(0, 1).reshape(width, -1)
            residual = bf16(residual.float() + linear(bf16(attn), w[attention+'o_proj.weight']).float())
            x = norm(residual, w[prefix+'post_attention_layernorm.weight'])
            mlp = prefix+'mlp.'
            gate, up = linear(x, w[mlp+'gate_up']).chunk(2, dim=-1)
            residual = bf16(residual.float() + linear(bf16(F.silu(gate.float()) * up.float()),
                                               w[mlp+'down_proj.weight']).float())
            residual, stash = self.wrapper(residual, layer, anchor_code)
        return norm(residual, w['norm.weight']), stash

    def refine(self, x, stash, anchor, device_output=False):
        raw, rms, q = (part[1:] for part in stash)
        cand, head = self.vocabulary.candidates(x[1:])
        weighted = self.weights['norm.weight'].float()
        base = torch.bmm(head.float(), (raw * weighted).unsqueeze(-1)).squeeze(-1)
        tg = linear(bf16(head.float() * weighted), self.bridge['feature_write_weights'][-1].T)
        senders = torch.cat((torch.full_like(cand[:1], anchor), cand[:-1]), dim=0)
        if self.sender_table is not None:
            tsv = self.sender_table[senders.to(HEAD_DEVICE)].to(DEVICE).float()
        else:
            code = bf16(32 * self.bridge['codebook'][senders.to(HEAD_DEVICE)].to(DEVICE).float())
            tsv = linear(code, self.bridge_projection[self.rank:]).float()
        gate, value = tsv.split(self.rank, -1)
        message = torch.sigmoid(q[:, None] + gate + self.bridge['gate.bias'].float()) * value
        scores = base[:, None] + rms[:, None] * torch.bmm(message, tg.float().transpose(1, 2))
        choices = scores.argmax(-1)
        if device_output and self.serial_chain:
            cand = cand.contiguous()
            out = torch.empty((len(cand),), dtype=torch.int32, device=DEVICE)
            with torch.cuda.device(DEVICE):
                status = self.serial_chain(out.data_ptr(), cand.data_ptr(), choices.data_ptr(),
                                           len(cand), torch.cuda.current_stream(DEVICE).cuda_stream)
            if status:
                raise RuntimeError(f'DSpine serial refinement failed: CUDA status {status}')
            return out
        indices = choices.tolist()
        candidates = cand.tolist()
        chain = []
        idx = 0
        for row, options in zip(indices, candidates):
            idx = row[idx]
            chain.append(options[idx])
        return chain


class ProposalGraph:
    def __init__(self, drafter, capacity, width):
        self.drafter = drafter
        self.capacity = capacity
        self.width = width
        shape = (8, capacity + width, 128)
        self.kv = [(torch.zeros(shape, device=DEVICE, dtype=torch.float16),
                    torch.zeros(shape, device=DEVICE, dtype=torch.float16))
                   for _ in range(5)]
        self.slots = torch.arange(capacity, device=DEVICE, dtype=torch.int32)
        self.query_offsets = torch.arange(width, device=DEVICE, dtype=torch.int32)
        self.frontier = torch.zeros((), device=DEVICE, dtype=torch.int32)
        self.start = torch.zeros_like(self.frontier)
        self.anchor = torch.zeros((1024,), device=DEVICE, dtype=torch.bfloat16)
        self.embeddings = torch.zeros((2, 5120), device=DEVICE, dtype=torch.bfloat16)
        with torch.cuda.device(DEVICE):
            stream = torch.cuda.Stream(device=DEVICE)
        self.peer = (torch.cuda.Stream(device=HEAD_DEVICE) if drafter.partitioned else None)
        if self.peer:
            self.peer.wait_stream(torch.cuda.current_stream(HEAD_DEVICE))
            with torch.cuda.stream(self.peer):
                self.capture(stream)
        else:
            self.capture(stream)

    def capture(self, stream):
        with torch.cuda.device(DEVICE):
            stream.wait_stream(torch.cuda.current_stream(DEVICE))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self.forward()
            stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream, capture_error_mode='thread_local'):
                if self.peer:
                    self.peer.wait_stream(stream)
                self.residual, self.stash = self.forward()
                if self.peer:
                    stream.wait_stream(self.peer)

    def forward(self):
        last = self.frontier - 1
        history = last - (last - self.slots).remainder(self.capacity)
        qpos = self.frontier + self.query_offsets
        return self.drafter.block_positions(self.kv, qpos, torch.cat((history, qpos)),
                                            self.start, self.anchor, self.embeddings, graph_context=True)

    def append(self, contexts, start, count):
        slot = start % self.capacity
        first = min(count, self.capacity - slot)
        for source, destination in zip(contexts, self.kv):
            for values, buffer in zip(source, destination):
                buffer[:, slot:slot + first].copy_(values[:, :first])
                if first < count:
                    buffer[:, :count - first].copy_(values[:, first:])

    def propose(self, start, frontier, anchor, count, embeddings):
        if frontier - start > self.capacity + 1:
            raise ValueError('draft graph context is too small')
        self.frontier.fill_(frontier)
        self.start.fill_(max(start, frontier - self.capacity))
        self.anchor.copy_(self.drafter.anchor_code(anchor))
        self.embeddings.copy_(embeddings)
        self.graph.replay()
        return self.residual[:count + 1], tuple(x[:count + 1] for x in self.stash)

class Session:
    def __init__(self, drafter):
        self.drafter = drafter
        self.start = None
        self.end = None
        self.contexts = []
        self.rounds = 0
        self.max_width = 0
        self.profile = bool(os.environ.get('NINFER_DSPINE_PROFILE'))
        self.timings = []
        self.append_timings = []
        self.graph = None
        self.capture_graph = bool(os.environ.get('NINFER_DSPINE_DRAFT_GRAPH'))
        self.mask = bf16(drafter.target.w8_rows('token_embedding', [drafter.mask]))

    def append(self, raw, start, count):
        features = torch.frombuffer(raw, dtype=torch.bfloat16).view(count, 25600)
        self.append_features(features, start)

    def append_features(self, features, start):
        count = len(features)
        if not 0 < count <= 1024 or start < 0 or (self.end is not None and start != self.end):
            raise ValueError(f'non-contiguous DSpine context {self.end} -> {start} + {count}')
        capture_timing = self.profile and self.end is not None and 0 < count <= 16
        if capture_timing:
            torch.cuda.synchronize(1)
            started = time.perf_counter()
        features = features.to(DEVICE)
        end = start + count
        if self.capture_graph and self.graph is None:
            libc = ctypes.CDLL(None)
            libc.getenv.argtypes = (ctypes.c_char_p,)
            libc.getenv.restype = ctypes.c_char_p
            prompt = int(libc.getenv(b'NINFER_DSPINE_PROMPT_TOKENS'))
            output = int(os.environ.get('NINFER_DSPINE_OUTPUT_BUDGET', '8192'))
            capacity = min(WINDOW - 1, ((prompt + output + 255) // 256) * 256)
            width = int(os.environ.get('NINFER_DSPINE_DRAFTS', '7')) + 1
            self.graph = ProposalGraph(self.drafter, capacity, width)
        new = self.drafter.context(features, start, end)
        if self.graph is not None:
            if count > self.graph.capacity:
                raise ValueError('draft append exceeds graph capacity')
            self.graph.append(new, start, count)
        elif self.contexts:
            new = [tuple(torch.cat((previous, added), dim=1)[:, -WINDOW:].contiguous()
                         for previous, added in zip(old, chunk))
                   for old, chunk in zip(self.contexts, new)]
            self.contexts = new
        else:
            self.contexts = new
        if self.start is None:
            self.start = start
        self.start = max(self.start, end - WINDOW)
        self.end = end
        if capture_timing:
            torch.cuda.synchronize(1)
            self.append_timings.append(time.perf_counter() - started)

    def propose(self, frontier, anchor, count, device_output=False):
        if frontier != self.end or self.start > max(0, frontier - WINDOW + 1):
            raise ValueError(f'incomplete committed DSpine context {self.start}:{self.end} for {frontier}')
        if not (0 <= anchor < VOCABULARY and 0 < count < 16):
            raise ValueError('invalid DSpine anchor or draft count')
        if self.profile:
            torch.cuda.synchronize(1)
            started = time.perf_counter()
        anchor_embedding = bf16(self.drafter.target.w8_rows('token_embedding', [anchor]))
        width = count + 1
        embeddings = torch.cat((anchor_embedding, self.mask))
        if self.graph is None:
            residual, stash = self.drafter.block(self.contexts, self.start, frontier, anchor,
                                                 width, embeddings)
        else:
            residual, stash = self.graph.propose(self.start, frontier, anchor, count, embeddings)
        self.rounds += 1
        self.max_width = max(self.max_width, width)
        if not self.profile:
            return self.drafter.refine(residual, stash, anchor, device_output=device_output)
        torch.cuda.synchronize(1)
        blocked = time.perf_counter()
        predictions = self.drafter.refine(residual, stash, anchor)
        ended = time.perf_counter()
        self.timings.append((blocked - started, ended - blocked))
        if len(self.timings) == 32:
            averages = np.asarray(self.timings[1:]).mean(axis=0) * 1000
            append = 1000 * np.mean(self.append_timings[1:]) if self.append_timings else 0
            print(f'DSpine proposal append/block/head+refine mean ms: {append:.3f}, {averages.tolist()}',
                  file=sys.stderr, flush=True)
        return predictions



class DeviceBuffer:
    def __init__(self, address, shape, typestr):
        self.__cuda_array_interface__ = {
            "version": 3, "shape": shape, "typestr": typestr,
            "data": (address, False), "strides": None,
        }


inline_session = None


@torch.inference_mode()
def inline_start(artifact, draft):
    global inline_session
    torch.set_num_threads(1)
    inline_session = Session(Drafter(Path(draft), Quasar(Path(artifact))))
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    torch.cuda.empty_cache()


@torch.inference_mode()
def inline_append(address, start, count, native_stream):
    stream = torch.cuda.ExternalStream(native_stream, device=HEAD_DEVICE)
    with torch.cuda.stream(stream):
        raw = torch.as_tensor(DeviceBuffer(address, (count, 25600), '<i2'), device=HEAD_DEVICE)
        inline_session.append_features(raw.view(torch.bfloat16), start)


def write_proposals(proposals, count, width, address):
    output = torch.as_tensor(DeviceBuffer(address, (width,), '<i4'), device=HEAD_DEVICE)
    if isinstance(proposals, torch.Tensor):
        output[:count].copy_(proposals, non_blocking=True)
        if count < width:
            output[count:].zero_()
        return
    if any(token < 0 or token >= VOCABULARY for token in proposals) or len(proposals) != count:
        raise ValueError('invalid DSpine proposal')
    output.copy_(torch.tensor(proposals + [0] * (width - count), dtype=torch.int32, device=HEAD_DEVICE))


@torch.inference_mode()
def inline_propose(frontier, anchor, count, width, address, native_stream):
    stream = torch.cuda.ExternalStream(native_stream, device=HEAD_DEVICE)
    with torch.cuda.stream(stream):
        proposals = inline_session.propose(frontier, anchor, count, device_output=True) if count else []
        write_proposals(proposals, count, width, address)


def receive(connection, size, eof=False):
    data = bytearray(size)
    remaining = memoryview(data)
    while remaining:
        count = connection.recv_into(remaining)
        if not count:
            if eof and len(remaining) == size:
                return None
            raise EOFError('incomplete DSpine request')
        remaining = remaining[count:]
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifact', type=Path)
    parser.add_argument('draft', type=Path)
    parser.add_argument('socket', type=Path)
    parser.add_argument('--requests', type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    drafter = Drafter(args.draft, Quasar(args.artifact))
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    torch.cuda.empty_cache()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(args.socket))
        try:
            server.listen(1)
            print('ready', flush=True)
            for _ in range(args.requests):
                connection, _ = server.accept()
                with connection:
                    session = Session(drafter)
                    while header := receive(connection, 16, eof=True):
                        operation, position, value, count = struct.unpack('<4i', header)
                        if operation == 1 and 0 < value <= 1024:
                            session.append(receive(connection, value * 25600 * 2), position, value)
                            connection.sendall(struct.pack('<i', value))
                        elif operation == 2:
                            predictions = session.propose(position, value, count)
                            connection.sendall(struct.pack(f'<{count}i', *predictions))
                        else:
                            raise ValueError('invalid DSpine request')
                    print(f'{session.rounds} live draft rounds, maximum width {session.max_width}', flush=True)
        finally:
            args.socket.unlink()


if __name__ == '__main__':
    with torch.inference_mode():
        main()
