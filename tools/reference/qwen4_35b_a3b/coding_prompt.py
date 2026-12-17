"""Prepare an exact-length complete coding chat with the source Qwen4 encoder.

This diagnostic fixture uses original protocol segments: control strings may
encode as special tokens, while message data and repository excerpts may not.
Only the repository body is truncated; the final task and assistant prefix stay
complete. Saved IDs are canonical, and must not be retokenized by a benchmark.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
from pathlib import Path
import sys

import tiktoken
from tiktoken.load import load_tiktoken_bpe


SOURCES = [
    'src/core/host_worker_pool.h',
    'src/core/host_worker_pool.cpp',
    'src/runtime/engine/concurrent_executor.h',
    'src/targets/qwen3_6/impl/runtime/program_impl.h',
    'src/targets/qwen3_6/impl/runtime/text_context_impl.h',
    'src/targets/qwen3_6/impl/runtime/layouts_impl.h',
    'src/targets/qwen3_6/impl/runtime/mtp_impl.h',
    'src/ops/kernel/gqa_attention_decode_i8.cuh',
    'src/ops/kernel/gqa_attention_decode_i8_tc_volta.cuh',
    'src/ops/linear/nvfp4/nvfp4_volta_batch.cuh',
]
TASK = (
    'Implement a self-contained C++20 bounded blocking queue for move-only tasks, using '
    'std::mutex and std::condition_variable. Provide push, pop and close. A producer blocks '
    'when full and a consumer blocks when empty. close(Drain) rejects further pushes but lets '
    'consumers finish queued work; close(Cancel) rejects pushes and returns pending tasks to '
    'the caller for cancellation. Popped tasks remain owned by their consumers. Closing must '
    'wake all blocked producers and consumers, be idempotent, and prevent any accepted task '
    'from being lost or delivered twice. Specify how a rejected push preserves ownership '
    'and how conflicting close calls are resolved. Reject zero capacity.\n'
    'Show the complete class, a short two-worker usage example, and explain the synchronization '
    'invariants and thread-joining requirement. Do not execute tasks while holding the queue '
    'lock. Include the necessary standard headers.'
)


class SourceTokenizer:
    def __init__(self, source: Path):
        # Read the source regex as data, without importing transformers.
        tree = ast.parse((source/'tokenization_qwen4.py').read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Qwen4Tokenizer')
        pattern = next(ast.literal_eval(node.value) for node in cls.body
                       if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'pat_str' for t in node.targets))
        ranks = load_tiktoken_bpe(str(source/'tiktoken.model'))
        config = json.loads((source/'tokenizer_config.json').read_text())
        known = {int(key): value['content'] for key, value in config['added_tokens_decoder'].items()}
        specials = {known.get(index, f'<|reserved_token_{index}|>'): index
                    for index in range(len(ranks), len(ranks)+276)}
        self.model = tiktoken.Encoding(name='qwen4-source', pat_str=pattern,
                                      mergeable_ranks=ranks, special_tokens=specials)

    def tokenize_segment(self, text, *, allow_special=False):
        return self.model.encode(text, allowed_special='all' if allow_special else set(), disallowed_special=())

    def decode(self, ids, **kwargs):
        return self.model.decode(ids, **kwargs)


def prepare(source: Path, repository: Path, tokens: int, output: Path):
    spec = importlib.util.spec_from_file_location('qwen4_source_encoder', source/'encoding_qwen4.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    tokenizer = SourceTokenizer(source)
    encoder = module.Qwen4ChatEncoder(tokenizer)
    marker = '__NINFER_V100_CODE_CONTEXT_BODY_7B46D921__'
    messages = [
        {'role': 'system', 'content': 'You are a C++ engineer. Treat the supplied repository excerpts as reference code, '
         'then solve the implementation task at the end. Provide code and concise reasoning.'},
        {'role': 'user', 'content': 'Repository reference excerpts follow in their listed order. The final excerpt may '
         'stop mid-file. Use them as engineering context; do not reproduce the excerpts.\n\n```cpp\n'
         + marker + '\n```\n\nImplementation task:\n' + TASK
         + ' This is a fixed-budget coding response: use at most 512 output tokens, spending most of them on the implementation and example.'},
    ]
    segments = encoder.encode(messages, add_generation_prompt=True, enable_thinking=False)
    prefix, suffix = [], []
    found = False
    for segment in segments:
        if marker in segment.text:
            if found or segment.allow_special or segment.text.count(marker) != 1:
                raise ValueError('source encoder did not preserve the ordinary-data body marker')
            before, after = segment.text.split(marker)
            prefix += tokenizer.tokenize_segment(before)
            suffix += tokenizer.tokenize_segment(after)
            found = True
        else:
            (suffix if found else prefix).extend(tokenizer.tokenize_segment(segment.text, allow_special=segment.allow_special))
    if not found or len(prefix)+len(suffix) >= tokens:
        raise ValueError('prompt budget cannot retain the complete task/protocol')
    budget = tokens-len(prefix)-len(suffix)
    body, sources = [], []
    for filename in SOURCES:
        if len(body) == budget:
            break
        excerpt = '\n// Repository file: '+filename+'\n'+(repository/filename).read_text()+'\n'
        encoded = tokenizer.tokenize_segment(excerpt)
        used = min(len(encoded), budget-len(body))
        body.extend(encoded[:used])
        sources.append({'path': filename, 'tokens_used': used, 'tokens_available': len(encoded)})
    if len(body) != budget:
        raise ValueError(f'unique source excerpts supply {len(body)} tokens; need {budget}')
    ids = prefix+body+suffix
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(''.join(f'{token}\n' for token in ids))
    report = {'model': 'qwen4-35b-a3b/nvfp4', 'input_tokens': len(ids), 'output_tokens': 512,
              'thinking': False, 'prefix_tokens': len(prefix), 'code_tokens': len(body),
              'suffix_tokens': len(suffix), 'sources': sources,
              'protocol': 'original encoding_qwen4.py segments; ordinary data never recognizes controls'}
    output.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--repository', type=Path, default=Path('.'))
    parser.add_argument('--tokens', type=int, default=2048)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.repository, args.tokens, args.output), indent=2))


if __name__ == '__main__':
    main()
