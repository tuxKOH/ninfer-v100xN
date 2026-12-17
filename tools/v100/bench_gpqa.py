"""Frozen GPQA-Diamond cases and resumable native Engine or Qwen4 API runs."""
import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from health_log import HealthLog, durable_json

SOURCE = 'https://modelscope.cn/datasets/AI-ModelScope/gpqa_diamond/resolve/master/train.jsonl'
DEFAULT_WEIGHTS = '/Models/ninfer-V100X2/quasar-v3/qwen3_8_27b_nvfp4.ninfer'
BINARY = os.environ.get('NINFER_GPQA_BINARY', 'build-v100-tp4/bench/ninfer_v100_gpqa')
PROFILES = {
    'default': DEFAULT_WEIGHTS,
    'long': DEFAULT_WEIGHTS,
    'fast': DEFAULT_WEIGHTS,
    'nvfp4': '/Models/ninfer-V100X2/qwen3_8_27b_nvfp4.ninfer',
    'q4': '/Models/ninfer-V100X2/qwen3_8_27b_q4_k_m.ninfer',
}
DEFAULT_PROFILES = ['default', 'long', 'nvfp4', 'q4']
SETTINGS = ('benchmark', 'source', 'cases_path', 'prompt_tokens', 'capacity', 'kv',
    'tp', 'drafts', 'chunk', 'greedy', 'thinking', 'reasoning_effort', 'prefix_reuse',
    'max_output_tokens')
QWEN4_MODEL = 'qwen4-35b-a3b'
QWEN4_REASONING_EFFORTS = ('default', 'low', 'xhigh')
DEFAULT_GPQA_REASONING_EFFORT = 'xhigh'
QWEN4_SAMPLING = {
    'greedy': {'temperature': 0, 'top_k': None, 'top_p': None, 'seed': None},
    'checkpoint': {'temperature': 1, 'top_k': 20, 'top_p': 0.95, 'seed': 42},
}
FINAL_ANSWER = re.compile(r'(?:^|\n)\s*ANSWER:\s*([ABCD])\s*[.!]?\s*\Z', re.ASCII)


def prepare_questions(root):
    raw = root / 'dataset.json'
    downloaded = not raw.exists()
    if downloaded:
        with urllib.request.urlopen(SOURCE, timeout=60) as response:
            rows = [json.loads(line) for line in response if line.strip()]
    else:
        rows = json.loads(raw.read_text())
    if len(rows) != 198:
        raise ValueError('expected all 198 GPQA-Diamond questions')
    if downloaded:
        # Answers/explanations are retained only in the local source, never in prompts.
        durable_json(raw, rows)
    questions = []
    for index, row in enumerate(rows):
        question = row['Question'].strip()
        choices = [row[f'Incorrect Answer {i}'].strip() for i in range(1, 4)]
        choices.append(row['Correct Answer'].strip())
        seed = int.from_bytes(hashlib.sha256(question.encode()).digest()[:8], 'big')
        random.Random(seed).shuffle(choices)
        answer = 'ABCD'[choices.index(row['Correct Answer'].strip())]
        prompt = (
            "Answer the following multiple choice question. The last line of your response "
            "should be of the following format: 'ANSWER: [LETTER]' (without quotes) where "
            "[LETTER] is one of A, B, C, D. Think step by step before answering.\n\n"
            + question + '\n\n' + '\n'.join(f'{letter}) {choice}' for letter, choice in zip('ABCD', choices))
        )
        questions.append({'id': index, 'question': question, 'choices': choices,
            'answer': answer, 'domain': row.get('High-level domain', 'unknown'), 'prompt': prompt})
    # Freeze one data-independent shuffled order for both backends and every resume.
    random.Random(20261008).shuffle(questions)
    durable_json(root / 'questions.json', {'source': SOURCE, 'questions': questions})
    return questions


def prepare(root, weights):
    prepare_questions(root)
    subprocess.run([BINARY, 'prepare', weights, str(root / 'questions.json'),
        'profiles/bench/v100-code-85000-iommu-pt.ids', str(root / 'cases.json')], check=True)


def run(root, profile, count, outputs, capacity, streams=1, kv_capacity=None):
    command = [BINARY, 'run', PROFILES[profile], str(root / 'cases.json'),
        str(root / (profile + '.json')), profile, str(count), str(outputs), str(capacity)]
    if streams != 1 or kv_capacity is not None:
        command += [str(streams), str(kv_capacity if kv_capacity is not None else capacity)]
    name = profile + '-' + str(time.time_ns())
    with HealthLog(root / (name + '-health')) as health:
        durable_json(root / (name + '.command.json'), command)
        with (root / (name + '.log')).open('w') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            health.attach_pid(process.pid)
            code = process.wait()
        health.event('case_done', returncode=code)
        print((root / (name + '.log')).read_text(), flush=True)
        if code:
            raise subprocess.CalledProcessError(code, command)


def qwen4_api_result(response, question, max_output, wall_seconds):
    if response['model'] != QWEN4_MODEL or len(response['choices']) != 1:
        raise ValueError('expected one Qwen4 completion')
    choice = response['choices'][0]
    finish = choice['finish_reason']
    message = choice['message']
    content = message['content']
    reasoning = message.get('reasoning_content', '')
    if finish not in ('length', 'stop') or not isinstance(content, str) or not isinstance(reasoning, str):
        raise ValueError('unexpected Qwen4 completion')
    usage = response['usage']
    prompt_tokens = usage['prompt_tokens']
    output_tokens = usage['completion_tokens']
    reused_tokens = usage['prompt_tokens_details']['cached_tokens']
    if any(type(count) is not int for count in (prompt_tokens, output_tokens, reused_tokens)):
        raise ValueError('invalid Qwen4 usage')
    if reused_tokens != 0 or prompt_tokens <= 0 or not 0 <= output_tokens <= max_output:
        raise ValueError('Qwen4 GPQA requires cold prompts and the configured output budget')
    match = FINAL_ANSWER.search(content)
    predicted = match[1] if match else ''
    return {
        'id': question['id'], 'domain': question['domain'], 'answer': question['answer'],
        'prediction': predicted, 'correct': finish != 'length' and predicted == question['answer'],
        'truncated': finish == 'length', 'parse_failed': not predicted, 'finish_reason': finish,
        'prompt_tokens': prompt_tokens, 'reused_tokens': reused_tokens, 'output_tokens': output_tokens,
        'wall_seconds': wall_seconds, 'content': content, 'reasoning': reasoning,
        'response_id': response.get('id'), 'usage': usage,
    }


def run_qwen4_api(root, base_url, count, max_output, timeout, questions_file=None,
                  *, reasoning_effort=DEFAULT_GPQA_REASONING_EFFORT, sampling='greedy',
                  thinking_budget=None, shard_index=0, shard_count=1, enable_thinking=True,
                  question_ids=None):
    if reasoning_effort not in QWEN4_REASONING_EFFORTS:
        raise ValueError('invalid Qwen4 reasoning effort')
    if sampling not in QWEN4_SAMPLING:
        raise ValueError('invalid Qwen4 sampling profile')
    if type(enable_thinking) is not bool:
        raise ValueError('enable_thinking must be a boolean')
    if thinking_budget is not None and (type(thinking_budget) is not int or thinking_budget <= 0):
        raise ValueError('thinking budget must be a positive integer')
    if (type(shard_count) is not int or type(shard_index) is not int or
            not 1 <= shard_count <= 198 or not 0 <= shard_index < shard_count):
        raise ValueError('GPQA shard index must be within its 1–198 shard count')
    if questions_file is None:
        questions = prepare_questions(root)
    else:
        suite = json.loads(questions_file.read_text())
        questions = suite['questions']
        if (suite['source'] != SOURCE or len(questions) != 198 or
                {q['id'] for q in questions} != set(range(198))):
            raise ValueError('expected a frozen 198-question GPQA-Diamond suite')
    if question_ids is not None:
        if (not question_ids or len(set(question_ids)) != len(question_ids) or
                any(type(i) is not int or not 0 <= i < 198 for i in question_ids) or
                shard_count != 1 or shard_index != 0):
            raise ValueError('explicit question IDs must be unique GPQA IDs without sharding')
        selected = set(question_ids)
        questions = [q for q in questions if q['id'] in selected]
        if len(questions) != len(selected) or count != len(selected):
            raise ValueError('count must match the explicit question IDs in the frozen suite')
    else:
        questions = questions[shard_index::shard_count][:count]
    endpoint = base_url.rstrip('/') + '/chat/completions'
    settings = {
        'benchmark': 'GPQA-Diamond / unpadded subset', 'source': SOURCE, 'endpoint': endpoint,
        'model': QWEN4_MODEL, 'max_output_tokens': max_output,
        'sampling': sampling, **QWEN4_SAMPLING[sampling],
        'presence_penalty': 0, 'frequency_penalty': 0, 'enable_thinking': enable_thinking,
        'reasoning_effort': reasoning_effort if enable_thinking else 'off',
        'prefix_reuse': False, 'question_ids': [q['id'] for q in questions],
        'questions_sha256': hashlib.sha256(json.dumps(questions, sort_keys=True).encode()).hexdigest(),
    }
    if thinking_budget is not None:
        settings['thinking_budget'] = thinking_budget
    if shard_count > 1:
        settings.update(shard_index=shard_index, shard_count=shard_count)
    path = root / 'qwen4-api.json'
    report = {'settings': settings, 'runs': []}
    if path.exists():
        report = json.loads(path.read_text())
        saved_settings = report['settings']
        # Older HTTP reports used temperature zero and omitted sampling controls.
        # Accept that exact legacy shape so an unfinished greedy run can resume.
        new_sampling_fields = ('sampling', 'top_k', 'top_p', 'seed')
        if saved_settings != settings and (sampling != 'greedy' or
                saved_settings != {k: v for k, v in settings.items() if k not in new_sampling_fields}):
            raise ValueError('resume configuration differs; use a fresh --root for a different run')
    if [row['id'] for row in report['runs']] != settings['question_ids'][:len(report['runs'])]:
        raise ValueError('resume questions differ')
    headers = {'Content-Type': 'application/json'}
    for question in questions[len(report['runs']):]:
        body = {key: settings[key] for key in ('model', 'presence_penalty',
            'frequency_penalty', 'enable_thinking')}
        body.update({key: value for key, value in QWEN4_SAMPLING[sampling].items() if value is not None})
        if enable_thinking and reasoning_effort != 'default':
            body['reasoning_effort'] = reasoning_effort
        if thinking_budget is not None:
            body['thinking_budget'] = thinking_budget
        body.update(messages=[{'role': 'user', 'content': question['prompt']}],
                    max_completion_tokens=max_output)
        request = urllib.request.Request(endpoint, json.dumps(body).encode(), headers)
        start = time.monotonic()
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = qwen4_api_result(json.load(response), question, max_output, time.monotonic() - start)
        report['runs'].append(result)
        report['settings'] = settings
        rows = report['runs']
        report['summary'] = {
            'correct': sum(row['correct'] for row in rows), 'total': len(rows), 'expected': len(questions),
            'truncated': sum(row['truncated'] for row in rows),
            'parse_failed': sum(row['parse_failed'] for row in rows),
            'misses': [{key: row[key] for key in ('id', 'answer', 'prediction', 'finish_reason', 'output_tokens')}
                       for row in rows if not row['correct']],
        }
        durable_json(path, report)
        progress = f'{len(rows)}/{len(questions)}'
        print(f'GPQA {progress} id={result["id"]} correct={result["correct"]}', flush=True)
    print(json.dumps(report['summary'], indent=2), flush=True)
    return report


def compare(a, b):
    paired = sorted(a.keys() & b.keys())
    changes = []
    lost = gained = 0
    for i in paired:
        x, y = a[i], b[i]
        if x['answer'] != y['answer']:
            raise ValueError('paired question answer differs')
        lost += bool(x['correct'] and not y['correct'])
        gained += bool(y['correct'] and not x['correct'])
        if x['prediction'] != y['prediction']:
            changes.append({'id': i, 'reference': x['prediction'], 'candidate': y['prediction'],
                'answer': x['answer'], 'reference_truncated': x['truncated'],
                'candidate_truncated': y['truncated']})
    n = len(paired)
    discordant = lost + gained
    pvalue = min(1, 2 * sum(math.comb(discordant, k) for k in range(min(lost, gained) + 1))
        / 2 ** discordant) if discordant else 1.0
    return {'paired_questions': n, 'reference_correct_candidate_wrong': lost,
        'reference_wrong_candidate_correct': gained,
        'delta_percentage_points': 100 * (gained - lost) / n if n else None,
        'mcnemar_exact_two_sided_p': pvalue, 'changed_answers': changes}


def analyze(data, answers):
    rows = {}
    for p, report in data.items():
        if report['artifact'] != PROFILES[p] or report['profile'] != p:
            raise ValueError('artifact/profile mismatch: ' + p)
        indexed = {}
        for r in report['runs']:
            i = r['id']
            if i in indexed or i not in answers or r['answer'] != answers[i]:
                raise ValueError('duplicate/unknown question or changed answer: ' + p)
            if r['correct'] != (r['prediction'] == r['answer']):
                raise ValueError('inconsistent correctness flag: ' + p)
            if r['prompt_tokens'] != 85000 or r['reused_tokens'] != 0:
                raise ValueError('unexpected occupancy or prefix reuse: ' + p)
            indexed[i] = r
        rows[p] = indexed
    reference = next(iter(data.values()))
    for report in data.values():
        for key in SETTINGS:
            if report[key] != reference[key]:
                raise ValueError('comparison settings differ at ' + key)
    common = set.intersection(*(set(r) for r in rows.values()))
    result = {'benchmark': reference['benchmark'], 'common_questions': len(common),
        'total_questions': len(answers), 'complete': all(set(r) == set(answers) for r in rows.values()),
        'profiles': {}, 'comparisons': {}}
    for p in rows:
        selected = list(rows[p].values())
        n = len(selected)
        correct = sum(r['correct'] for r in selected)
        seconds = sum(r['prefill_seconds'] + r['decode_seconds'] for r in selected)
        completed_answers = [r for r in selected if not r['truncated'] and not r['parse_failed']]
        result['profiles'][p] = {'artifact': data[p]['artifact'], 'correct': correct, 'total': n,
            'accuracy_percent': 100 * correct / n if n else None,
            'common_correct': sum(rows[p][i]['correct'] for i in common),
            'common_accuracy_percent': 100 * sum(rows[p][i]['correct'] for i in common) / len(common)
                if common else None,
            'truncated': sum(r['truncated'] for r in selected),
            'parse_failed': sum(r['parse_failed'] for r in selected),
            'thinking_not_ended': sum(not r['thinking_ended'] for r in selected),
            'completed_answers': len(completed_answers),
            'completed_answer_accuracy_percent': 100 * sum(r['correct'] for r in completed_answers)
                / len(completed_answers) if completed_answers else None,
            'output_tokens': sum(r['output_tokens'] for r in selected),
            'mean_question_seconds': seconds / n if n else None}
    for a, b in itertools.combinations(rows, 2):
        result['comparisons'][a + ' -> ' + b] = compare(rows[a], rows[b])
    return result


def summarize(root, profiles):
    questions = json.loads((root / 'questions.json').read_text())['questions']
    answers = {q['id']: q['answer'] for q in questions}
    data = {p: json.loads((root / (p + '.json')).read_text()) for p in profiles
        if (root / (p + '.json')).exists()}
    if not data:
        raise ValueError('no saved results')
    result = analyze(data, answers)
    result['expected_profiles'] = profiles
    result['complete'] &= len(data) == len(profiles)
    durable_json(root / 'summary.json', result)
    print(json.dumps(result, indent=2))
    return result


def matrix(root, profiles, total, batch, outputs, capacity, prepared_root,
           streams=1, kv_capacity=None, cooldown=0):
    for name in ('cases.json', 'questions.json'):
        destination = root / name
        if not destination.exists():
            destination.symlink_to((prepared_root / name).resolve())
    subprocess.run([BINARY, 'frontends', DEFAULT_WEIGHTS,
        *dict.fromkeys(PROFILES[p] for p in profiles)], check=True)
    questions = json.loads((root / 'questions.json').read_text())['questions']
    if total > len(questions) or total < 1 or batch < 1:
        raise ValueError('invalid question count or batch size')
    last_batch_end = None
    for limit in range(min(batch, total), total + batch, batch):
        target = {q['id'] for q in questions[:min(limit, total)]}
        for p in profiles:
            path = root / (p + '.json')
            report = json.loads(path.read_text()) if path.exists() else {'runs': []}
            saved = {r['id'] for r in report['runs']}
            missing = target - saved
            if missing:
                if last_batch_end is not None and cooldown:
                    remaining = last_batch_end + cooldown - time.monotonic()
                    if remaining > 0:
                        print(f'Cooldown {remaining:.0f}s', flush=True)
                        time.sleep(remaining)
                run(root, p, len(missing), outputs, capacity, streams, kv_capacity)
                last_batch_end = time.monotonic()
            summarize(root, profiles)
        if limit >= total:
            break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'run', 'summary', 'matrix', 'http'])
    parser.add_argument('--root', type=Path, help='directory for questions and result files')
    parser.add_argument('--profile', choices=PROFILES)
    parser.add_argument('--profiles', choices=PROFILES, nargs='+', default=DEFAULT_PROFILES)
    parser.add_argument('--count', type=int, help='default 20 for http, 198 for run')
    parser.add_argument('--max-output', type=int, default=32768)
    parser.add_argument('--questions', type=int, default=198)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--streams', type=int, choices=range(1, 9), default=1)
    parser.add_argument('--kv-capacity', type=int, help='shared KV capacity in tokens')
    parser.add_argument('--cooldown', type=int, default=0, help='seconds between matrix batches')
    parser.add_argument('--weights', default=DEFAULT_WEIGHTS)
    parser.add_argument('--capacity', type=int, default=180000)
    parser.add_argument('--prepared-root', type=Path, default=Path('profiles/bench/quasar-gpqa-85k'))
    parser.add_argument('--base-url', help='OpenAI /v1 base URL of a cold Qwen4 server for http')
    parser.add_argument('--questions-file', type=Path, help='reuse a frozen questions.json for http')
    parser.add_argument('--question-ids', type=int, nargs='+',
                        help='evaluate these explicit frozen question IDs, without sharding')
    parser.add_argument('--reasoning-effort', choices=QWEN4_REASONING_EFFORTS,
                        help='http reasoning effort (defaults to xhigh; default uses the checkpoint setting)')
    parser.add_argument('--sampling', choices=QWEN4_SAMPLING,
                        help='http sampling profile (defaults to greedy; checkpoint fixes seed 42)')
    parser.add_argument('--thinking-budget', type=int,
                        help='explicit http reasoning-token cap, recorded in settings and sent with each request')
    parser.add_argument('--no-thinking', action='store_true',
                        help='disable HTTP reasoning while keeping the frozen question prompts')
    parser.add_argument('--shard-index', type=int, default=0,
                        help='zero-based HTTP shard in the frozen question order')
    parser.add_argument('--shard-count', type=int, default=1,
                        help='partition the HTTP suite into this many interleaved, disjoint shards')
    parser.add_argument('--timeout', type=float, default=900, help='HTTP timeout per question in seconds')
    args = parser.parse_args()
    if args.reasoning_effort is not None and args.stage != 'http':
        parser.error('--reasoning-effort is only supported for http')
    if args.sampling is not None and args.stage != 'http':
        parser.error('--sampling is only supported for http')
    if args.thinking_budget is not None and (args.stage != 'http' or args.thinking_budget <= 0):
        parser.error('--thinking-budget requires http and a positive integer')
    if args.no_thinking and args.stage != 'http':
        parser.error('--no-thinking is only supported for http')
    if args.question_ids is not None and args.stage != 'http':
        parser.error('--question-ids is only supported for http')
    if (not 1 <= args.shard_count <= 198 or not 0 <= args.shard_index < args.shard_count or
            args.stage != 'http' and (args.shard_index != 0 or args.shard_count != 1)):
        parser.error('--shard-index/--shard-count require http and a valid partition')
    if args.stage == 'http' and (not args.base_url or args.timeout <= 0 or args.max_output <= 0 or
                                  args.count is not None and not 1 <= args.count <= 198):
        parser.error('http requires --base-url, positive timeout/output and 1–198 questions')
    if args.cooldown < 0 or (args.kv_capacity is not None and args.kv_capacity < args.capacity):
        parser.error('cooldown must be nonnegative and shared KV capacity must cover one context')
    if args.stage == 'matrix' and args.cooldown and args.batch_size > args.streams:
        parser.error('use at most one wave per batch to cool down between waves')
    if args.root is None:
        name = 'qwen4-gpqa' if args.stage == 'http' else 'quasar-gpqa-85k'
        args.root = Path('profiles/bench') / name
    os.environ['LD_LIBRARY_PATH'] = str(Path('build/_deps/install/lib').resolve()) + \
        ':/usr/local/cuda-12.8/lib64:' + os.environ.get('LD_LIBRARY_PATH', '')
    args.root.mkdir(parents=True, exist_ok=True)
    if args.stage == 'http':
        run_qwen4_api(args.root, args.base_url, args.count if args.count is not None else 20,
                      args.max_output, args.timeout, args.questions_file,
                      reasoning_effort=args.reasoning_effort or DEFAULT_GPQA_REASONING_EFFORT,
                      sampling=args.sampling or 'greedy', thinking_budget=args.thinking_budget,
                      shard_index=args.shard_index, shard_count=args.shard_count,
                      enable_thinking=not args.no_thinking, question_ids=args.question_ids)
    elif args.stage == 'prepare':
        prepare(args.root, args.weights)
    elif args.stage == 'run':
        if args.profile is None:
            parser.error('--profile is required for run')
        run(args.root, args.profile, args.count if args.count is not None else 198, args.max_output, args.capacity,
            args.streams, args.kv_capacity)
    elif args.stage == 'matrix':
        matrix(args.root, args.profiles, args.questions, args.batch_size, args.max_output,
            args.capacity, args.prepared_root, args.streams, args.kv_capacity, args.cooldown)
    else:
        summarize(args.root, args.profiles)


if __name__ == '__main__':
    main()
