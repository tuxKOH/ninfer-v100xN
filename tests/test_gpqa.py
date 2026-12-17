import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.v100.bench_gpqa import analyze, compare, PROFILES, SOURCE, qwen4_api_result, run_qwen4_api


def row(identifier, answer, prediction):
    return {'id': identifier, 'answer': answer, 'prediction': prediction,
        'correct': answer == prediction, 'truncated': False, 'parse_failed': not prediction,
        'thinking_ended': True, 'prompt_tokens': 85000, 'reused_tokens': 0,
        'output_tokens': 100, 'prefill_seconds': 64.0, 'decode_seconds': 1.0}


def report(profile, rows):
    return {'artifact': PROFILES[profile], 'profile': profile, 'runs': rows,
        'benchmark': 'GPQA-Diamond / 85K unrelated-code occupancy variant',
        'source': 'frozen-dataset', 'cases_path': 'frozen-cases', 'prompt_tokens': 85000,
        'capacity': 180000, 'kv': 'int8-group64', 'tp': 2, 'drafts': 4, 'chunk': 2560,
        'greedy': True, 'thinking': True, 'reasoning_effort': 'xhigh',
        'prefix_reuse': False, 'max_output_tokens': 32768}


class GpqaSummaryTest(unittest.TestCase):
    def test_paired_gain_loss_and_changed_wrong_answers(self):
        a = {i: row(i, 'A', p) for i, p in enumerate(['A', 'B', 'B', 'B'])}
        b = {i: row(i, 'A', p) for i, p in enumerate(['C', 'A', 'A', 'C'])}
        result = compare(a, b)
        self.assertEqual(result['paired_questions'], 4)
        self.assertEqual(result['reference_correct_candidate_wrong'], 1)
        self.assertEqual(result['reference_wrong_candidate_correct'], 2)
        self.assertEqual(result['delta_percentage_points'], 25)
        self.assertEqual(len(result['changed_answers']), 4)
        self.assertEqual(result['mcnemar_exact_two_sided_p'], 1)

    def test_truncation_is_in_full_score_and_separate_from_completed_answers(self):
        truncated = row(1, 'B', '')
        truncated.update(truncated=True, thinking_ended=False)
        data = {'default': report('default', [row(0, 'A', 'A'), truncated]),
            'long': report('long', [row(0, 'A', 'B')])}
        result = analyze(data, {0: 'A', 1: 'B'})
        self.assertFalse(result['complete'])
        self.assertEqual(result['common_questions'], 1)
        self.assertEqual(result['profiles']['default']['accuracy_percent'], 50)
        self.assertEqual(result['profiles']['default']['completed_answer_accuracy_percent'], 100)
        self.assertEqual(result['profiles']['default']['truncated'], 1)
        self.assertEqual(result['profiles']['default']['thinking_not_ended'], 1)

    def test_inconsistent_settings_or_scoring_are_rejected(self):
        data = {'default': report('default', [row(0, 'A', 'A')]),
            'long': report('long', [row(0, 'A', 'A')])}
        for mutate in (
            lambda d: d['long'].update(chunk=1024),
            lambda d: d['long']['runs'][0].update(correct=False),
            lambda d: d['long']['runs'].append(row(0, 'A', 'A')),
            lambda d: d['long']['runs'][0].update(reused_tokens=100),
        ):
            changed = copy.deepcopy(data)
            mutate(changed)
            with self.assertRaises(ValueError):
                analyze(changed, {0: 'A'})


def qwen4_response(content, *, reasoning='', reused_tokens=0):
    return {'model': 'qwen4-35b-a3b', 'choices': [{'finish_reason': 'stop',
        'message': {'content': content, 'reasoning_content': reasoning}}],
        'usage': {'prompt_tokens': 32, 'completion_tokens': 6,
            'prompt_tokens_details': {'cached_tokens': reused_tokens}}}


class Qwen4GpqaTest(unittest.TestCase):
    question = {'id': 31, 'domain': 'test', 'answer': 'B', 'prompt': 'question'}

    def test_explicit_retry_ids_keep_frozen_order_and_separate_results(self):
        questions = [dict(self.question, id=i) for i in reversed(range(198))]
        response = json.dumps(qwen4_response('ANSWER: B')).encode()
        with tempfile.TemporaryDirectory() as directory, patch(
            'urllib.request.urlopen', side_effect=lambda *a, **kw: io.BytesIO(response)
        ) as complete:
            root = Path(directory)
            frozen = root / 'questions.json'
            frozen.write_text(json.dumps({'questions': questions, 'source': SOURCE}))
            report = run_qwen4_api(root, 'http://127.0.0.1:16741/v1', 3,
                1048576, 1, frozen, enable_thinking=False, question_ids=[69, 147, 79])
            self.assertEqual(report['settings']['question_ids'], [147, 79, 69])
            self.assertEqual(report['summary']['expected'], 3)
            run_qwen4_api(root, 'http://127.0.0.1:16741/v1', 3,
                1048576, 1, frozen, enable_thinking=False, question_ids=[147, 69, 79])
            self.assertEqual(complete.call_count, 3)
            for ids in ([69, 69, 147], [69, 79], [69, 79, 198]):
                with self.assertRaises(ValueError):
                    run_qwen4_api(root, 'http://127.0.0.1:16741/v1', 3,
                        1048576, 1, frozen, enable_thinking=False, question_ids=ids)

    def test_no_thinking_disables_wire_reasoning_and_cannot_resume_thinking_run(self):
        response = json.dumps(qwen4_response('ANSWER: B')).encode()
        with tempfile.TemporaryDirectory() as directory, patch(
            'tools.v100.bench_gpqa.prepare_questions', return_value=[self.question]
        ), patch('urllib.request.urlopen', return_value=io.BytesIO(response)) as complete:
            root = Path(directory)
            report = run_qwen4_api(root, 'http://127.0.0.1:16731/v1', 1, 128000, 1,
                                   enable_thinking=False, thinking_budget=30000)
            body = json.loads(complete.call_args.args[0].data)
            self.assertIs(body['enable_thinking'], False)
            self.assertNotIn('reasoning_effort', body)
            self.assertEqual(body['messages'][0]['content'], self.question['prompt'])
            self.assertEqual(body['temperature'], 0)
            self.assertEqual(report['settings']['reasoning_effort'], 'off')
            self.assertIs(report['settings']['enable_thinking'], False)
            run_qwen4_api(root, 'http://127.0.0.1:16731/v1', 1, 128000, 1,
                          enable_thinking=False, thinking_budget=30000)
            with self.assertRaisesRegex(ValueError, 'resume configuration'):
                run_qwen4_api(root, 'http://127.0.0.1:16731/v1', 1, 128000, 1,
                              enable_thinking=True, thinking_budget=30000)
            complete.assert_called_once()

    def test_two_http_shards_cover_the_frozen_suite_once_and_resume_separately(self):
        questions = [dict(self.question, id=i) for i in reversed(range(198))]
        response = json.dumps(qwen4_response('ANSWER: B')).encode()
        with tempfile.TemporaryDirectory() as directory, patch(
            'urllib.request.urlopen', side_effect=lambda *args, **kwargs: io.BytesIO(response)
        ) as complete:
            root = Path(directory)
            frozen = root / 'questions.json'
            frozen.write_text(json.dumps({'questions': questions, 'source': SOURCE}))
            shards = []
            for index in range(2):
                output = root / str(index)
                output.mkdir()
                report = run_qwen4_api(output, 'http://127.0.0.1:16731/v1', 99,
                    128000, 1, frozen, thinking_budget=30000, shard_index=index, shard_count=2)
                self.assertEqual(report['settings']['question_ids'],
                                 [q['id'] for q in questions[index::2]])
                self.assertEqual(report['summary']['total'], 99)
                self.assertEqual(report['runs'][0]['usage']['completion_tokens'], 6)
                shards.append(set(report['settings']['question_ids']))
                run_qwen4_api(output, 'http://127.0.0.1:16731/v1', 99,
                    128000, 1, frozen, thinking_budget=30000, shard_index=index, shard_count=2)
                with self.assertRaisesRegex(ValueError, 'resume configuration'):
                    run_qwen4_api(output, 'http://127.0.0.1:16731/v1', 99,
                        128000, 1, frozen, thinking_budget=30000,
                        shard_index=1-index, shard_count=2)
            self.assertFalse(shards[0] & shards[1])
            self.assertEqual(shards[0] | shards[1], set(range(198)))
            self.assertEqual(complete.call_count, 198)

    def test_thinking_cap_cannot_reuse_results_from_a_different_budget(self):
        response = json.dumps(qwen4_response('ANSWER: B')).encode()
        with tempfile.TemporaryDirectory() as directory, patch(
            'tools.v100.bench_gpqa.prepare_questions', return_value=[self.question]
        ), patch('urllib.request.urlopen', return_value=io.BytesIO(response)) as complete:
            root = Path(directory)
            base = 'http://127.0.0.1:16731/v1'
            report = run_qwen4_api(root, base, 1, 128000, 1, thinking_budget=30000)
            self.assertEqual(json.loads(complete.call_args.args[0].data)['thinking_budget'], 30000)
            self.assertEqual(report['settings']['thinking_budget'], 30000)
            self.assertEqual(run_qwen4_api(root, base, 1, 128000, 1, thinking_budget=30000), report)
            for budget in (None, 31000):
                with self.subTest(budget=budget), self.assertRaisesRegex(ValueError, 'resume configuration'):
                    run_qwen4_api(root, base, 1, 128000, 1, thinking_budget=budget)
            complete.assert_called_once()

    def test_score_uses_answer_line_in_final_content_only(self):
        for text, prediction in (('Answer follows.\nANSWER: B.', 'B'), ('ANSWER: B\nmore', ''),
                                 ('ANSWER: b', ''), ('', '')):
            with self.subTest(text=text):
                response = qwen4_response(text, reasoning='ANSWER: B')
                result = qwen4_api_result(response, self.question, max_output=8, wall_seconds=0.5)
                self.assertEqual(result['prediction'], prediction)
                self.assertEqual(result['correct'], prediction == 'B')
        with self.assertRaisesRegex(ValueError, 'cold prompts'):
            qwen4_api_result(qwen4_response('ANSWER: B', reused_tokens=1), self.question, 8, 0.5)

    def test_truncated_answer_counts_wrong_even_with_a_matching_final_line(self):
        response = qwen4_response('ANSWER: B')
        response['choices'][0]['finish_reason'] = 'length'
        result = qwen4_api_result(response, self.question, 8, 0.5)
        self.assertEqual(result['prediction'], 'B')
        self.assertTrue(result['truncated'])
        self.assertFalse(result['correct'])

    def test_http_runs_the_frozen_subset_and_resumes_without_requests(self):
        questions = [self.question, dict(self.question, id=32, answer='C')]
        response = json.dumps(qwen4_response('ANSWER: B')).encode()
        with tempfile.TemporaryDirectory() as directory, patch(
            'tools.v100.bench_gpqa.prepare_questions', return_value=questions
        ), patch('urllib.request.urlopen', return_value=io.BytesIO(response)) as complete:
            root = Path(directory)
            base = 'http://127.0.0.1:16689/v1'
            report = run_qwen4_api(root, base, count=1, max_output=12, timeout=1)
            self.assertEqual(report['settings']['question_ids'], [31])
            self.assertEqual(report['settings']['reasoning_effort'], 'xhigh')
            self.assertEqual(report['summary']['correct'], 1)
            request = complete.call_args.args[0]
            self.assertEqual(request.full_url, base + '/chat/completions')
            body = json.loads(request.data)
            self.assertEqual(body['messages'], [{'role': 'user', 'content': 'question'}])
            self.assertEqual(body['reasoning_effort'], 'xhigh')
            self.assertEqual(body['temperature'], 0)
            self.assertTrue({'top_k', 'top_p', 'seed'}.isdisjoint(body))
            self.assertEqual(run_qwen4_api(root, base, 1, 12, 1), report)
            complete.assert_called_once()
            with self.assertRaisesRegex(ValueError, 'resume configuration'):
                run_qwen4_api(root, base, 2, 12, 1)
            with self.assertRaisesRegex(ValueError, 'fresh --root'):
                run_qwen4_api(root, base, 1, 128000, 1)
            legacy = copy.deepcopy(report)
            for key in ('sampling', 'top_k', 'top_p', 'seed'):
                del legacy['settings'][key]
            (root / 'qwen4-api.json').write_text(json.dumps(legacy))
            self.assertEqual(run_qwen4_api(root, base, 1, 12, 1), legacy)
            with self.assertRaisesRegex(ValueError, 'resume configuration'):
                run_qwen4_api(root, base, 1, 12, 1, sampling='checkpoint')
            complete.assert_called_once()

    def test_http_checkpoint_default_omits_wire_effort_and_separates_resumes(self):
        response = json.dumps(qwen4_response('ANSWER: B')).encode()
        base = 'http://127.0.0.1:6689/v1'
        with tempfile.TemporaryDirectory() as directory, patch(
            'tools.v100.bench_gpqa.prepare_questions', return_value=[self.question]
        ), patch('urllib.request.urlopen', return_value=io.BytesIO(response)) as complete:
            root = Path(directory)
            report = run_qwen4_api(root, base, 1, 12, 1, reasoning_effort='default')
            body = json.loads(complete.call_args.args[0].data)
            self.assertIs(body['enable_thinking'], True)
            self.assertNotIn('reasoning_effort', body)
            self.assertEqual(report['settings']['reasoning_effort'], 'default')
            self.assertEqual(json.loads((root / 'qwen4-api.json').read_text()), report)
            self.assertEqual(run_qwen4_api(root, base, 1, 12, 1, reasoning_effort='default'), report)
            for effort in ('low', 'xhigh'):
                with self.subTest(effort=effort), self.assertRaisesRegex(ValueError, 'resume configuration'):
                    run_qwen4_api(root, base, 1, 12, 1, reasoning_effort=effort)
            complete.assert_called_once()

    def test_http_checkpoint_samples_with_fixed_controls_for_every_question(self):
        questions = [self.question, dict(self.question, id=32)]
        response = json.dumps(qwen4_response('ANSWER: B')).encode()
        base = 'http://127.0.0.1:6689/v1'
        with tempfile.TemporaryDirectory() as directory, patch(
            'tools.v100.bench_gpqa.prepare_questions', return_value=questions
        ), patch('urllib.request.urlopen', side_effect=[io.BytesIO(response) for _ in questions]) as complete:
            root = Path(directory)
            report = run_qwen4_api(root, base, 2, 12, 1, reasoning_effort='default',
                                  sampling='checkpoint')
            expected = {'temperature': 1, 'top_k': 20, 'top_p': 0.95, 'seed': 42,
                        'presence_penalty': 0, 'frequency_penalty': 0}
            for call in complete.call_args_list:
                body = json.loads(call.args[0].data)
                self.assertEqual({key: body[key] for key in expected}, expected)
                self.assertNotIn('reasoning_effort', body)
            self.assertEqual({key: report['settings'][key] for key in expected}, expected)
            self.assertEqual(report['settings']['sampling'], 'checkpoint')
            self.assertEqual(report['settings']['question_ids'], [31, 32])
            self.assertEqual(report['summary']['correct'], 2)
            self.assertEqual(run_qwen4_api(root, base, 2, 12, 1, reasoning_effort='default',
                                          sampling='checkpoint'), report)
            with self.assertRaisesRegex(ValueError, 'resume configuration'):
                run_qwen4_api(root, base, 2, 12, 1, reasoning_effort='default')
            self.assertEqual(complete.call_count, 2)

    def test_frozen_suite_reports_truncation_without_grading_reasoning(self):
        questions = [dict(self.question, id=i) for i in reversed(range(198))]
        response = qwen4_response('', reasoning='ANSWER: B')
        response['choices'][0]['finish_reason'] = 'length'
        response['usage']['completion_tokens'] = 128000
        with tempfile.TemporaryDirectory() as directory, patch(
            'tools.v100.bench_gpqa.prepare_questions'
        ) as prepare, patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(response).encode())):
            root = Path(directory)
            frozen = root / 'questions.json'
            frozen.write_text(json.dumps({'questions': questions, 'source': SOURCE}))
            report = run_qwen4_api(root, 'http://127.0.0.1:16689/v1', 1, 128000, 1, frozen)
            self.assertEqual(report['settings']['question_ids'], [197])
            self.assertEqual(report['summary']['correct'], 0)
            self.assertEqual(report['summary']['misses'], [{'id': 197, 'answer': 'B', 'prediction': '',
                'finish_reason': 'length', 'output_tokens': 128000}])
            prepare.assert_not_called()


if __name__ == '__main__':
    unittest.main()
