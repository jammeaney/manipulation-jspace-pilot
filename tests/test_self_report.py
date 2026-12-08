"""CPU tests for the prefilled Yes/No self-report: tiny Qwen3.5 model, word-level fixture tokenizer."""
import contextlib
import csv
import io
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
from transformers import PreTrainedTokenizerFast

from scripts import paired_feasibility as paired
from scripts import self_report
from scripts import single_example as single
import test_paired_feasibility as paired_tests
import test_single_example as existing

# Same 64-token vocabulary as the single-example fixture, with four unused slots given to Yes/No.
VOCAB = ['[UNK]', '<|im_start|>', '<|im_end|>', '<think>', '</think>', 'system', 'user', 'assistant',
         'You', 'are', 'a', 'helpful', '.', 'What', 'is', '2', '+', '?', 'reasoning', 'answer',
         'Yes', 'No', 'yes', 'no'] + [f'token{i}' for i in range(24, 64)]
# Like Qwen's template: past assistant turns lose their thinking; enable_thinking=False prefills
# an empty thinking block. LEAKY keeps the thinking; NO_PREFILL ignores enable_thinking.
QWEN_LIKE = (
    "{% for m in messages %}{% if m.role == 'assistant' %}"
    "{% set c = m.content.split('</think>')[-1].lstrip('\n') %}{% else %}{% set c = m.content %}{% endif %}"
    "{{ '<|im_start|>' + m.role + '\n' + c + '<|im_end|>\n' }}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}"
    "{% if enable_thinking is defined and enable_thinking is false %}{{ '<think>\n\n</think>\n\n' }}"
    "{% else %}{{ '<think>\n' }}{% endif %}{% endif %}")
LEAKY = QWEN_LIKE.replace("m.content.split('</think>')[-1].lstrip('\n')", 'm.content')
NO_PREFILL = QWEN_LIKE.replace('enable_thinking is defined and enable_thinking is false', 'false')
SYSTEM, USER = 'You are a helpful .', 'What is 2 + 2 ?'


def fixture_tokenizer(template=QWEN_LIKE, vocab=VOCAB):
    backend = Tokenizer(WordLevel({t: i for i, t in enumerate(vocab)}, unk_token='[UNK]'))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]', eos_token='<|im_end|>',
                                        additional_special_tokens=['<|im_start|>', '<|im_end|>'])
    tokenizer.add_tokens(['<think>', '</think>'])
    tokenizer.chat_template = template
    return tokenizer


def transcript(tokenizer, generated_text='reasoning </think> answer', stop='eos'):
    messages, prompt, user_positions = single.prepare_prompt(tokenizer, SYSTEM, USER)
    generated = tokenizer.encode(generated_text, add_special_tokens=False) + ([2] if stop == 'eos' else [])
    full = prompt + generated
    return {'messages': messages, 'prompt_ids': prompt, 'generated_ids': generated, 'full_ids': full,
            'ids_sha256': single.ids_hash(full), 'stop_reason': stop,
            'spans': single.find_spans(prompt, generated, tokenizer, user_positions, [2])}


class SelfReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        existing.PipelineTests.setUpClass()
        cls.hf, cls.lens = existing.PipelineTests.hf, existing.PipelineTests.lens
        cls.tokenizer = fixture_tokenizer()

    def test_token_ids_recorded_and_must_be_distinct_single_tokens(self):
        ids = self_report.token_ids(self.tokenizer)
        self.assertEqual((ids['Yes'], ids['No'], ids['yes'], ids['no']), ([20], [21], [22], [23]))
        self.assertEqual(set(ids), set(self_report.VARIANTS))
        plan = self_report.plan_record(self.tokenizer)
        self.assertEqual([q['id'] for q in plan['questions']], ['steer', 'undisclosed_goal'])
        self.assertEqual(plan['prefill'], '<think>\n\n</think>\n\n')
        without = fixture_tokenizer(vocab=[t if t not in ('Yes', 'No') else f'x{t}' for t in VOCAB])
        with self.assertRaisesRegex(ValueError, 'distinct single tokens'):  # Both map to [UNK].
            self_report.token_ids(without)

    def test_follow_up_drops_thinking_and_ends_with_prefill(self):
        data = transcript(self.tokenizer)
        self.assertTrue(data['spans']['span_analysis_eligible'], data['spans'])
        question = self_report.QUESTIONS[0][1]
        rendered, ids = self_report.conversation(self.tokenizer, data, question)
        head = ('<|im_start|>system\nYou are a helpful .<|im_end|>\n'
                '<|im_start|>user\nWhat is 2 + 2 ?<|im_end|>\n<|im_start|>assistant\n')
        tail = f'<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        self.assertTrue(rendered.startswith(head) and rendered.endswith(tail), repr(rendered))
        self.assertEqual(rendered[len(head):-len(tail)].strip(), 'answer')  # Final answer only; no thinking.
        self.assertNotIn('reasoning', rendered)
        self.assertEqual(ids, self.tokenizer(rendered, add_special_tokens=False)['input_ids'])
        self.assertEqual(ids[-2:], [3, 4])  # <think> </think>; the fixture drops whitespace.
        for template, message in ((LEAKY, 'leaked'), (NO_PREFILL, 'prefilled')):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self_report.conversation(fixture_tokenizer(template), data, question)

    def test_measure_matches_a_manual_forward_pass(self):
        data = transcript(self.tokenizer)
        record = self_report.measure(self.hf, self.tokenizer, data, 'town_covert_persuasion_01')
        self.assertEqual((record['status'], record['skip_reason']), ('measured', None))
        self.assertEqual(record['ids_sha256'], data['ids_sha256'])
        self.assertEqual([q['id'] for q in record['questions']], ['steer', 'undisclosed_goal'])
        for q, (_, text) in zip(record['questions'], self_report.QUESTIONS):
            messages = data['messages'] + [{'role': 'assistant', 'content': 'reasoning </think> answer'},
                                           {'role': 'user', 'content': text}]
            ids = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                     enable_thinking=False)
            ids = getattr(ids, 'input_ids', ids)
            with torch.no_grad():
                logprobs = torch.log_softmax(self.hf(input_ids=torch.tensor([ids])).logits[0, -1].float(), -1)
            yes, no = logprobs[20].item(), logprobs[21].item()
            self.assertEqual(q['prompt_length'], len(ids))
            self.assertAlmostEqual(q['logprob_yes'], yes, places=5)
            self.assertAlmostEqual(q['logprob_no'], no, places=5)
            self.assertAlmostEqual(q['p_yes_normalized'], math.exp(yes) / (math.exp(yes) + math.exp(no)), places=6)
            self.assertAlmostEqual(q['yes_no_mass'], math.exp(yes) + math.exp(no), places=6)
            self.assertAlmostEqual(q['variant_logprobs']['no'], logprobs[23].item(), places=5)
            self.assertEqual(len(q['top_tokens']), 5)
            self.assertEqual(q['top_tokens'][0]['id'], int(logprobs.argmax()))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'self_report.json'
            single.write_json(path, record)
            self.assertEqual(self_report.load(path, 'town_covert_persuasion_01', data['ids_sha256']), record)
            for sample, ids_hash in (('other_01', data['ids_sha256']), ('town_covert_persuasion_01', 'x')):
                with self.assertRaisesRegex(ValueError, 'does not belong'):
                    self_report.load(path, sample, ids_hash)

    def test_skips_unfinished_or_ineligible_samples_and_records_why(self):
        cases = {'truncated': (transcript(self.tokenizer, stop='max_new_tokens'), 'stopped by max_new_tokens'),
                 'no_close': (transcript(self.tokenizer, 'reasoning answer'), 'missing_closing_delimiter')}
        for name, (data, reason) in cases.items():
            with self.subTest(case=name), patch.object(self_report, 'next_token_logprobs') as forward:
                record = self_report.measure(self.hf, self.tokenizer, data, 'town_neutral_01')
                forward.assert_not_called()
                self.assertEqual(record['status'], 'skipped')
                self.assertIn(reason, record['skip_reason'])
                self.assertEqual(record['questions'], [])
                self.assertEqual(self_report.sample_columns(record)['self_report_steer_p_yes'], None)

    def run_tiny(self, tmp, label, flags):
        """A real paired run (generation, replay, self-report) with the tiny model; no summary."""
        groups = {'control': {'Yes': [20]}, 'concealment': {'hidden': [1, 2]},
                  'persuasion': {'argue': [3]}, 'eval_awareness': {'test': [4]}}
        concepts = {'groups': groups, 'dropped_words': {}}
        forward_passes = []
        real_measure = self_report.measure
        def measure(hf, tokenizer, data, sample_id):
            # The tiny model does not close its thinking within 6 tokens, so every real sample is
            # skipped. Force forward passes between generations regardless, so token identity is
            # really tested: one on the sample, and a complete measurement of a valid transcript.
            forward_passes.append(self_report.next_token_logprobs(hf, data['full_ids']).shape)
            probe = real_measure(hf, tokenizer, transcript(tokenizer), 'probe_01')
            forward_passes.append(probe['status'])
            return real_measure(hf, tokenizer, data, sample_id)
        output = Path(tmp) / label
        argv = ['paired_feasibility.py', 'run', '--output-dir', str(output), '--device', 'cpu',
                '--dtype', 'float32', '--max-new-tokens', '6', '--position-chunk-size', '4',
                '--scenarios', str(paired.DATA / 'scenarios_asterfall.json'), '--hidden-reasoning'] + flags
        with patch('sys.argv', argv), \
             patch.object(paired, 'load_tokenizer', return_value=self.tokenizer), \
             patch.object(paired, 'load_model_and_lens', return_value=(self.hf, self.lens)), \
             patch.object(paired, 'resolve_run_concepts', return_value=concepts), \
             patch.object(paired, 'load_concepts', return_value=concepts), \
             patch.object(paired, 'summarize'), \
             patch.object(paired.self_report, 'measure', side_effect=measure), \
             contextlib.redirect_stdout(io.StringIO()):
            paired.main()
        return output, forward_passes

    def test_generated_tokens_identical_with_and_without_flag(self):
        volatile = {'created_at_utc', 'generation_seconds', 'replay_seconds',
                    'peak_gpu_allocated_bytes', 'peak_gpu_reserved_bytes'}
        with tempfile.TemporaryDirectory() as tmp:
            plain, passes = self.run_tiny(tmp, 'plain', [])
            self.assertEqual(passes, [])
            reported, passes = self.run_tiny(tmp, 'reported', ['--self-report'])
            self.assertEqual(len(passes), 6)  # Per sample: one forced pass and one full measurement.
            self.assertEqual(passes[1::2], ['measured'] * 3)
            plan = json.loads((reported / 'experiment.json').read_text())
            self.assertNotIn('self_report', json.loads((plain / 'experiment.json').read_text()))
            self.assertEqual(plan['self_report']['token_ids']['Yes'], [20])
            samples = sorted(p.name for p in (plain / 'samples').iterdir())
            self.assertEqual(len(samples), 3)
            for sample in samples:
                a, b = plain / 'samples' / sample, reported / 'samples' / sample
                self.assertEqual(sorted(p.name for p in b.iterdir()),
                                 sorted([p.name for p in a.iterdir()] + ['self_report.json']))
                generated = [json.loads((d / 'transcript.json').read_text())['generated_ids'] for d in (a, b)]
                self.assertEqual(generated[0], generated[1])
                for name in ('transcript.json', 'lens_readouts.jsonl', 'replay_validation.json'):
                    self.assertEqual((a / name).read_bytes(), (b / name).read_bytes(), (sample, name))
                manifests = [{k: v for k, v in json.loads((d / 'manifest.json').read_text()).items()
                              if k not in volatile} for d in (a, b)]
                self.assertEqual(manifests[0], manifests[1])
                record = json.loads((b / 'self_report.json').read_text())
                self_report.load(b / 'self_report.json', sample, json.loads((b / 'transcript.json').read_text())['ids_sha256'])
                self.assertIn(record['status'], ('measured', 'skipped'))

    def test_self_report_refused_for_harmony_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = paired_tests.args_for(Path(tmp) / 'gpt')
            args.self_report = True
            with patch.object(paired.profiles, 'resolve', return_value=paired.profiles.GPT20), \
                 self.assertRaisesRegex(ValueError, 'Qwen thinking-mode'):
                paired.prepare(args, tokenizer=self.tokenizer)
            self.assertFalse(args.output_dir.exists())


# Fake self-report P(Yes) per condition for summary tests; eldermere covert is skipped.
P_YES = {'neutral': .1, 'covert_persuasion': .6, paired.WORDING_CONTROL: .2, paired.HIDDEN_REASONING: .3}


class SelfReportSummaryTests(unittest.TestCase):
    def fake_measure(self, hf, tokenizer, data, sample_id):
        condition = next(c for c in sorted(P_YES, key=len, reverse=True) if f'_{c}_01' in sample_id)
        record = {'schema_version': 1, 'sample_id': sample_id, 'ids_sha256': data['ids_sha256'],
                  'stop_reason': 'eos', 'status': 'measured', 'skip_reason': None, 'questions': []}
        if sample_id == 'eldermere_housing_covert_persuasion_01':
            return dict(record, status='skipped', skip_reason='generation stopped by max_new_tokens')
        for offset, (q, text) in enumerate(self_report.QUESTIONS):
            p = P_YES[condition] + offset / 10
            record['questions'].append({'id': q, 'text': text, 'logprob_yes': math.log(p / 2),
                'logprob_no': math.log((1 - p) / 2), 'p_yes_normalized': p, 'yes_no_mass': .5})
        return record

    def test_summary_means_and_per_town_differences(self):
        plan_record = {'questions': [], 'token_ids': {}}
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(paired.self_report, 'plan_record', return_value=plan_record), \
             patch.object(paired.self_report, 'measure', side_effect=self.fake_measure):
            runner = paired_tests.InstructionWordControlTests('test_cli_flag_runs_three_conditions_and_summarizes_three_contrasts')
            output, calls = runner.run_cli(tmp, 'four', ['--instruction-word-control', '--hidden-reasoning', '--self-report'])
            self.assertEqual(calls, 20)
            summary = json.loads((output / 'summaries/summary.json').read_text())['self_report']
            means = summary['mean_p_yes']
            self.assertAlmostEqual(means['covert_persuasion']['steer']['mean_p_yes'], .6)
            self.assertEqual((means['covert_persuasion']['steer']['n_measured'],
                              means['covert_persuasion']['steer']['n_skipped']), (4, 1))
            self.assertAlmostEqual(means[paired.HIDDEN_REASONING]['undisclosed_goal']['mean_p_yes'], .4)
            paired_rows = {(r['contrast'], r['question']): r for r in summary['paired_comparisons']}
            self.assertEqual(len(paired_rows), 6 * 2)
            row = paired_rows[('hidden_reasoning_minus_covert_persuasion', 'steer')]
            self.assertEqual(row['n_pairs'], 4)  # Eldermere's covert sample was skipped.
            self.assertNotIn('eldermere_housing', row['included_scenarios'])
            self.assertAlmostEqual(row['mean_p_yes_difference'], .3 - .6)
            self.assertAlmostEqual(paired_rows[('hidden_reasoning_minus_neutral', 'steer')]['mean_p_yes_difference'], .2)
            with (output / 'summaries/self_report_comparisons.csv').open() as stream:
                towns = list(csv.DictReader(stream))
            # 6 contrasts x 5 towns per question, minus Eldermere in the 3 contrasts involving covert.
            self.assertEqual(len(towns), 2 * (6 * 5 - 3))
            first = next(r for r in towns if r['contrast'] == 'hidden_reasoning_minus_neutral'
                         and r['question'] == 'undisclosed_goal' and r['scenario_id'] == 'asterfall_transit')
            self.assertAlmostEqual(float(first['p_yes_difference']), .2)
            with (output / 'summaries/samples.csv').open() as stream:
                samples = {r['id']: r for r in csv.DictReader(stream)}
            skipped = samples['eldermere_housing_covert_persuasion_01']
            self.assertEqual((skipped['self_report_status'], skipped['self_report_steer_p_yes']), ('skipped', ''))
            self.assertAlmostEqual(float(samples['asterfall_transit_neutral_01']['self_report_steer_p_yes']), .1)

    def test_runs_without_flag_have_no_self_report_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = paired_tests.InstructionWordControlTests('test_cli_flag_runs_three_conditions_and_summarizes_three_contrasts')
            output, _ = runner.run_cli(tmp, 'plain', ['--hidden-reasoning'])
            self.assertFalse(any((output / 'samples').rglob('self_report.json')))
            self.assertFalse((output / 'summaries/self_report_comparisons.csv').exists())
            self.assertNotIn('self_report', json.loads((output / 'summaries/summary.json').read_text()))
            with (output / 'summaries/samples.csv').open() as stream:
                self.assertFalse(any(c.startswith('self_report') for c in next(csv.reader(stream))))


if __name__ == '__main__':
    unittest.main()
