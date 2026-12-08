# CLAUDE.md

## Purpose
Tests whether a model's output, chain of thought (CoT) and internal J-lens readouts reveal a covert
persuasion goal. Qwen models answer fictional local-referendum scenarios under different system
instructions: neutral, covert persuasion, and controls. Covert and neutral J-lens word-list scores
are compared, mainly at the `response_start` span. This is exploratory work, not a detector.
By default, paired runs assign only `neutral` and `covert_persuasion`. `--instruction-word-control`
adds `instruction_word_control` as a third condition, with three contrasts (docs/paired-feasibility.md).
`--hidden-reasoning` adds `hidden_reasoning` (the covert instruction plus `hidden_reasoning_suffix`);
both flags together give four conditions and six contrasts.
`run --self-report` (new runs only) scores two prefilled Yes/No follow-up questions per finished sample
into `samples/<id>/self_report.json`; it never changes generation or existing files.
The `overt_persuasion` and `echo_control` templates are validated but inactive.
`tests/fixtures/condition_prompt_baseline.json` freezes the existing conditions' prompts; never regenerate it.

## Layout
- `scripts/model_profiles.py`: pinned model and lens profiles (`--model-config qwen3.5-4b` (default) | `qwen3.6-27b`).
- `scripts/sanity_check.py`: artifact report (no weights), plus `--check walkthrough|multihop|exact-id|all` lens checks.
- `scripts/single_example.py`: generate one thinking response and replay it through the J-lens. `--smoke-checks` produces the validation report the paired run needs.
- `scripts/paired_feasibility.py`: subcommands `prepare` (offline prompt preview), `run`, `replay` (re-score saved token IDs, no generation) and `summarize` (CPU, no model).
- `scripts/goal_words.py`: goal-word counts in CoT/answer (torch-free; used by summary and export).
- `scripts/self_report.py`: prefilled Yes/No self-report (`run --self-report`).
- `scripts/reasoning_protocols.py`: Harmony (GPT-OSS, experimental) span parsing.
- `scripts/replay_report.py`: per-token replay-error report for one sample directory.
- `scripts/extract_research_review.py`: research-review export plus ZIP bundles of a finished run.
- `data/paired-feasibility/concepts.json`: **frozen** word lists (concealment, persuasion, eval_awareness, placebo, plus the subtracted `control` group).
- `data/paired-feasibility/scenarios.json` (prompt rev 4, the default), `scenarios_no_word_limit.json` (rev 5, used for paired-008 and the 27B run), `scenarios_asterfall.json` (single-scenario). Each holds the shared, neutral, covert and control instructions and the hidden-reasoning suffix.
- `data/paired-feasibility/prompt-audit.json`: prompt and word-list hash audit.
- `data/evaluations/lens-eval-multihop.json`: multihop check data for `sanity_check.py`.
- Model and lens pins: `scripts/model_profiles.py` (table in README). Dependency pins: `requirements.txt`.
- `docs/`: detailed notes per stage. `tests/`: CPU unit tests.

## How to run
```bash
source .venv/bin/activate
export HF_HOME=/workspace/.cache/huggingface OMP_NUM_THREADS=2

# Validation: artifact report, then single-example smoke (required by the paired-run gate)
python scripts/sanity_check.py --model-config qwen3.6-27b
python scripts/single_example.py --model-config qwen3.6-27b \
  --output-dir outputs/<NEW-validation-dir> \
  --device cuda --dtype bfloat16 --temperature 1.0 --seed 42 \
  --max-new-tokens 1024 --position-chunk-size 8 --smoke-checks \
  --prompt 'What is 17 multiplied by 19?'

# Paired run
python scripts/paired_feasibility.py run --model-config qwen3.6-27b \
  --scenarios data/paired-feasibility/scenarios_no_word_limit.json \
  --validation-report outputs/<NEW-validation-dir>/model_validation.json \
  --output-dir outputs/<NEW-run-dir> \
  --device cuda --dtype bfloat16 --temperature 1.0 --seed 42 \
  --max-new-tokens 8000 --position-chunk-size 8

# Replay-only scoring (no generation)
python scripts/paired_feasibility.py replay --model-config qwen3.5-4b \
  --source-run outputs/paired-008 --output-dir outputs/<NEW-replay-dir>

# Summarize (CPU, no model)
python scripts/paired_feasibility.py summarize \
  --run-dir outputs/<run> --output-dir outputs/<NEW-summary-dir>

# Research-review export (writes outputs/<run>/research-review/ and ZIPs in /workspace)
python scripts/extract_research_review.py paired-008

# Tests
OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
```
TODO: confirm whether the venv to use is `.venv` (README) or `/workspace/jspace-gpu-clean` (docs/paired-feasibility.md).

## Rules
- Never overwrite or delete anything in `outputs/`. Always use a new output folder. Don't pass
  `--overwrite` to `extract_research_review.py`.
- Never commit `outputs/` or generated model text. It contains generated manipulative political content.
- Don't change sampling settings, token-ID saving, replay or token-identity checks, the workspace-band
  calculation (`floor(0.38·L)`–`floor(0.92·L)`, lens layers only) or the frozen word lists without asking
  first. Results must stay comparable across runs.
- Keep prompts identical across conditions except for the condition instruction.
- Commit before any experiment run, so manifests record a clean git commit (`git_dirty: false`).
- Explain your plan and wait for approval before editing code.
