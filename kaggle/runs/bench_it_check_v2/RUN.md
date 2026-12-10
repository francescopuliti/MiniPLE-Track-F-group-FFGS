# bench_it_check_v2: Italian benchmarks on the 50B and the three pilot models (Kaggle T4 check run, attempt 2)

- **Status:** Running
- **Purpose:** decision 6 of the Italian benchmark evaluator (`templates/PROPOSAL.md`, Final evaluation, "Italian benchmark evaluator", 9 December 2026). This is a check run, not a selection run:
  - it runs the full list once end to end on a GPU;
  - it measures the time per model for the RTX 3090 budget;
  - it shows early which tasks stay at chance for a 146.5M model.

  No decision depends on these numbers; the list, the metrics and the plan are fixed. Development run (T4, fp16).

  Second attempt: `../bench_it_check_v1` stopped at the evaluator's tests before any model ran, because one test read `templates/PROPOSAL.md`, which is not uploaded to Kaggle. Only that test and the notebook's expected sha256 for it changed. The plan, the models and the settings are the same as v1.
- **Authorised:** 10 December 2026, group (Francesco Puliti): "sì, aggiorna il notebook e lancia il v2".
- **When (UTC):** launched 2026-12-10 (the notebook's start and end times are added from the report after the run).
- **Where:** Kaggle notebook `francescopuliti/miniple-track-f-bench-it-check`, version 2, Kaggle T4. The GPU UUID, driver, torch and packages are saved by the notebook.
- **Code:** git tag `run/bench_it_check_v2`. The code is Kaggle dataset `francescopuliti/miniple-trackf-code` version 9 (tag `kaggle-code-v9`, commit `69322ec`). Version 9 was downloaded after the upload and matched the commit file by file, apart from the expected differences:
  - `CODE_VERSION.txt` is added;
  - `templates/PROPOSAL.md` is left out (personal data);
  - Kaggle's automatic extraction of `baselines/*/source_at_launch.tar.gz`.

  The notebook checks the sha256 of 7 files (`evaluate_it_benchmarks.py` `e8aa7799…`, its test `4bffe524…` (fixed after v1), `evaluate.py` and its test, `model.py`, `tokenizer_utils.py`, `requirements-eval.txt`) and copies `CODE_VERSION.txt`.
- **Notebook source:** `kaggle/bench_it_check/bench_it_check.py`; the exact source is downloaded here after the run as `notebook_source.py`.
- **Inputs:**
  - **50B:** `baselines/50b/final_l3_mix.pt`, downloaded and checked by `verify_artifacts.py` and against sha256 `957249a4…7898`.
  - **Pilot models:** the three final models from the output of notebook `francescopuliti/miniple-track-f-pilot-lr` (`models/`), checked against `../pilot_lr_v1/models.sha256`. They were trained on `data_it_v2`, before decontamination, for 30M tokens.
  - **Benchmarks:** the eleven datasets, downloaded at the pinned revisions. `evaluate_it_benchmarks.py` stops unless the question counts and the 41 fingerprints match (`../bench_it_mac_check_v1`).
- **Settings:** `--dtype fp16 --attn sdpa --batch-size 16`, zero-shot, the pinned `lm_eval` (`d6de816`). The run order is:
  1. a quick run on the 50B with `--limit 20`; the notebook stops if it fails;
  2. full runs on the 50B, `pilot_lr_1`, `pilot_lr_0.5` and `pilot_lr_0.25`. A failed model is recorded and the others still run.
- **Ledger row:** `templates/PROPOSAL.md`, "bench_it check v2 (Kaggle T4)".

## Checks before launch (2026-12-10)

- **Repository:** all 95 tests pass on the Mac (1 skipped: GPU). They also pass on a copy made like the Kaggle upload, without `templates/PROPOSAL.md`; there 2 are skipped, the GPU test and the PROPOSAL comparison. This copy check is new after v1.
- **Evaluator:** unchanged since v1 (`e8aa7799…`). Its test file changed only by splitting the PROPOSAL comparison into its own test, skipped when the file is missing. The evaluator now has 12 tests.
- **Real data:** the evaluator ran on the real datasets with a pilot model on the Mac (`bench_it_mac_check_v1`).
- **Notebook:** the only change from v1 is the expected sha256 of the test file. Its 5 offline tests pass; they check every expected sha256 against the repository files.

## Commands

To be copied from `bench_it_check_report.json` after the run.

## Result

Pending.

## Decision

Pending.

## Files in this folder

`RUN.md`. After the run, this folder will also hold:
- the notebook source and the report;
- each model's `summary.json` and `records.jsonl.gz` (about 5 MB each);
- the log and the environment files.
