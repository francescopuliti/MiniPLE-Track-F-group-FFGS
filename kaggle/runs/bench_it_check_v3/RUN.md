# bench_it_check_v3: Italian benchmarks on the 50B and the three pilot models (Kaggle T4 check run, attempt 3)

- **Status:** Running
- **Purpose:** decision 6 of the Italian benchmark evaluator (`templates/PROPOSAL.md`, Final evaluation, "Italian benchmark evaluator", 9 December 2026). This is a check run, not a selection run:
  - it runs the full list once end to end on a GPU;
  - it measures the time per model for the RTX 3090 budget;
  - it shows early which tasks stay at chance for a 146.5M model.

  No decision depends on these numbers; the list, the metrics and the plan are fixed. Development run (T4, fp16).

  Third attempt. Neither earlier attempt scored any question:
  - `../bench_it_check_v1` stopped because a test read `templates/PROPOSAL.md`, which is not uploaded to Kaggle;
  - `../bench_it_check_v2` stopped at the dataset check: Kaggle's pandas 2.3.3 reads 16 values of an unused MultiBLiMP column with a different last digit from the Mac's pandas 3.1.2.

  Since v2, the fingerprint rounds decimals to 12 significant digits, MultiBLiMP's fingerprint is pinned again, and the notebook expects the new sha256 of the evaluator and its test. The plan, the models and the settings are the same as v1 and v2.
- **Authorised:** 10 December 2026, group (Francesco Puliti): "sì, scarica il 50B, fai la prova e lancia il v3".
- **When (UTC):** launched 2026-12-10 (the notebook's start and end times are added from the report after the run).
- **Where:** Kaggle notebook `francescopuliti/miniple-track-f-bench-it-check`, version 3, Kaggle T4. The GPU UUID, driver, torch and packages are saved by the notebook.
- **Code:** git tag `run/bench_it_check_v3`. The code is Kaggle dataset `francescopuliti/miniple-trackf-code` version 10 (tag `kaggle-code-v10`, commit `ed06977`). Version 10 was downloaded after the upload and matched the commit file by file, apart from the expected differences:
  - `CODE_VERSION.txt` is added;
  - `templates/PROPOSAL.md` is left out (personal data);
  - Kaggle's automatic extraction of `baselines/*/source_at_launch.tar.gz`.

  The notebook checks the sha256 of 7 files (`evaluate_it_benchmarks.py` `df0affa1…`, its test `63edc036…`, `evaluate.py` and its test, `model.py`, `tokenizer_utils.py`, `requirements-eval.txt`) and copies `CODE_VERSION.txt`.
- **Notebook source:** `kaggle/bench_it_check/bench_it_check.py`; the exact source is downloaded here after the run as `notebook_source.py`.
- **Inputs:**
  - **50B:** `baselines/50b/final_l3_mix.pt`, downloaded and checked by `verify_artifacts.py` and against sha256 `957249a4…7898`.
  - **Pilot models:** the three final models from the output of notebook `francescopuliti/miniple-track-f-pilot-lr` (`models/`), checked against `../pilot_lr_v1/models.sha256`. They were trained on `data_it_v2`, before decontamination, for 30M tokens.
  - **Benchmarks:** the eleven datasets, downloaded at the pinned revisions. `evaluate_it_benchmarks.py` stops unless the question counts and the 41 fingerprints match (`../bench_it_mac_check_v1`).
- **Settings:** `--dtype fp16 --attn sdpa --batch-size 16`, zero-shot, the pinned `lm_eval` (`d6de816`). The run order is:
  1. a quick run on the 50B with `--limit 20`; the notebook stops if it fails;
  2. full runs on the 50B, `pilot_lr_1`, `pilot_lr_0.5` and `pilot_lr_0.25`. A failed model is recorded and the others still run.
- **Ledger row:** `templates/PROPOSAL.md`, "bench_it check v3 (Kaggle T4)".

## Checks before launch (2026-12-10)

All on the Mac. Details and files are in `../bench_it_check_v2/RUN.md` (Decision) and `../bench_it_check_v2/diagnosis/`.

- **Mac environment:** all repository tests pass (1 skipped: GPU), and the notebook's 5 offline tests pass.
- **Kaggle-like environment on the Mac:** Python 3.13.18, with the 79 packages at the versions of Kaggle's `pip_freeze.txt` (torch as the CPU build). It ran on a copy of commit `ed06977` made as `kaggle/sync_code.sh` makes it, so without `templates/PROPOSAL.md`.
  - **Tests:** 96 pass (2 skipped: GPU, PROPOSAL).
  - **Fingerprints:** from a fresh download, the 41 fingerprints and question counts equal the pinned values. They are also identical in the Mac's own environment (pandas 3.1.2).
  - **Full dry run:** all 47,345 questions with an untrained tiny model (real vocabulary and context length) complete in 5.4 minutes. Every recomputed metric equals the harness's, and 32 of 153,225 options are cut to the context length.
  - **Quick run on the 50B:** the notebook's step with `--limit 20`, batch 16 and sdpa, in fp32 because fp16 needs a GPU. It completes in 3 minutes. The 50B was downloaded with `scripts/download_checkpoints.py`, `verify_artifacts.py` passed, and its sha256 is `957249a4…7898`.
  - **Quick run on `pilot_lr_1`:** it gives the same questions, gold answers and choices as `bench_it_mac_check_v1`.
- **Not checkable on the Mac:**
  - fp16 on the GPU and GPU memory at batch 16. The same model wrapper ran in fp16 on the T4 for the English benchmarks, and the GPU test passed in v2. Only the log-probabilities of the answer tokens are computed, in blocks of 1,024.
  - The run time: about 1–1.5 T4 hours estimated, against Kaggle's 12-hour limit.

## Commands

To be copied from `bench_it_check_report.json` after the run.

## Result

Pending.

## Decision

Pending.

## Files in this folder

`RUN.md` and `preflight_quick_50b_kaggle_like_env_summary.json` (the quick run on the 50B in the Kaggle-like environment, before launch; scores not used). After the run, this folder will also hold:
- the notebook source and the report;
- each model's `summary.json` and `records.jsonl.gz` (about 5 MB each);
- the log and the environment files.
