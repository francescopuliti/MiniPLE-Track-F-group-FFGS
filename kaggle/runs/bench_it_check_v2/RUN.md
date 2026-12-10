# bench_it_check_v2: Italian benchmarks on the 50B and the three pilot models (Kaggle T4 check run, attempt 2)

- **Status:** Failed. The evaluator's dataset check stopped the quick run on the 50B, before any question was scored (about 9 minutes of T4).
- **Purpose:** decision 6 of the Italian benchmark evaluator (`templates/PROPOSAL.md`, Final evaluation, "Italian benchmark evaluator", 9 December 2026). This is a check run, not a selection run:
  - it runs the full list once end to end on a GPU;
  - it measures the time per model for the RTX 3090 budget;
  - it shows early which tasks stay at chance for a 146.5M model.

  No decision depends on these numbers; the list, the metrics and the plan are fixed. Development run (T4, fp16).

  Second attempt: `../bench_it_check_v1` stopped at the evaluator's tests before any model ran, because one test read `templates/PROPOSAL.md`, which is not uploaded to Kaggle. Only that test and the notebook's expected sha256 for it changed. The plan, the models and the settings are the same as v1.
- **Authorised:** 10 December 2026, group (Francesco Puliti): "sì, aggiorna il notebook e lancia il v2".
- **When (UTC):** launched 2026-12-10T00:15:26Z; the notebook started at 00:15:32Z (report). The quick run ended at 00:22:59 (log), and Kaggle reported `ERROR` by 00:23:58. `finished_utc` was not written because the notebook stopped.
- **Where:** Kaggle notebook `francescopuliti/miniple-track-f-bench-it-check`, version 2. The machine was Kaggle "T4 x2" (two Tesla T4s, the notebook uses one), Python 3.13, torch 2.11.0+cu130, CUDA 13.0, pandas 2.3.3. Driver details are in `nvidia_smi_q.txt`, packages in `pip_freeze.txt` and the CPU and disk in `machine.txt`. The GPU UUID, driver, torch and packages are saved by the notebook.
- **Code:** git tag `run/bench_it_check_v2`. The code is Kaggle dataset `francescopuliti/miniple-trackf-code` version 9 (tag `kaggle-code-v9`, commit `69322ec`). Version 9 was downloaded after the upload and matched the commit file by file, apart from the expected differences:
  - `CODE_VERSION.txt` is added;
  - `templates/PROPOSAL.md` is left out (personal data);
  - Kaggle's automatic extraction of `baselines/*/source_at_launch.tar.gz`.

  The notebook checks the sha256 of 7 files (`evaluate_it_benchmarks.py` `e8aa7799…`, its test `4bffe524…` (fixed after v1), `evaluate.py` and its test, `model.py`, `tokenizer_utils.py`, `requirements-eval.txt`) and copies `CODE_VERSION.txt`.
- **Notebook source:** `notebook_source.py` (sha256 `4507136c…01cf`), downloaded from Kaggle notebook version 2. It is identical to `kaggle/bench_it_check/bench_it_check.py` at commit `69322ec`.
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

Before the first command, the notebook's own checks passed: the sha256 of the 7 code files, `CODE_VERSION.txt` and the sha256 of the three pilot models. After step 12 the sha256 of the 50B also matched. Working directory: `/tmp/miniple-challenge`. Exit codes and seconds come from `bench_it_check_report.json`.

| # | Command | Exit | Seconds |
|---:|---|---:|---:|
| 1 | `nvidia-smi -L \| tee /kaggle/working/gpu_uuid.txt` | 0 | 0.0 |
| 2 | `nvidia-smi -q > /kaggle/working/nvidia_smi_q.txt; nvidia-smi` | 0 | 0.7 |
| 3 | `(lscpu; echo; free -h; echo; df -h /tmp /kaggle/working) > /kaggle/working/machine.txt; cat /kaggle/working/machine.txt` | 0 | 0.0 |
| 4 | `grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt` | 0 | 0.0 |
| 5 | `/usr/bin/python3 -m pip install -q -r /tmp/requirements_no_torch.txt` | 0 | 5.2 |
| 6 | `/usr/bin/python3 -m pip install -q -r requirements-eval.txt` | 0 | 35.7 |
| 7 | `/usr/bin/python3 -m pip freeze > /kaggle/working/pip_freeze.txt` | 0 | 1.0 |
| 8 | `/usr/bin/python3 -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU'; print('GPU:', …)" \| tee /kaggle/working/torch_version.txt` | 0 | 10.9 |
| 9 | `/usr/bin/python3 -m unittest discover -s tests -p test_evaluate_it_benchmarks.py -v` | 0 | 200.3 |
| 10 | `/usr/bin/python3 -m unittest discover -s tests -p test_evaluate.py -v` | 0 | 7.7 |
| 11 | `/usr/bin/python3 scripts/download_checkpoints.py --checkpoint 50b` | 0 | 46.3 |
| 12 | `/usr/bin/python3 scripts/verify_artifacts.py --checkpoints 50b` | 0 | 3.8 |
| 13 | `/usr/bin/python3 scripts/evaluate_it_benchmarks.py --checkpoint /tmp/miniple-challenge/baselines/50b/final_l3_mix.pt --out-dir /kaggle/working/bench_it/quick_50b --dtype fp16 --attn sdpa --batch-size 16 --limit 20` | 1 | 63.9 |

The notebook stopped after step 13. The four full runs never started, and `models` in the report is empty.

## Result

No scores. The fix from v1 worked: all tests passed on the T4 (steps 9–10). Step 13 stopped at the dataset check, before scoring (log, end of step 13):

```
ValueError: Dataset check failed:
  multiblimp_ita: content differs from the pinned revision
```

The other 40 tasks matched their counts and fingerprints.

**Cause** (reproduced on the Mac; files in `diagnosis/`). MultiBLiMP is a `.tsv` file, which `datasets` reads with pandas. The fingerprints were pinned on the Mac with pandas 3.1.2, while Kaggle has pandas 2.3.3.
- Reading `ita/data.tsv` with each version gives the 2,999 rows with identical sentences (`sen`, `wrong_sen`) and identical other fields, except one column.
- In 16 rows the column `sample_weight` differs in the last binary digit (for example `9.092501616849687e-08` against `…688e-08`).
- The task does not use that column, so the questions and the scores are the same. The fingerprint, however, hashed every field exactly (`multiblimp_pandas_diff.txt`, `multiblimp_dump_rows.py`).

Lesson: the fingerprints and the tests had been checked only in the Mac's environment. Kaggle's Python and package versions differ, and nothing had been run with them before the launch.

## Decision

Decided 10 December 2026, group (Francesco Puliti): "sì, correggi l'impronta e registra il v2 come fallito". The group also asked that differences of environment be found on the Mac before launching, by reproducing Kaggle's environment on the Mac rather than changing Kaggle.

- **Fingerprint:** decimal numbers are rounded to 12 significant digits before hashing (`FINGERPRINT_DIGITS`, `_rounded` in `scripts/evaluate_it_benchmarks.py`). A new test checks two things: the pandas-2/pandas-3 values give the same fingerprint, and a change at the 11th digit or in any text still changes it. Re-pinned the same day: only `multiblimp_ita` changed (now `01f3f62d…4253`); the other 40 tasks have no decimals.
- **Kaggle-like environment on the Mac:**
  - Python 3.13.18, from the python-build-standalone release `20261201`, sha256 checked. Kaggle has 3.13.16, which that release does not offer.
  - The repository's requirements, installed with every version constrained to Kaggle's `pip_freeze.txt`. All 79 installed packages have Kaggle's versions, except torch, which is the CPU build of 2.11.0 (`diagnosis/kaggle_like_env_pip_freeze.txt`).
- **Checked in it (10 December 2026):**
  - from a fresh download, the 41 fingerprints are identical to those of the Mac's own environment, and every question count matches (`diagnosis/fingerprints_*.json`);
  - on a copy of the code without `templates/PROPOSAL.md`, 96 tests pass (2 skipped: GPU, PROPOSAL);
  - the quick run (`--limit 20`, batch 16, sdpa; fp32, because fp16 needs a GPU) with `pilot_lr_1` finishes in 3 minutes. Against the Mac check of 9 December (`bench_it_mac_check_v1`), the 820 records have the same questions, prompts, gold answers and choices; the log-likelihoods differ by at most 0.0005.
- **Full dry run** in the Kaggle-like environment: all questions, no `--limit`, batch 16, sdpa, fp32. It used an untrained tiny model with the real vocabulary (32,768) and context length (2,048, read from `pilot_lr_1`) (`diagnosis/make_tiny_full_context_model.py`). It finished with status `complete` in 5.4 minutes:
  - 47,345 records with 153,225 options;
  - every metric recomputed from the records equals the harness's;
  - 32 options (0.02%) are longer than the context and are cut from the left. That is the same for every model, and the summary reports it;
  - records 5.1 MB.

  Its scores mean nothing (untrained model); only that the run completes is used (`diagnosis/dry_run_tiny_model_summary.json`).
- Next: upload the code and run the check again as v3, which needs its own go.

## Files in this folder

- `RUN.md` (this card);
- `notebook_source.py`;
- `bench_it_check_report.json` (sha256 `7a262e8f…f52e`);
- `miniple-track-f-bench-it-check.log` (Kaggle's log, JSON lines, sha256 `685625b8…9473`);
- `CODE_VERSION.txt`, `gpu_uuid.txt`, `machine.txt`, `nvidia_smi_q.txt`, `pip_freeze.txt`, `torch_version.txt`;
- `diagnosis/`:
  - `multiblimp_dump_rows.py` and `multiblimp_pandas_diff.txt`: the cause;
  - `kaggle_like_env_pip_freeze.txt`: the Kaggle-like environment on the Mac;
  - `fingerprints_kaggle_like_env.json` and `fingerprints_mac_env.json`: the re-pinned fingerprints in both environments;
  - `make_tiny_full_context_model.py` and `dry_run_tiny_model_summary.json`: the dry run.
