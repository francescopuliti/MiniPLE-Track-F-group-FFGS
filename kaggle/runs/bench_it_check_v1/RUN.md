# bench_it_check_v1: Italian benchmarks on the 50B and the three pilot models (Kaggle T4 check run)

- **Status:** Failed. The notebook stopped at the evaluator's tests, before any model was evaluated (about 6 minutes of T4).
- **Purpose:** decision 6 of the Italian benchmark evaluator (`templates/PROPOSAL.md`, Final evaluation, "Italian benchmark evaluator", 9 December 2026). This is a check run, not a selection run:
  - it runs the full list once end to end on a GPU;
  - it measures the time per model for the RTX 3090 budget;
  - it shows early which tasks stay at chance for a 146.5M model.

  No decision depends on these numbers; the list, the metrics and the plan are fixed. Development run (T4, fp16).
- **Authorised:** 10 December 2026, group (Francesco Puliti): "sì, lancia il notebook".
- **When (UTC):** launched 2026-12-09T23:31:48Z; the notebook started at 23:31:52Z (report). The failing step ended at 23:37:16 (log), and Kaggle reported `ERROR` at 23:37:56. `finished_utc` was not written because the notebook stopped.
- **Where:** Kaggle notebook `francescopuliti/miniple-track-f-bench-it-check`, version 1. The machine was Kaggle "T4 x2" (`gpu_uuid.txt`: two Tesla T4s, the notebook uses one), Python 3.13, torch 2.11.0+cu130, CUDA 13.0. Driver details are in `nvidia_smi_q.txt`, packages in `pip_freeze.txt` and the CPU and disk in `machine.txt`.
- **Code:** git tag `run/bench_it_check_v1`. The code is Kaggle dataset `francescopuliti/miniple-trackf-code` version 8 (tag `kaggle-code-v8`, commit `e9fdf78`). Version 8 was downloaded after the upload and matched the commit file by file, apart from the expected differences:
  - `CODE_VERSION.txt` is added;
  - `templates/PROPOSAL.md` is left out (personal data);
  - Kaggle's automatic extraction of `baselines/*/source_at_launch.tar.gz`.

  The notebook checks the sha256 of 7 files (`evaluate_it_benchmarks.py` `e8aa7799…`, its test, `evaluate.py` and its test, `model.py`, `tokenizer_utils.py`, `requirements-eval.txt`) and copies `CODE_VERSION.txt`.
- **Notebook source:** `notebook_source.py` (sha256 `36fb914a…c25c`), downloaded from Kaggle notebook version 1. It is identical to `kaggle/bench_it_check/bench_it_check.py` at commit `e9fdf78`.
- **Inputs:**
  - **50B:** `baselines/50b/final_l3_mix.pt`, downloaded and checked by `verify_artifacts.py` and against sha256 `957249a4…7898`.
  - **Pilot models:** the three final models from the output of notebook `francescopuliti/miniple-track-f-pilot-lr` (`models/`), checked against `../pilot_lr_v1/models.sha256`. They were trained on `data_it_v2`, before decontamination, for 30M tokens.
  - **Benchmarks:** the eleven datasets, downloaded at the pinned revisions. `evaluate_it_benchmarks.py` stops unless the question counts and the 41 fingerprints match (`../bench_it_mac_check_v1`).
- **Settings:** `--dtype fp16 --attn sdpa --batch-size 16`, zero-shot, the pinned `lm_eval` (`d6de816`). The run order is:
  1. a quick run on the 50B with `--limit 20`; the notebook stops if it fails;
  2. full runs on the 50B, `pilot_lr_1`, `pilot_lr_0.5` and `pilot_lr_0.25`. A failed model is recorded and the others still run.
- **Ledger row:** `templates/PROPOSAL.md`, "bench_it check v1 (Kaggle T4)".

## Checks before launch (2026-12-10)

- **Repository:** 94 tests pass (1 skipped: GPU). The evaluator has 11 tests, and all 22 planted errors in it were caught.
- **Real data:** the evaluator ran on the real datasets with a pilot model on the Mac (`bench_it_mac_check_v1`).
- **Notebook:** 5 offline tests with a simulated flow. All 12 planted errors in the notebook were caught after two test cases were added.

## Commands

Before the first command, the notebook's own checks passed (it stops with `SystemExit` otherwise): the sha256 of the 7 code files, `CODE_VERSION.txt` and the sha256 of the three pilot models. Working directory: the repository copy `/tmp/miniple-challenge`. Exit codes and seconds come from `bench_it_check_report.json`.

| # | Command | Exit | Seconds |
|---:|---|---:|---:|
| 1 | `nvidia-smi -L \| tee /kaggle/working/gpu_uuid.txt` | 0 | 0.0 |
| 2 | `nvidia-smi -q > /kaggle/working/nvidia_smi_q.txt; nvidia-smi` | 0 | 0.7 |
| 3 | `(lscpu; echo; free -h; echo; df -h /tmp /kaggle/working) > /kaggle/working/machine.txt; cat /kaggle/working/machine.txt` | 0 | 0.0 |
| 4 | `grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt` | 0 | 0.0 |
| 5 | `/usr/bin/python3 -m pip install -q -r /tmp/requirements_no_torch.txt` | 0 | 5.7 |
| 6 | `/usr/bin/python3 -m pip install -q -r requirements-eval.txt` | 0 | 34.9 |
| 7 | `/usr/bin/python3 -m pip freeze > /kaggle/working/pip_freeze.txt` | 0 | 0.9 |
| 8 | `/usr/bin/python3 -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU'; print('GPU:', …)" \| tee /kaggle/working/torch_version.txt` | 0 | 11.3 |
| 9 | `/usr/bin/python3 -m unittest discover -s tests -p test_evaluate_it_benchmarks.py -v` | 1 | 200.9 |

The notebook stopped after step 9. The test `tests/test_evaluate.py`, the 50B download, the quick run and the four full runs never started, and `models` in the report is empty.

## Result

No scores. Step 9 ran 11 tests: 10 passed and 1 ended with an error (log, end of step 9):

```
ERROR: test_benchmarks_match_the_collector_and_the_proposal
FileNotFoundError: [Errno 2] No such file or directory: '/tmp/miniple-challenge/templates/PROPOSAL.md'
```

**Cause:** the test compared the pinned dataset revisions with `templates/PROPOSAL.md`. `kaggle/sync_code.sh` leaves that file out of the Kaggle code on purpose, because it holds the team's names and student IDs. The test had only been run on the Mac, where the file exists. Before launch, the tests had never been run on the same copy that is uploaded to Kaggle.

## Decision

Fix the test, record this attempt, then upload the fixed code and run the check again as `bench_it_check_v2` (decided 10 December 2026, group (Francesco Puliti): "sì, correggi il test e registra il v1 come fallito"). The fix is in `tests/test_evaluate_it_benchmarks.py`:
- the comparison with `PROPOSAL.md` became its own test, `test_revisions_are_the_ones_in_the_proposal`, skipped when the file is missing (the reason is printed);
- the rest stays in `test_benchmarks_match_the_collector`, so on Kaggle the benchmark list, the revisions against the collector, the question counts, the 41 tasks and the fingerprints are still checked.

Checked on the Mac on 10 December 2026:
- in the repository, 12 tests pass;
- on a copy made like the Kaggle upload (`git archive` without `templates/PROPOSAL.md`, plus the fixed test), all 95 tests in the repository pass. Two are skipped: the PROPOSAL comparison and the GPU-only test.

Launching v2 needs its own go.

## Files in this folder

- `RUN.md` (this card);
- `notebook_source.py`;
- `bench_it_check_report.json` (sha256 `b7fa1cc9…aa98`);
- `miniple-track-f-bench-it-check.log` (Kaggle's log, JSON lines, sha256 `c5c0a8d9…5f2a`);
- `CODE_VERSION.txt`, `gpu_uuid.txt`, `machine.txt`, `nvidia_smi_q.txt`, `pip_freeze.txt`, `torch_version.txt`.
