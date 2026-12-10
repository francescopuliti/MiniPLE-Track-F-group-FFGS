# bench_it_check_v3: Italian benchmarks on the 50B and the three pilot models (Kaggle T4 check run, attempt 3)

- **Status:** Completed (all four models complete; 10 December 2026)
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
- **When (UTC):** 2026-12-10, 00:52:04–02:38:07 (1 h 46 min; from `bench_it_check_report.json`).
- **Recorded:** 10 December 2026, group (Francesco Puliti): "sì, registra il v3 come completato".
- **Where:** Kaggle notebook `francescopuliti/miniple-track-f-bench-it-check`, version 3, Kaggle T4. The GPU UUID, driver, torch and packages are saved by the notebook.
- **Code:** git tag `run/bench_it_check_v3`. The code is Kaggle dataset `francescopuliti/miniple-trackf-code` version 10 (tag `kaggle-code-v10`, commit `ed06977`). Version 10 was downloaded after the upload and matched the commit file by file, apart from the expected differences:
  - `CODE_VERSION.txt` is added;
  - `templates/PROPOSAL.md` is left out (personal data);
  - Kaggle's automatic extraction of `baselines/*/source_at_launch.tar.gz`.

  The notebook checks the sha256 of 7 files (`evaluate_it_benchmarks.py` `df0affa1…`, its test `63edc036…`, `evaluate.py` and its test, `model.py`, `tokenizer_utils.py`, `requirements-eval.txt`) and copies `CODE_VERSION.txt`.
- **Notebook source:** `kaggle/bench_it_check/bench_it_check.py`. The source downloaded after the run is `notebook_source.py` (sha256 `03c2ffa1…`), identical to the file in the repository.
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

Before the first command, the notebook's own checks passed: the sha256 of the 7 code files, `CODE_VERSION.txt` and the sha256 of the three pilot models. After step 12 the sha256 of the 50B also matched. Working directory: `/tmp/miniple-challenge`. Exit codes and seconds come from `bench_it_check_report.json`.

| # | Command | Exit | Seconds |
|---:|---|---:|---:|
| 1 | `nvidia-smi -L \| tee /kaggle/working/gpu_uuid.txt` | 0 | 0.0 |
| 2 | `nvidia-smi -q > /kaggle/working/nvidia_smi_q.txt; nvidia-smi` | 0 | 0.7 |
| 3 | `(lscpu; echo; free -h; echo; df -h /tmp /kaggle/working) > /kaggle/working/machine.txt; cat /kaggle/working/machine.txt` | 0 | 0.0 |
| 4 | `grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt` | 0 | 0.0 |
| 5 | `/usr/bin/python3 -m pip install -q -r /tmp/requirements_no_torch.txt` | 0 | 4.3 |
| 6 | `/usr/bin/python3 -m pip install -q -r requirements-eval.txt` | 0 | 47.0 |
| 7 | `/usr/bin/python3 -m pip freeze > /kaggle/working/pip_freeze.txt` | 0 | 1.0 |
| 8 | `/usr/bin/python3 -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU'; print('GPU:', …)" \| tee /kaggle/working/torch_version.txt` | 0 | 7.3 |
| 9 | `/usr/bin/python3 -m unittest discover -s tests -p test_evaluate_it_benchmarks.py -v` | 0 | 189.5 |
| 10 | `/usr/bin/python3 -m unittest discover -s tests -p test_evaluate.py -v` | 0 | 7.3 |
| 11 | `/usr/bin/python3 scripts/download_checkpoints.py --checkpoint 50b` | 0 | 12.0 |
| 12 | `/usr/bin/python3 scripts/verify_artifacts.py --checkpoints 50b` | 0 | 3.9 |
| 13 | `/usr/bin/python3 scripts/evaluate_it_benchmarks.py --checkpoint /tmp/miniple-challenge/baselines/50b/final_l3_mix.pt --out-dir /kaggle/working/bench_it/quick_50b --dtype fp16 --attn sdpa --batch-size 16 --limit 20` | 0 | 302.2 |
| 14 | `/usr/bin/python3 scripts/evaluate_it_benchmarks.py --checkpoint /tmp/miniple-challenge/baselines/50b/final_l3_mix.pt --out-dir /kaggle/working/bench_it/50b --dtype fp16 --attn sdpa --batch-size 16` | 0 | 1434.7 |
| 15 | `/usr/bin/python3 scripts/evaluate_it_benchmarks.py --checkpoint /kaggle/input/notebooks/francescopuliti/miniple-track-f-pilot-lr/models/pilot_lr_1_final_weights.pt --out-dir /kaggle/working/bench_it/pilot_lr_1 --dtype fp16 --attn sdpa --batch-size 16` | 0 | 1435.5 |
| 16 | `/usr/bin/python3 scripts/evaluate_it_benchmarks.py --checkpoint /kaggle/input/notebooks/francescopuliti/miniple-track-f-pilot-lr/models/pilot_lr_0.5_final_weights.pt --out-dir /kaggle/working/bench_it/pilot_lr_0.5 --dtype fp16 --attn sdpa --batch-size 16` | 0 | 1443.6 |
| 17 | `/usr/bin/python3 scripts/evaluate_it_benchmarks.py --checkpoint /kaggle/input/notebooks/francescopuliti/miniple-track-f-pilot-lr/models/pilot_lr_0.25_final_weights.pt --out-dir /kaggle/working/bench_it/pilot_lr_0.25 --dtype fp16 --attn sdpa --batch-size 16` | 0 | 1440.2 |

## Result

Development numbers (Kaggle T4, fp16, sdpa); not for the report tables. The pilot models were trained on `data_it_v2`, before decontamination, for 30M tokens.

**Run.** All 17 steps exited with 0, and the four full runs have `status: complete`, with no `--limit`. Every model answered the same 19,525 questions in 41 tasks; counting each Evalita prompt separately, that is 47,345. Each model:
- passed the dataset check, so the 41 fingerprints and the question counts equal the pinned values;
- has 32 options cut to the 2,048-token context, the same number as in the dry run on the Mac;
- has a `records.jsonl.gz` whose sha256 equals `records_sha256` in its `summary.json`.

The tests passed on Kaggle, including the fp16 test on the real GPU.

**Time per model** (seconds, from the report; "scoring" is the model's forward passes):

| Model | Checkpoint sha256 | Total | Scoring | Records sha256 |
|---|---|---:|---:|---|
| 50B | `957249a4…` | 1,434.7 | 804.3 | `75345f91…` |
| `pilot_lr_1` | `4491d96e…` | 1,435.5 | 805.6 | `c8ec7ccb…` |
| `pilot_lr_0.5` | `12951679…` | 1,443.6 | 814.8 | `5b5d2c22…` |
| `pilot_lr_0.25` | `9e3e6493…` | 1,440.2 | 807.4 | `faa6d933…` |

Each model takes about 24 minutes, of which about 13.5 are scoring. The other 10 minutes or so are loading the datasets, checking them, and computing the metrics and the bootstrap. The quick run on the 50B (`--limit 20`) took 5 minutes. The whole notebook took 1 h 46 min, about 1.8 T4 hours, close to the 1.5–2 h estimate in the PROPOSAL.

**Main metric against chance.** The value is ± its standard error. For Evalita-LLM, the value is the mean over the six prompts; the best prompt is in brackets and is optimistic, because it is chosen on the test data. Chance is uniform random guessing.

| Benchmark | Metric | Chance | 50B | 1× | ½× | ¼× |
|---|---|---:|---|---|---|---|
| Evalita TE | acc | 0.500 | 0.516 ± 0.008 (0.552, p3) | 0.507 ± 0.007 (0.550, p5) | 0.505 ± 0.008 (0.550, p5) | 0.511 ± 0.008 (0.550, p5) |
| Evalita SA | f1 | 0.467 | 0.349 ± 0.004 (0.474, p6) | 0.392 ± 0.003 (0.468, p4) | 0.346 ± 0.003 (0.395, p6) | 0.322 ± 0.004 (0.409, p5) |
| Evalita WiC | f1 | 0.499 | 0.444 ± 0.013 (0.669, p3) | 0.444 ± 0.014 (0.665, p5) | 0.376 ± 0.013 (0.665, p5) | 0.423 ± 0.014 (0.668, p5) |
| Evalita HS | f1 | 0.477 | 0.614 ± 0.011 (0.626, p5) | 0.546 ± 0.010 (0.626, p6) | 0.520 ± 0.010 (0.627, p5) | 0.542 ± 0.011 (0.627, p5) |
| Evalita AT | acc | 0.200 | 0.197 ± 0.012 (0.216, p4) | 0.169 ± 0.012 (0.206, p3) | 0.180 ± 0.012 (0.220, p4) | 0.187 ± 0.012 (0.210, p3) |
| Evalita FAQ | acc | 0.249 | 0.261 ± 0.016 (0.277, p3) | 0.263 ± 0.016 (0.264, p3) | 0.265 ± 0.016 (0.269, p4) | 0.267 ± 0.016 (0.277, p3) |
| MultiBLiMP | acc | 0.500 | 0.563 ± 0.009 | **0.806 ± 0.007** | 0.774 ± 0.008 | 0.730 ± 0.008 |
| Global PIQA | acc | 0.500 | 0.520 ± 0.050 | 0.490 ± 0.050 | 0.510 ± 0.050 | 0.460 ± 0.050 |
| XCOPA (translated) | acc | 0.501 | 0.496 ± 0.022 | 0.528 ± 0.022 | 0.518 ± 0.022 | 0.514 ± 0.022 |
| HellaSwag (translated) | acc_norm | 0.250 | 0.288 ± 0.005 | 0.293 ± 0.005 | 0.292 ± 0.005 | 0.294 ± 0.005 |
| ARC-Challenge (translated) | acc_norm | 0.250 | 0.243 ± 0.013 | 0.220 ± 0.012 | 0.216 ± 0.012 | 0.230 ± 0.012 |

**What the numbers show:**
- **MultiBLiMP separates the models clearly.** The 50B scores 0.56 and the pilots 0.73–0.81, with standard errors of about 0.008. The order of the pilots (1× > ½× > ¼×) is the same as their Italian bits per byte (1.366 / 1.411 / 1.490).
- **HellaSwag (translated)** is about 4 points above chance for every model. The pilots are 0.004–0.006 above the 50B, which is within one standard error.
- **At or below chance for every model:**
  - Evalita TE, SA, WiC and AT (mean over prompts);
  - Global PIQA, XCOPA and ARC-Challenge.

  Evalita FAQ is 1–2 points above chance, within one standard error. Evalita HS is above chance for every model, and the 50B is the highest.
- **Same answer to almost every question.** On many Evalita prompts of the binary tasks (TE, SA, WiC, HS), the models give the same answer to almost every question. The best-prompt values of WiC (0.665–0.669) and HS (0.626–0.627) are almost equal for all four models. They come from prompts where the model gives the same answer to 94–100% of the questions, counted from `records.jsonl.gz`. A constant answer gets this F1 when about half the gold answers are positive. The HS mean over prompts is also helped by prompts with a near-constant answer.
- **fp16 on the T4 against fp32 on the Mac.** The quick run on the 50B was compared with the same run in the Kaggle-like environment on the Mac (`preflight_quick_50b_kaggle_like_env_summary.json`), on the same 820 questions:
  - the questions, gold answers and option lengths are identical;
  - the log-likelihood difference per option has a median of 0.010 (0.001 per token) and a maximum of 0.54, on an option of 1,167 tokens;
  - `pred` is identical in all 820 questions;
  - `pred_norm` differs in 3 near ties: one SA question and two WiC questions. `pred_norm` is used only by `acc_norm`, which is not the main metric of these tasks, so no main metric changes.
- **Log.** The log has only expected warnings:
  - sklearn's `UndefinedMetricWarning`, from bootstrap resamples or prompts with one predicted class;
  - lm_eval's deprecation warnings;
  - the unauthenticated Hugging Face Hub notice;
  - torch's notice that RMSNorm does not use the fused kernel when the input is fp16 and the weight fp32. The same notice is in the earlier T4 logs, for example `../eval_50b_dev_v3`.

  There is no traceback and no out-of-memory error.

## Decision

As planned, no decision depends on these numbers: the benchmark list, the main metrics and the plan stay as fixed on 9 December. The run did what it was for:
- **End to end:** the evaluator runs end to end on a GPU, for the 50B and for adapted models.
- **Time:** about 24 T4 minutes per model, of which about 13.5 are scoring.
- **Chance:** we know early which tasks stay at chance for a 146.5M model, so the report must not read differences there as effects.

Two notes for the report, not changes to the plan:
- MultiBLiMP is, so far, the Italian benchmark that tells the models apart.
- When the best Evalita prompt is shown, the report should say that on the binary tasks it often comes from a prompt with a near-constant answer.

Next: the RTX 3090 runs, after recreating the 3090 environment on the Mac and running all checks there.

## Files in this folder

- `RUN.md`.
- `preflight_quick_50b_kaggle_like_env_summary.json`: the quick run on the 50B in the Kaggle-like environment before launch; scores not used.
- `notebook_source.py`: the exact notebook source, sha256 `03c2ffa1…`.
- `bench_it_check_report.json`: steps, exit codes, seconds, main values per model; sha256 `ff63e30d…`.
- `bench_it/<model>/summary.json` and `bench_it/<model>/records.jsonl.gz`, for `quick_50b` (quick run, never reported), `50b`, `pilot_lr_1`, `pilot_lr_0.5` and `pilot_lr_0.25`. The records hold hashes of the questions and prompts, the log-likelihoods and the answers, not the benchmark texts.
- `miniple-track-f-bench-it-check.log.gz`: the Kaggle log, gzipped here (the original is 4.1 MB, sha256 `5f2ecf45…`).
- `CODE_VERSION.txt`, `gpu_uuid.txt`, `machine.txt`, `nvidia_smi_q.txt`, `pip_freeze.txt` (identical to v2) and `torch_version.txt`.
