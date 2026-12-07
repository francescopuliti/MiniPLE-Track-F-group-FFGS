# pilot_lr_v1: pilot, choice of the peak learning rate

- **Status:** Done (all 3 runs complete, every command exit 0)
- **Purpose:** choose the peak LR for every RTX 3090 run (templates/PROPOSAL.md, "Pilot" and "Changes to the plan", 6 December 2026). Development run.
- **Authorised:** by the group on 2026-12-06 ("puoi lanciare il pilota"), after the checks listed below
- **When (UTC):** pushed 2026-12-06T00:13:02Z (no queue); notebook started 2026-12-06T00:17:28Z, finished 2026-12-06T05:37:06Z (5 h 20 min, about 5.3 T4 GPU-hours)
- **Where:** Kaggle notebook `francescopuliti/miniple-track-f-pilot-lr`, version 1. Tesla T4 (14.56 GiB), GPU 0 UUID `GPU-8a52a7f8-6cb4-6f7e-f0f5-b2c304a32372` (the machine had a second T4, unused), driver 580.178.04, CUDA 13.0, torch 2.11.0+cu130, fp16, sdpa. Details in `gpu_uuid.txt`, `nvidia_smi_q.txt`, `machine.txt`, `torch_version.txt`, `pip_freeze.txt`
- **Code:** git tag `run/pilot_lr_v1` = commit `676feeb73d6a579df8296b128d857260d2aa93cb` = tag `kaggle-code-v6` (Kaggle dataset `francescopuliti/miniple-trackf-code` version 6). Version 6 was downloaded after the upload and matched the commit file by file, except for the expected differences: `CODE_VERSION.txt` added, `templates/PROPOSAL.md` left out (personal data). The notebook found the same commit in `CODE_VERSION.txt` (copied here)
- **Notebook source:** `notebook_source.py` (sha256 `84308c9b2efb64b9f0e8d4038d33a1bd08575fd57978d83e12c240afcaa29613`), downloaded from Kaggle notebook version 1 and identical to `kaggle/pilot_lr/pilot_lr.py` at the tag
- **Inputs:** `baselines/50b/final_l3_mix.pt`, sha256 `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`; Italian corpus = output of `data_it_v2` (hashes in `../data_it_v2/data.sha256`, also checked by `adapt_italian.py` and recorded in `lr_*_run_info.json`); course English corpus downloaded to `/tmp` and checked against `baselines/3b/data_manifest.json`
- **Settings:** replay 20% (64 Italian / 8 L2 / 4 QA / 4 style sequences per update); `--lr-scale` 1, 0.5, 0.25; `--end-tokens 30M` (183 updates: warmup 62, decay from 146); micro-batch 5; seed 1337; quick evaluation every 25 updates (256 Italian dev sequences, 128 English validation sequences); stop if English CE > 3.5; full evaluation on `stable_000146.pt` and `final.pt`; English benchmarks on `final.pt`
- **Selection rule (pre-declared):** lowest full-dev Italian bpb among complete runs with English CE ≤ 3.5; a difference below 0.01 bpb is a tie and the lower LR wins
- **Ledger row:** `templates/PROPOSAL.md`, "pilot (Kaggle T4), `pilot_lr_v1`"

## Checks before launch (2026-12-06)

- 71 repository tests pass (5 skipped on the Mac: no GPU / lm_eval); 6 notebook tests pass (`kaggle/pilot_lr/test_pilot_lr.py`: rule plus simulated full flow, mutation-checked).
- No credentials in any commit of the repository.
- The evaluators read the same checkpoint fields that `train.py`'s `save_checkpoint` writes for the 50B; our checkpoints come from the same function, and the smoke test reloaded them (resume, branch).
- Kaggle disk: 2.5 TB free for `/tmp`, 20 GB for outputs (about 2 GB expected).

## Commands

Working directory: the repository copy. Exit codes and seconds from `pilot_report.json` ("steps" and "runs.<lr>.steps").

| # | Command | Exit | Seconds |
|---:|---|---:|---:|
| 1 | `nvidia-smi -L \| tee /kaggle/working/gpu_uuid.txt` | 0 | 0.0 |
| 2 | `nvidia-smi -q > /kaggle/working/nvidia_smi_q.txt; nvidia-smi` | 0 | 0.7 |
| 3 | `(lscpu; echo; free -h; echo; df -h /tmp /kaggle/working) > /kaggle/working/machine.txt; cat /kaggle/working/machine.txt` | 0 | 0.0 |
| 4 | `grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt` | 0 | 0.0 |
| 5 | `/usr/bin/python3 -m pip install -q -r /tmp/requirements_no_torch.txt` | 0 | 3.8 |
| 6 | `/usr/bin/python3 -m pip install -q -r requirements-eval.txt` | 0 | 37.9 |
| 7 | `/usr/bin/python3 -m pip freeze > /kaggle/working/pip_freeze.txt` | 0 | 1.0 |
| 8 | `/usr/bin/python3 -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU'; print('GPU:', torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)" \| tee /kaggle/working/torch_version.txt` | 0 | 4.1 |
| 9 | `/usr/bin/python3 -m unittest discover -s tests -p test_adapt_italian.py -v` | 0 | 15.2 |
| 10 | `/usr/bin/python3 -m unittest discover -s tests -p test_evaluate_loss_it.py -v` | 0 | 3.8 |
| 11 | `/usr/bin/python3 -m unittest discover -s tests -p test_evaluate.py -v` | 0 | 10.2 |
| 12 | `/usr/bin/python3 scripts/download_checkpoints.py --checkpoint 50b` | 0 | 112.1 |
| 13 | `/usr/bin/python3 scripts/verify_artifacts.py --checkpoints 50b` | 0 | 3.8 |
| 14 | `/usr/bin/python3 scripts/download_data.py --data-dir /tmp/ultrafineweb_3b` | 0 | 538.7 |
| 15 | `ls -la /tmp/ultrafineweb_3b; df -h /tmp` | 0 | 2.4 |

Then, for each `<lr>` in 1, 0.5, 0.25 (`<name>` = `lr_1`, `lr_0.5`, `lr_0.25`), with `$IT=/kaggle/input/notebooks/francescopuliti/miniple-track-f-data-it/fineweb2_ita_3b`:

```bash
/usr/bin/python3 adapt_italian.py --italian-dir $IT --english-dir /tmp/ultrafineweb_3b --replay-share 0.2 \
  --end-tokens 30M --micro-batch 5 --eval-interval 25 --log-interval 1 --save-interval 1000 \
  --max-english-loss 3.5 --dtype fp16 --attn sdpa --seed 1337 --lr-scale <lr> --out-dir /tmp/pilot/<name> \
  --init-checkpoint baselines/50b/final_l3_mix.pt \
  --init-sha256 957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898
/usr/bin/python3 scripts/evaluate_loss_it.py --checkpoint /tmp/pilot/<name>/stable_000146.pt --data-dir $IT --english \
  --batch-size 4 --dtype fp16 --attn sdpa --out /kaggle/working/<name>_full_eval_before_decay.json 2>&1 | stdbuf -oL tr '\r' '\n'
/usr/bin/python3 scripts/evaluate_loss_it.py --checkpoint /tmp/pilot/<name>/final.pt --data-dir $IT --english \
  --batch-size 4 --dtype fp16 --attn sdpa --out /kaggle/working/<name>_full_eval_final.json 2>&1 | stdbuf -oL tr '\r' '\n'
/usr/bin/python3 scripts/evaluate.py --checkpoint /tmp/pilot/<name>/final.pt --data-dir baselines/validation \
  --batch-size 8 --attn sdpa --dtype fp16 --out /kaggle/working/<name>_benchmarks.json 2>&1 | stdbuf -oL tr '\r' '\n'
df -h /tmp /kaggle/working
```

| Run | Training (s) | Full eval before decay (s) | Full eval final (s) | Benchmarks (s) | Whole run (s) |
|---|---:|---:|---:|---:|---:|
| `lr_1` | 5249.1 | 275.4 | 275.5 | 371.1 | 6174.0 |
| `lr_0.5` | 5243.6 | 276.1 | 275.2 | 336.9 | 6134.7 |
| `lr_0.25` | 5244.8 | 276.4 | 276.5 | 325.3 | 6125.6 |

All exit codes 0. After each run the notebook saved the weights-only final model and deleted `/tmp/pilot/<name>`.

## Result

Development numbers (Kaggle T4, fp16, sdpa); not for the report tables.

**Training.** All runs complete, `stop_reason` none; 183 updates each; tokens per run: Italian 23,986,176, L2 2,998,272, QA 1,499,136, style 1,499,136 (exact 64/8/4/4 mix). 0 fp16 skipped updates. Median throughput about 6,160 tokens/s. Peak memory (maximum over updates): 13.54 GiB allocated, **14.04 GiB reserved** of 14.56 GiB, so the real margin on the T4 is about 0.5 GiB.

**Full evaluation** (`<name>_full_eval_before_decay.json` at update 146, `<name>_full_eval_final.json` at the end; Italian = full dev, 5,000,541 tokens; English = course validation, 128 sequences). The 50B values are from `eval_before_v1`.

| | 50B | 1× | ½× | ¼× |
|---|---:|---:|---:|---:|
| Italian bpb, before decay | 2.2154 | 1.4194 | 1.4496 | 1.5235 |
| **Italian bpb, final** | 2.2154 | **1.3657** | 1.4111 | 1.4896 |
| English CE, before decay | 2.7964 | 3.2536 | 3.0129 | 2.9043 |
| **English CE, final** | 2.7964 | **3.1855** | 2.9957 | 2.9004 |
| Gain from the decay (Italian bpb) | | −0.054 | −0.039 | −0.034 |

**English benchmarks** on the final model (`<name>_benchmarks.json`; `evaluate.py`, batch 8, sdpa, fp16; 50B from `bench_before_v3`), raw / normalized accuracy:

| | 50B | 1× | ½× | ¼× |
|---|---|---|---|---|
| HellaSwag | 0.3308 / 0.3906 | 0.3071 / 0.3451 | 0.3182 / 0.3722 | 0.3238 / 0.3799 |
| PIQA | 0.6779 / 0.6654 | 0.6300 / 0.6344 | 0.6556 / 0.6474 | 0.6665 / 0.6621 |
| ARC-Easy | 0.5829 / 0.5227 | 0.4975 / 0.4743 | 0.5404 / 0.5000 | 0.5560 / 0.5072 |
| ARC-Challenge | 0.2611 / 0.2782 | 0.2201 / 0.2474 | 0.2474 / 0.2654 | 0.2577 / 0.2782 |

**Trend (addition a), quick evaluations** (`pilot_report.json`, "quick_evaluations"; Italian = 256 dev sequences, so values differ slightly from the full dev). Italian bpb / English CE:

| Update | 1× | ½× | ¼× | Italian gap ½× − 1× |
|---:|---|---|---|---:|
| 0 | 2.2107 / 2.7964 | 2.2107 / 2.7964 | 2.2107 / 2.7964 | 0.000 |
| 25 | 1.8555 / 2.8637 | 1.9449 / 2.8239 | 2.0323 / 2.8074 | 0.089 |
| 50 | 1.6779 / 3.0205 | 1.7357 / 2.8909 | 1.8332 / 2.8413 | 0.058 |
| 75 | 1.5651 / 3.1877 | 1.6114 / 2.9648 | 1.6978 / 2.8684 | 0.046 |
| 100 | 1.4891 / 3.2320 | 1.5311 / 2.9942 | 1.6131 / 2.8859 | 0.042 |
| 125 | 1.4400 / 3.2328 | 1.4782 / 3.0061 | 1.5535 / 2.8941 | 0.038 |
| 150 | 1.4078 / 3.2540 | 1.4400 / 3.0144 | 1.5129 / 2.9049 | 0.032 |
| 175 | 1.3657 / 3.1938 | 1.4103 / 2.9988 | 1.4873 / 2.9014 | 0.045 |
| 183 | 1.3616 / 3.1855 | 1.4075 / 2.9957 | 1.4853 / 2.9004 | 0.046 |

During the constant phase the Italian gap between 1× and ½× shrank steadily (0.089 → 0.032); the decay widened it again (0.046). The English CE of 1× rose and then flattened (highest 3.254 at update 150) and fell during the decay: no sign of a degenerate run.

**Rule outcome** (`pilot_report.json`, "selection"): all three runs eligible (highest English CE 3.25 < 3.5), no tie within 0.01 bpb; **lr_scale 1.0** selected.

**Sensitivity to the English bound** (computed after the pilot): the outcome is 1× for any bound above 3.19 (+14% over the 50B); ½× for a bound between 3.00 and 3.19 (for example the course's 3B baseline, 3.008); ¼× for a bound between 2.90 and 3.00.

**Kept models** (`models/`, not in git: `*.pt` is ignored; also in the Kaggle notebook output). Weights only, keys `model`, `model_config`, `step`, `schedule`, `args`; loadable by `evaluate_loss_it.py` and `evaluate.py`. Hashes in `models.sha256`, equal to the ones the notebook computed:

| Model | sha256 | Bytes |
|---|---|---:|
| `pilot_lr_1_final_weights.pt` | `4491d96ed5811a44766a60c81217fd1a6ed59307ee869b3fbaa7518786b3906c` | 586,076,838 |
| `pilot_lr_0.5_final_weights.pt` | `12951679fa1bc307359033eb7a78352f332c991be888febeb172d69296ce6a53` | 586,077,328 |
| `pilot_lr_0.25_final_weights.pt` | `9e3e6493fd55ce38a307dc63a76b4f036f2dfa5ca46c4c06a37755b2878aae2c` | 586,077,573 |

## Decision

On 2026-12-07 the group confirmed **lr_scale 1×** (Muon 8e-4, AdamW 6e-4) for every RTX 3090 run, as selected by the pre-declared rule. The English bound of 3.5 is recorded as a guard against a degenerate run, not a limit on forgetting, together with the sensitivity above. Recorded in `templates/PROPOSAL.md` ("Changes to the plan", 7 December 2026, and the ledger) and in the diary.

## Files in this folder

`CODE_VERSION.txt`, `gpu_uuid.txt`, `lr_{1,0.5,0.25}_benchmarks.json`, `lr_{1,0.5,0.25}_full_eval_before_decay.json`, `lr_{1,0.5,0.25}_full_eval_final.json`, `lr_{1,0.5,0.25}_metrics.jsonl`, `lr_{1,0.5,0.25}_run_info.json`, `machine.txt`, `miniple-track-f-pilot-lr.log`, `models.sha256`, `models/` (not in git), `notebook_source.py`, `nvidia_smi_q.txt`, `pilot_report.json`, `pip_freeze.txt`, `torch_version.txt`
