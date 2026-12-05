# bench_before_v3: 4 English benchmarks on the 50B

- **Status:** Done
- **Purpose:** Run the four zero-shot English benchmarks on the 50B and compare with the official RTX 3090 values.
- **When (UTC):** started 2026-12-02T21:17:46Z, finished 2026-12-02T21:24:59Z
- **Where:** Kaggle notebook `francescopuliti/miniple-track-f-bench-before`, version 3; Kaggle GPU Tesla T4 (Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0) (batch 8); versions in `versions.txt`
- **Code:** git tag `kaggle-code-v4` = Kaggle dataset `francescopuliti/miniple-trackf-code` version 4 (mounted as `/kaggle/input/datasets/francescopuliti/miniple-trackf-code`)
- **Notebook source:** `notebook_source.py` (sha256 `4364425bc4a9a4321d679a5a5f6bedd9ae977677fd98c50a5c7f71dccf54d97f`), downloaded from Kaggle notebook version 3
- **Inputs:** `baselines/50b/final_l3_mix.pt`, sha256 `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`.
- **Seed:** 1337 where applicable
- **Ledger row:** `templates/PROPOSAL.md`, "bench_before v3 (Kaggle T4)"

## Commands run by the notebook

Working directory: the repository copy (`/tmp/miniple-challenge` or equivalent). Exit code and seconds from the report.

| # | Command | Exit | Seconds |
|---:|---|---:|---:|
| 1 | `nvidia-smi` | 0 | 0.4 |
| 2 | `grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt` | 0 | 0.0 |
| 3 | `/usr/bin/python3 -m pip install -q -r /tmp/requirements_no_torch.txt` | 0 | 4.5 |
| 4 | `/usr/bin/python3 -m pip install -q -r requirements-eval.txt` | 0 | 34.3 |
| 5 | `/usr/bin/python3 -m pip freeze \| grep -i -E '^(torch\|lm.eval\|datasets\|tokenizers\|numpy)' \| tee /kaggle/working/versions.txt` | 0 | 0.9 |
| 6 | `/usr/bin/python3 -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU'; print('GPU:', torch.cuda.get_device_name(0))"` | 0 | 8.8 |
| 7 | `/usr/bin/python3 -m unittest discover -s tests -p test_evaluate.py -v` | 0 | 14.1 |
| 8 | `/usr/bin/python3 scripts/download_checkpoints.py --checkpoint 50b` | 0 | 10.2 |
| 9 | `/usr/bin/python3 scripts/verify_artifacts.py --checkpoints 50b` | 0 | 3.9 |
| 10 | `/usr/bin/python3 scripts/evaluate.py --checkpoint baselines/50b/final_l3_mix.pt --data-dir baselines/validation --batch-size 8 --attn sdpa --dtype fp16 --out /kaggle/working/bench_50b_t4_fp16.json 2>&1 \| stdbuf -oL tr '\r' '\n'` | 0 | 339.8 |

## Result

HellaSwag acc_norm 0.3906, PIQA acc 0.6779, ARC-Easy acc 0.5829, ARC-Challenge acc_norm 0.2782; all within 0.0033 (< 2 standard errors) of the 3090 reference. Details in `bench_50b_t4_fp16.json`.

## Decision

The T4 is trusted for development measurements.

## Files in this folder

`bench_50b_t4_fp16.json`, `bench_before_report.json`, `miniple-track-f-bench-before.log`, `notebook_source.py`, `versions.txt`
