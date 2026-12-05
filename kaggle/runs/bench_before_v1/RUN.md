# bench_before_v1: 4 English benchmarks on the 50B (attempt 1)

- **Status:** Failed
- **Purpose:** Run HellaSwag, PIQA, ARC-Easy and ARC-Challenge on the 50B with fp16 and sdpa.
- **When (UTC):** started 2026-12-02T21:08:20Z, finished not reached (stopped)
- **Where:** Kaggle notebook `francescopuliti/miniple-track-f-bench-before`, version 1; Kaggle GPU Tesla T4 (Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0); versions in `versions.txt`
- **Code:** git tag `kaggle-code-v3` = Kaggle dataset `francescopuliti/miniple-trackf-code` version 3 (mounted as `/kaggle/input/datasets/francescopuliti/miniple-trackf-code`)
- **Notebook source:** `notebook_source.py` (sha256 `31f42c4e80458c1959353f8fb58931a569d533bf59f8d6dc0f654b33c6d4cddc`), downloaded from Kaggle notebook version 1
- **Inputs:** `baselines/50b/final_l3_mix.pt`, sha256 `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`.
- **Seed:** 1337 where applicable
- **Ledger row:** `templates/PROPOSAL.md`, "bench_before v1–v2 (Kaggle T4)"

## Commands run by the notebook

Working directory: the repository copy (`/tmp/miniple-challenge` or equivalent). Exit code and seconds from the report.

| # | Command | Exit | Seconds |
|---:|---|---:|---:|
| 1 | `nvidia-smi` | 0 | 0.4 |
| 2 | `grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt` | 0 | 0.0 |
| 3 | `/usr/bin/python3 -m pip install -q -r /tmp/requirements_no_torch.txt` | 0 | 4.5 |
| 4 | `/usr/bin/python3 -m pip install -q -r requirements-eval.txt` | 0 | 35.6 |
| 5 | `/usr/bin/python3 -m pip freeze \| grep -i -E '^(torch\|lm.eval\|datasets\|tokenizers\|numpy)' \| tee /kaggle/working/versions.txt` | 0 | 1.0 |
| 6 | `/usr/bin/python3 -m unittest discover -s tests -p test_evaluate.py -v` | 1 | 18.6 |

## Result

Stopped by `tests/test_evaluate.py`: the test had only been checked on a machine without GPU.

## Decision

Fix the test so it works with and without a GPU (code v4).

## Files in this folder

`bench_before_report.json`, `miniple-track-f-bench-before.log`, `notebook_source.py`, `versions.txt`
