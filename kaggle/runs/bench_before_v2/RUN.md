# bench_before_v2: 4 English benchmarks on the 50B (attempt 2)

- **Status:** Failed
- **Purpose:** Same as attempt 1, after the test fix.
- **When (UTC):** started 2026-12-02T21:14:58Z, finished not reached (stopped)
- **Where:** Kaggle notebook `francescopuliti/miniple-track-f-bench-before`, version 2; Kaggle GPU Tesla T4 (Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0); versions in `versions.txt`
- **Code:** git tag `kaggle-code-v3` = Kaggle dataset `francescopuliti/miniple-trackf-code` version 3 (mounted as `/kaggle/input/datasets/francescopuliti/miniple-trackf-code`)
- **Notebook source:** `notebook_source.py` (sha256 `46d4625d2075574b3d01a1b2eb7078367901393825a5408c262b6ca246717c7b`), downloaded from Kaggle notebook version 2
- **Inputs:** `baselines/50b/final_l3_mix.pt`, sha256 `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`.
- **Seed:** 1337 where applicable
- **Ledger row:** `templates/PROPOSAL.md`, "bench_before v1–v2 (Kaggle T4)"

## Commands run by the notebook

Working directory: the repository copy (`/tmp/miniple-challenge` or equivalent). Exit code and seconds from the report.

| # | Command | Exit | Seconds |
|---:|---|---:|---:|
| 1 | `nvidia-smi` | 0 | 0.4 |
| 2 | `grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt` | 0 | 0.0 |
| 3 | `/usr/bin/python3 -m pip install -q -r /tmp/requirements_no_torch.txt` | 0 | 5.1 |
| 4 | `/usr/bin/python3 -m pip install -q -r requirements-eval.txt` | 0 | 36.6 |
| 5 | `/usr/bin/python3 -m pip freeze \| grep -i -E '^(torch\|lm.eval\|datasets\|tokenizers\|numpy)' \| tee /kaggle/working/versions.txt` | 0 | 1.0 |
| 6 | `/usr/bin/python3 -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU'; print('GPU:', torch.cuda.get_device_name(0))"` | 0 | 10.5 |
| 7 | `/usr/bin/python3 -m unittest discover -s tests -p test_evaluate.py -v` | 1 | 13.3 |

## Result

Same failure: Kaggle mounted code v3 although v4 had just been uploaded (the log shows the old test).

## Decision

Every notebook checks the sha256 of the code files it needs before running.

## Files in this folder

`bench_before_report.json`, `miniple-track-f-bench-before.log`, `notebook_source.py`, `versions.txt`
