# setup_v1: Kaggle environment check

- **Status:** Done
- **Purpose:** Check that the Kaggle T4 can run the repository: tests, 50B checkpoint verification, English validation CE in fp16 and fp32.
- **When (UTC):** started 2026-12-02T16:32:41Z, finished 2026-12-02T16:35:40Z
- **Where:** Kaggle notebook `francescopuliti/miniple-track-f-setup`, version 1; Kaggle GPU Tesla T4 (Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0); full package list in `pip_freeze.txt`
- **Code:** git tag `kaggle-code-v1` = Kaggle dataset `francescopuliti/miniple-trackf-code` version 1 (mounted as `/kaggle/input/datasets/francescopuliti/miniple-trackf-code`)
- **Notebook source:** `notebook_source.py` (sha256 `c971ef238f2b18aa5f1beed7b2f1f6c01fb46ef61452faa37413823d0b1af337`), downloaded from Kaggle notebook version 1
- **Inputs:** `baselines/50b/final_l3_mix.pt`, sha256 `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`; frozen English validation `baselines/validation/val_l2.bin`.
- **Seed:** 1337 where applicable
- **Ledger row:** `templates/PROPOSAL.md`, "setup (Kaggle T4)"

## Commands run by the notebook

Working directory: the repository copy (`/tmp/miniple-challenge` or equivalent). Exit code and seconds from the report.

| # | Command | Exit | Seconds |
|---:|---|---:|---:|
| 1 | `nvidia-smi` | 0 | 0.3 |
| 2 | `grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt \|\| true` | 0 | 0.0 |
| 3 | `/usr/bin/python3 -m pip install -q -r /tmp/requirements_no_torch.txt` | 0 | 5.3 |
| 4 | `/usr/bin/python3 scripts/check_starter.py` | 0 | 1.3 |
| 5 | `/usr/bin/python3 scripts/verify_artifacts.py --checkpoints none` | 0 | 0.2 |
| 6 | `/usr/bin/python3 -m unittest discover -s tests -v` | 0 | 21.4 |
| 7 | `/usr/bin/python3 scripts/download_checkpoints.py --checkpoint 50b` | 0 | 40.5 |
| 8 | `/usr/bin/python3 scripts/verify_artifacts.py --checkpoints 50b` | 0 | 4.2 |

## Result

51/51 tests pass. English validation CE: fp16 2.79636, fp32 2.79629 (3090 BF16 reference 2.799718).

## Decision

Use the T4 with fp16 and sdpa attention for development runs.

## Files in this folder

`miniple-track-f-setup.log`, `notebook_source.py`, `pip_freeze.txt`, `setup_report.json`
