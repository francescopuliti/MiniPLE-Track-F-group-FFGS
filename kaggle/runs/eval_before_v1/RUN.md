# eval_before_v1: 50B before adaptation: Italian dev and English validation

- **Status:** Done
- **Purpose:** Measure the starting point of the 50B on the full Italian dev split and the English validation, in fp16 and fp32.
- **When (UTC):** started 2026-12-02T20:45:01Z, finished 2026-12-02T21:01:17Z
- **Where:** Kaggle notebook `francescopuliti/miniple-track-f-eval-before`, version 1; Kaggle GPU Tesla T4 (Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0)
- **Code:** git tag `kaggle-code-v2` = Kaggle dataset `francescopuliti/miniple-trackf-code` version 2 (mounted as `/kaggle/input/datasets/francescopuliti/miniple-trackf-code`)
- **Notebook source:** `notebook_source.py` (sha256 `5a47ce6ea43ad61bb01a0b8976b31e07d18ff2697f0a75749f7b8d277f43877e`), downloaded from Kaggle notebook version 1
- **Inputs:** `baselines/50b/final_l3_mix.pt`, sha256 `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`; Italian corpus `fineweb2_ita_3b/` = output of `data_it_v2` (train `0bb15db4…`, dev `d1de26d6…`, test `5d6164a2…`; full hashes in `../data_it_v2/data.sha256`).
- **Seed:** 1337 where applicable
- **Ledger row:** `templates/PROPOSAL.md`, "eval_before (Kaggle T4)"

## Commands run by the notebook

Working directory: the repository copy (`/tmp/miniple-challenge` or equivalent). Exit code and seconds from the report.

| # | Command | Exit | Seconds |
|---:|---|---:|---:|
| 1 | `nvidia-smi` | 0 | 0.4 |
| 2 | `grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt` | 0 | 0.0 |
| 3 | `/usr/bin/python3 -m pip install -q -r /tmp/requirements_no_torch.txt` | 0 | 5.0 |
| 4 | `/usr/bin/python3 -m unittest discover -s tests -p test_evaluate_loss_it.py -v` | 0 | 10.5 |
| 5 | `/usr/bin/python3 scripts/download_checkpoints.py --checkpoint 50b` | 0 | 50.7 |
| 6 | `/usr/bin/python3 scripts/verify_artifacts.py --checkpoints 50b` | 0 | 3.9 |
| 7 | `/usr/bin/python3 scripts/evaluate_loss_it.py --checkpoint baselines/50b/final_l3_mix.pt --data-dir /kaggle/input/notebooks/francescopuliti/miniple-track-f-data-it/fineweb2_ita_3b --english --dtype fp16 --attn sdpa --out /kaggle/working/eval_50b_dev_fp16.json` | 0 | 264.1 |
| 8 | `/usr/bin/python3 scripts/evaluate_loss_it.py --checkpoint baselines/50b/final_l3_mix.pt --data-dir /kaggle/input/notebooks/francescopuliti/miniple-track-f-data-it/fineweb2_ita_3b --english --dtype fp32 --attn sdpa --out /kaggle/working/eval_50b_dev_fp32.json` | 0 | 600.4 |

## Result

Italian dev CE 4.221075 (fp16) / 4.221052 (fp32), 2.21544 / 2.21542 bits per byte (2,441 windows); English CE 2.79636 / 2.79629.

## Decision

Starting point recorded (development measurement; re-measured on the RTX 3090 for the report).

## Files in this folder

`eval_50b_dev_fp16.json`, `eval_50b_dev_fp32.json`, `eval_before_report.json`, `miniple-track-f-eval-before.log`, `notebook_source.py`
