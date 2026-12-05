# smoke_adapt_v1: Smoke test of adapt_italian.py on the real 50B

- **Status:** Done
- **Purpose:** Check that the adaptation script runs end to end (fresh, resume, branch) and measure memory and throughput for the pilot. Not an experiment.
- **When (UTC):** started 2026-12-05T20:52:04Z, finished 2026-12-05T21:14:47Z
- **Where:** Kaggle notebook `francescopuliti/miniple-track-f-smoke-adapt`, version 1; Kaggle GPU Tesla T4 (14.56 GiB), fp16, sdpa; environment in `run_info_*.json`
- **Code:** git tag `kaggle-code-v5` = Kaggle dataset `francescopuliti/miniple-trackf-code` version 5 (mounted as `/kaggle/input/datasets/francescopuliti/miniple-trackf-code`)
- **Notebook source:** `notebook_source.py` (sha256 `708a016dbb177351603ddff2472dc8127bb8d46ffc400b49c7fa20b41cc88dc1`), downloaded from Kaggle notebook version 1
- **Inputs:** `baselines/50b/final_l3_mix.pt`, sha256 `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`; Italian corpus `fineweb2_ita_3b/` = output of `data_it_v2` (train `0bb15db4…`, dev `d1de26d6…`, test `5d6164a2…`; full hashes in `../data_it_v2/data.sha256`); course English corpus `ultrafineweb_3b` downloaded to `/tmp` with `scripts/download_data.py` (hashes checked by the script against `baselines/3b/data_manifest.json`).
- **Seed:** 1337 where applicable
- **Ledger row:** `templates/PROPOSAL.md`, "smoke test (Kaggle T4)"

## Commands run by the notebook

Working directory: the repository copy (`/tmp/miniple-challenge` or equivalent). Exit code and seconds from the report.

| # | Command | Exit | Seconds |
|---:|---|---:|---:|
| 1 | `nvidia-smi` | 0 | 0.4 |
| 2 | `df -h /tmp /kaggle/working` | 0 | 0.0 |
| 3 | `grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt` | 0 | 0.0 |
| 4 | `/usr/bin/python3 -m pip install -q -r /tmp/requirements_no_torch.txt` | 0 | 4.2 |
| 5 | `/usr/bin/python3 -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU'; print('GPU:', torch.cuda.get_device_name(0), torch.__version__)"` | 0 | 8.0 |
| 6 | `/usr/bin/python3 -m unittest discover -s tests -p test_adapt_italian.py -v` | 0 | 15.2 |
| 7 | `/usr/bin/python3 scripts/download_checkpoints.py --checkpoint 50b` | 0 | 18.4 |
| 8 | `/usr/bin/python3 scripts/verify_artifacts.py --checkpoints 50b` | 0 | 3.9 |
| 9 | `/usr/bin/python3 scripts/download_data.py --data-dir /tmp/ultrafineweb_3b` | 0 | 138.0 |
| 10 | `ls -la /tmp/ultrafineweb_3b; df -h /tmp` | 0 | 0.0 |
| 11 | `/usr/bin/python3 /tmp/probe.py 20 2>&1 \| tee /kaggle/working/probe_20.txt` | 1 | 9.4 |
| 12 | `/usr/bin/python3 /tmp/probe.py 16 2>&1 \| tee /kaggle/working/probe_16.txt` | 1 | 7.7 |
| 13 | `/usr/bin/python3 /tmp/probe.py 10 2>&1 \| tee /kaggle/working/probe_10.txt` | 1 | 7.0 |
| 14 | `/usr/bin/python3 /tmp/probe.py 8 2>&1 \| tee /kaggle/working/probe_8.txt` | 1 | 7.7 |
| 15 | `/usr/bin/python3 /tmp/probe.py 5 2>&1 \| tee /kaggle/working/probe_5.txt` | 0 | 12.6 |
| 16 | `/usr/bin/python3 adapt_italian.py --italian-dir /kaggle/input/notebooks/francescopuliti/miniple-track-f-data-it/fineweb2_ita_3b --english-dir /tmp/ultrafineweb_3b --replay-share 0.2 --lr-scale 0.5 --warmup-tokens 1310720 --micro-batch 5 --eval-interval 8 --log-interval 1 --max-english-loss 3.5 --dtype fp16 --attn sdpa --out-dir /tmp/smoke/main --init-checkpoint baselines/50b/final_l3_mix.pt --init-sha256 957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898 --end-tokens 3932160 --branch-tokens 2621440 --save-interval 10` | 0 | 781.4 |
| 17 | `/usr/bin/python3 adapt_italian.py --italian-dir /kaggle/input/notebooks/francescopuliti/miniple-track-f-data-it/fineweb2_ita_3b --english-dir /tmp/ultrafineweb_3b --replay-share 0.2 --lr-scale 0.5 --warmup-tokens 1310720 --micro-batch 5 --eval-interval 8 --log-interval 1 --max-english-loss 3.5 --dtype fp16 --attn sdpa --out-dir /tmp/smoke/resumed --resume /tmp/smoke/resumed/latest.pt --end-tokens 3932160 --save-interval 10` | 0 | 175.6 |
| 18 | `/usr/bin/python3 adapt_italian.py --italian-dir /kaggle/input/notebooks/francescopuliti/miniple-track-f-data-it/fineweb2_ita_3b --english-dir /tmp/ultrafineweb_3b --replay-share 0.2 --lr-scale 0.5 --warmup-tokens 1310720 --micro-batch 5 --eval-interval 8 --log-interval 1 --max-english-loss 3.5 --dtype fp16 --attn sdpa --out-dir /tmp/smoke/branch --branch-from /tmp/smoke/main/stable_000013.pt --end-tokens 2621440 --save-interval 10` | 0 | 148.3 |

## Result

Micro-batch 5 fits (13.5 GiB peak), 8 or more run out of memory; about 6,700 tokens/s; no fp16 skipped updates; exact 64/8/4/4 mixture; resume matches the uninterrupted run (evaluations equal to 4 decimals, weights within 1.7e-4); branch decays as planned. Queued about 8.5 h before starting.

## Decision

Pilot with micro-batch 5 (about 75 min per 30M-token run).

## Files in this folder

`metrics_branch.jsonl`, `metrics_main.jsonl`, `metrics_resumed.jsonl`, `miniple-track-f-smoke-adapt.log`, `notebook_source.py`, `probe_10.txt`, `probe_16.txt`, `probe_20.txt`, `probe_5.txt`, `probe_8.txt`, `run_info_branch.json`, `run_info_main.json`, `smoke_report.json`
