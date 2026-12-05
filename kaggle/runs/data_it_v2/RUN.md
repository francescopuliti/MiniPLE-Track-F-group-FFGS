# data_it_v2: Italian corpus preparation

- **Status:** Done
- **Purpose:** Build the Italian corpus (FineWeb2 `ita_Latn` @ `af9c13333eb981300149d5ca60a8e9d659b276b9`, seed 1337): train 3B tokens, dev and test about 5M tokens each.
- **When (UTC):** started 2026-12-02T16:43:24Z, finished 2026-12-02T18:38:59Z
- **Where:** Kaggle notebook `francescopuliti/miniple-track-f-data-it`, version 2; Kaggle CPU session (4 CPUs, Python 3.13.18)
- **Code:** git tag `kaggle-code-v1` = Kaggle dataset `francescopuliti/miniple-trackf-code` version 1 (mounted as `/kaggle/input/datasets/francescopuliti/miniple-trackf-code`)
- **Notebook source:** `notebook_source.py` (sha256 `6cd937a21887b2b18e3509da592468b278b15d241d3eea307c0649f83ee12815`), downloaded from Kaggle notebook version 2
- **Inputs:** FineWeb2 `ita_Latn` at the pinned revision (downloaded inside the notebook).
- **Seed:** 1337 where applicable
- **Ledger row:** `templates/PROPOSAL.md`, "data_it v2 (Kaggle CPU)"

## Commands run by the notebook

Working directory: the repository copy (`/tmp/miniple-challenge` or equivalent). Exit code and seconds from the report.

| # | Command | Exit | Seconds |
|---:|---|---:|---:|
| 1 | `df -h /tmp /kaggle/working \| cat` | 0 | 0.0 |
| 2 | `free -g \| cat` | 0 | 0.0 |
| 3 | `grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt` | 0 | 0.0 |
| 4 | `/usr/bin/python3 -m pip install -q -r /tmp/requirements_no_torch.txt` | 0 | 5.2 |
| 5 | `/usr/bin/python3 -m unittest discover -s tests -p test_prepare_italian_data.py -v` | 0 | 4.8 |
| 6 | `/usr/bin/python3 prepare_italian_data.py --out-dir /kaggle/working/fineweb2_ita_3b --cache-dir /tmp/fineweb2_ita_cache --train-tokens 3000000000 --dev-tokens 5000000 --test-tokens 5000000 --seed 1337` | 0 | 6891.0 |
| 7 | `sha256sum -c data.sha256` | 0 | 22.6 |

## Result

train 3,000,000,001 / dev 5,000,541 / test 5,001,665 tokens; hashes in `data.sha256` verified; dev and test identical to the Mac trial. Details in `prepare_report.json` and `metadata.json`.

## Decision

Corpus frozen. Output kept as the notebook output (mounted by later notebooks through `kernel_sources`).

## Files in this folder

`data.sha256`, `metadata.json`, `miniple-track-f-data-it.log`, `notebook_source.py`, `prepare_report.json`
