# data_it_v1_failed: Italian corpus preparation (attempt 1)

- **Status:** Failed
- **Purpose:** Build the Italian corpus (FineWeb2 `ita_Latn` @ `af9c13333eb981300149d5ca60a8e9d659b276b9`, seed 1337).
- **When (UTC):** started 2026-12-02T16:41:50Z, finished not reached (stopped)
- **Where:** Kaggle notebook `francescopuliti/miniple-track-f-data-it`, version 1; Kaggle CPU session (4 CPUs, Python 3.13.18)
- **Code:** git tag `kaggle-code-v1` = Kaggle dataset `francescopuliti/miniple-trackf-code` version 1 (mounted as `/kaggle/input/datasets/francescopuliti/miniple-trackf-code`)
- **Notebook source:** `notebook_source.py` (sha256 `208d9ee9dc6ec8e786b7314724ae4c6a28962e38b08f9a90dafb2276259af594`), downloaded from Kaggle notebook version 1
- **Inputs:** FineWeb2 `ita_Latn` at the pinned revision (downloaded inside the notebook).
- **Seed:** 1337 where applicable
- **Ledger row:** `templates/PROPOSAL.md`, "data_it v1 (Kaggle CPU)"

## Commands run by the notebook

Working directory: the repository copy (`/tmp/miniple-challenge` or equivalent). Exit code and seconds from the report.

| # | Command | Exit | Seconds |
|---:|---|---:|---:|
| 1 | `df -h /tmp /kaggle/working \| cat` | 0 | 0.0 |
| 2 | `free -g \| cat` | 0 | 0.0 |
| 3 | `grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt` | 0 | 0.0 |
| 4 | `/usr/bin/python3 -m pip install -q -r /tmp/requirements_no_torch.txt` | 0 | 7.9 |
| 5 | `/usr/bin/python3 -m unittest tests.test_prepare_italian_data -v` | 1 | 0.2 |

## Result

Stopped before preparation: `python -m unittest tests.test_prepare_italian_data` imported a `tests` package preinstalled on Kaggle instead of the repository tests.

## Decision

Discover tests by path (`unittest discover -s tests`).

## Files in this folder

`miniple-track-f-data-it.log`, `notebook_source.py`, `prepare_report.json`
