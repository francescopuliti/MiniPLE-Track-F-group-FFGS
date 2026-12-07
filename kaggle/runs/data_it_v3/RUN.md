# data_it_v3: Italian corpus re-prepared without benchmark contamination

- **Status:** Running
- **Purpose:** remove every document that contains an item of the eleven Italian benchmarks from train, dev and test, before the RTX 3090 runs. See `templates/PROPOSAL.md`, Final evaluation, "Decontamination"; the rule was measured and kept in `decon_count_v1`.
- **Authorised:** 7 December 2026, group (Francesco Puliti): "sì, lancia il notebook data_it_v3".
- **When (UTC):** launched 2026-12-07 (see the report for the start and end times)
- **Where:** Kaggle notebook `francescopuliti/miniple-track-f-data-it-v3`, version 1, on a Kaggle CPU session (no GPU). This is a new notebook, so the `data_it_v2` output stays mountable.
- **Code:** git tag `run/data_it_v3`. The code is Kaggle dataset `francescopuliti/miniple-trackf-code` version 7 (tag `kaggle-code-v7`, commit `e442050`). The notebook checks the sha256 of five files and copies `CODE_VERSION.txt` into its output.
- **Notebook source:** `kaggle/data_it_v3/data_it_v3.py`; the exact source is downloaded into this folder after the run as `notebook_source.py`.
- **Inputs:**
  - FineWeb2 `ita_Latn` at revision `af9c13333eb981300149d5ca60a8e9d659b276b9`, downloaded inside the notebook and checked against the LFS sha256.
  - The benchmark texts, rebuilt inside the notebook by `scripts/collect_benchmark_texts.py`. The notebook stops unless their sha256 is `72b13a566eda772523a82f150280ac05b705d80b2bc50e20e5727a3ddecf180e`.
  - `data_it_v2`, mounted read-only for the comparison. The notebook stops unless the sha256 of its `data.sha256` is `29b83ca949f1d6a79b172fc0db79bfcfa6dc1fef1b2274142fb273cc316a85cf`.
- **Settings:** the same as `data_it_v2`: `--train-tokens 3000000000 --dev-tokens 5000000 --test-tokens 5000000 --seed 1337`, n-gram 13, shuffle window 32. On top of that, `--benchmark-texts`, with the rule of the PROPOSAL and no minimum item length.
- **Ledger row:** `templates/PROPOSAL.md`, "data_it v3 (Kaggle CPU)" (added when the result is recorded).

## Checks the notebook makes

1. Code sha256 and `CODE_VERSION.txt`; the identity of the mounted `data_it_v2`.
2. The offline tests of both scripts.
3. The sha256 of the benchmark texts.
4. `sha256sum -c data.sha256`, and file sizes against `metadata.json`.
5. The comparison with `data_it_v2`:
   - train has the same number of tokens;
   - the train document sequence is v2's, minus the removed documents, followed by new ones, and the removed documents number at most the train exclusions;
   - dev is v2's dev minus the excluded documents, followed by the next ones;
   - no excluded document is in test.

## Commands

To be copied from `data_it_v3_report.json` after the run.

## Result

Pending.

## Decision

Pending.

## Files in this folder

`RUN.md`. After the run, the notebook source, the report, `metadata.json`, `data.sha256` and the exclusion manifest are added here.
