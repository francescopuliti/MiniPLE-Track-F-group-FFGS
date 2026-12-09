# eval_50b_dev_v3: the 50B measured again on the decontaminated Italian dev split

- **Status:** Running
- **Purpose:** the starting point of every comparison on the Italian dev split adopted on 9 December 2026 (`data_it_v3`). `templates/PROPOSAL.md` (Known risks) says that Italian dev values measured before the re-preparation, including the 50B's 2.2154 bpb (`eval_before_v1`), are measured again on the new dev and only the new values are compared. Development run.
- **Authorised:** 9 December 2026, group (Francesco Puliti): "sì, rimisura il 50B sul nuovo dev".
- **When (UTC):** launched 2026-12-09 (start and end from the report after the run).
- **Where:** Kaggle notebook `francescopuliti/miniple-track-f-eval-50b-dev-v3`, version 1, Kaggle T4; GPU UUID, driver, torch and packages are saved by the notebook.
- **Code:** git tag `run/eval_50b_dev_v3`. The code is Kaggle dataset `francescopuliti/miniple-trackf-code` version 7 (tag `kaggle-code-v7`, commit `e442050`), with no new upload.
  - The evaluator `scripts/evaluate_loss_it.py`, its test, `train.py`, `model.py` and `tokenizer_utils.py` are unchanged since `eval_before_v1` (`kaggle-code-v2`).
  - Since `e442050`, `miniple-challenge/` has changed only in `templates/PROPOSAL.md`, which is never uploaded.
  - The notebook checks the sha256 of these five files and copies `CODE_VERSION.txt`.
- **Notebook source:** `kaggle/eval_50b_dev_v3/eval_50b_dev_v3.py`; the exact source is downloaded here after the run as `notebook_source.py`.
- **Inputs:**
  - `baselines/50b/final_l3_mix.pt`, downloaded and checked by `scripts/verify_artifacts.py` (sha256 `957249a4…7898`).
  - Corpus v3: the output of `data_it_v3`. The notebook stops unless the sha256 of its `data.sha256` is `ddd0e784…ed01`, and the evaluator checks the dev file against it.
  - Corpus v2: the output of `data_it_v2`, used for the control. The notebook stops unless the sha256 of its `data.sha256` is `29b83ca9…5cf`.
- **Settings:** the same as `eval_before_v1`: full dev split, English validation (128 × 2048), sdpa attention, batch 4. There are three measurements:
  1. dev v3 in fp16, the development precision of the pilot and the later T4 runs;
  2. dev v3 in fp32, as a precision check;
  3. dev v2 in fp16, as a control. It must reproduce `eval_before_v1` (Italian CE 4.221075) within 1e-4, so that the change between v2 and v3 comes from the data, not from the run.
- **Ledger row:** `templates/PROPOSAL.md`, "eval_before v3 (Kaggle T4)" (added when the result is recorded, with the group's go).

## Checks before launch (2026-12-09)

- 6 notebook tests pass (`kaggle/eval_50b_dev_v3/test_eval_50b_dev_v3.py`):
  - the pinned hashes match the committed code and the run records;
  - the control and comparison logic;
  - the whole flow with simulated commands, and stops on wrong inputs.
- 8 mutants of the notebook, all killed. The first test version let 2 survive (evaluation flags, fp32 difference), and the tests were strengthened.

## Commands

To be copied from `eval_50b_dev_v3_report.json` after the run.

## Result

Pending.

## Decision

Pending.

## Files in this folder

`RUN.md`. After the run: the notebook source, the report, the three evaluation outputs and the environment files.
