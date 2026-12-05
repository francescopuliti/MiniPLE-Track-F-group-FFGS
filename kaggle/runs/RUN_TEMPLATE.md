# <run folder name>: <short title>

- **Status:** Planned / Running / Done / Failed / Stopped
- **Purpose:** <which question or decision this run serves; link the decision in PROPOSAL.md>
- **Authorised:** <date and who gave the go>
- **When (UTC):** queued <…>, started <…>, finished <…>
- **Where:** <Kaggle notebook id and version, or RTX 3090 host>; GPU model and UUID, driver, CUDA, torch, precision, attention backend; full package list in `pip_freeze.txt`
- **Code:** git tag `run/<folder name>` (commit `<hash>`); Kaggle code dataset version `<N>` (tag `kaggle-code-v<N>`); the notebook reports the commit it found in `CODE_VERSION.txt`
- **Notebook source:** `notebook_source.py` (sha256 `<…>`)
- **Inputs:** checkpoint path and sha256; data directories and sha256 (or the manifest checked)
- **Settings:** replay share and mix, lr_scale, token budget (`--end-tokens`), warmup, decay fraction, micro-batch, seed, evaluation interval, stopping thresholds
- **Ledger row:** `templates/PROPOSAL.md`, "<row name>"

## Commands

Exact command lines, in order, with exit code and duration (copied from the notebook report).

## Result

Measured numbers only, with their file. Development runs say so.

## Decision

What was decided because of this run, and where it was recorded (PROPOSAL.md, diary).

## Files in this folder

<list>
