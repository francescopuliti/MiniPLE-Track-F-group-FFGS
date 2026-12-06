# pilot_lr_v1: pilot, choice of the peak learning rate

- **Status:** Running (launched 2026-12-06 00:13 UTC; no queue, status RUNNING immediately)
- **Purpose:** choose the peak LR for every RTX 3090 run (templates/PROPOSAL.md, "Pilot" and "Changes to the plan", 6 December 2026). Development run.
- **Authorised:** by the group on 2026-12-06 ("puoi lanciare il pilota"), after the checks listed below
- **When (UTC):** pushed 2026-12-06T00:13:02Z; started and finished: see `pilot_report.json` once downloaded
- **Where:** Kaggle notebook `francescopuliti/miniple-track-f-pilot-lr`, version 1, Tesla T4, fp16, sdpa. GPU UUID, driver, CPU/RAM/disk and packages are in `gpu_uuid.txt`, `nvidia_smi_q.txt`, `machine.txt` and `pip_freeze.txt` (outputs)
- **Code:** git tag `run/pilot_lr_v1` = commit `676feeb73d6a579df8296b128d857260d2aa93cb` = tag `kaggle-code-v6` (Kaggle dataset `francescopuliti/miniple-trackf-code` version 6). Version 6 was downloaded after the upload and matched the commit file by file, except for the expected differences: `CODE_VERSION.txt` added, `templates/PROPOSAL.md` left out (personal data)
- **Notebook source:** `notebook_source.py` (sha256 `84308c9b2efb64b9f0e8d4038d33a1bd08575fd57978d83e12c240afcaa29613`), downloaded from Kaggle notebook version 1 and identical to `kaggle/pilot_lr/pilot_lr.py` at the tag
- **Inputs:** `baselines/50b/final_l3_mix.pt`, sha256 `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`; Italian corpus = output of `data_it_v2` (hashes in `../data_it_v2/data.sha256`); course English corpus downloaded to `/tmp` and checked against `baselines/3b/data_manifest.json`
- **Settings:** replay 20% (64 Italian / 8 L2 / 4 QA / 4 style sequences per update); `--lr-scale` 1, 0.5, 0.25; `--end-tokens 30M` (183 updates: warmup 62, decay from 146); micro-batch 5; seed 1337; quick evaluation every 25 updates (256 Italian dev sequences, 128 English validation sequences); stop if English CE > 3.5; full evaluation on `stable_000146.pt` and `final.pt`; English benchmarks on `final.pt`
- **Selection rule (pre-declared):** lowest full-dev Italian bpb among complete runs with English CE ≤ 3.5; a difference below 0.01 bpb is a tie and the lower LR wins
- **Ledger row:** `templates/PROPOSAL.md`, "pilot (Kaggle T4), `pilot_lr_v1`"

## Checks before launch (2026-12-06)

- 71 repository tests pass (5 skipped on the Mac: no GPU / lm_eval); 6 notebook tests pass (`kaggle/pilot_lr/test_pilot_lr.py`: rule plus simulated full flow, mutation-checked).
- No credentials in any commit of the repository.
- The evaluators read the same checkpoint fields that `train.py`'s `save_checkpoint` writes for the 50B; our checkpoints come from the same function, and the smoke test reloaded them (resume, branch).
- Kaggle disk: 2.5 TB free for `/tmp`, 20 GB for outputs (about 2 GB expected).

## Commands

Listed with exit codes and durations in `pilot_report.json` ("steps", and per run "runs.<lr>.steps") after download.

## Result

Pending.

## Decision

Pending: the rule's outcome is confirmed by the group and recorded in PROPOSAL.md.
