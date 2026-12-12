# rtx3090_20261211: the RTX 3090 session on Vast.ai (setup, smoke run, 50B, A, B, final test)

- **Status:** Done. Every command exited 0, except the smoke run's planned Ctrl-C (see "Notes").
- **Purpose:** the final runs of the reduced plan of 11 December 2026 (PROPOSAL, "Changes to the plan"), on one instance, following `vast/PROCEDURE.md`:
  - phase 1: setup;
  - phase 2: smoke run and the 50B evaluation;
  - phases 3–5: A, B, their branches, their evaluations and the final test.
- **Authorised:** group (Francesco Puliti):
  - 11 December 2026: rental ("noleggiamola adesso"), "sì, procedi con la fase 1", "sì, procedi con la fase 2";
  - 12 December 2026, 00:07 UTC (11 December, local time): "sì, dai il via alle fasi 3–5";
  - destroy: after the verified final pull, on the operator's report;
  - this record: "sì, procedi con i passi 1 e 2".
- **When (UTC):**
  - instance active from about 22:25 on 2026-12-11;
  - code pushed 22:27:43;
  - preflight 22:40:48–23:00:57;
  - chain of phases 3–5 started 00:07:46 on 2026-12-12 and ended 11:28:21 (`EXIT=0`);
  - final verified pull 11:56:52;
  - destroyed by the group shortly after; the exact time was not recorded.
- **Where:** Vast.ai, offer `m:72329` in Belgium, instance `C.65351904`. Template `trackf-cuda128`:
  - image `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04`;
  - SSH launch mode with direct SSH;
  - 100 GB disk.
  
  The SSH host key is ED25519 `SHA256:MTHRPt/h4HxySjhhNxC+CSbT1r9U3MBcgJX+AR/vkhw`. The address was `79.226.155.218:40010` until about 02:30 UTC on 12 December, then `87.169.222.79:40010` (see "Notes").
- **Hardware and software:**
  - 1 × RTX 3090, UUID `GPU-08fbbb73-06aa-d456-5d1c-cd8b48df18ed`;
  - driver 595.99.02, CUDA 13.2, power cap 300 W, 8 CPU cores, 47 GB RAM;
  - Ubuntu 24.04.1, Python 3.12.3, torch 2.8.0+cu128;
  - bf16, FlashAttention, Liger loss.
  
  The environment of every segment is in `sessions/…/segments/*/environment.json` and `nvidia_smi_q.txt`. Packages are in `instance_extra/install_logs/*_pip_freeze.txt`: version check 85 pinned, 0 mismatches.
- **Price and spend:**
  - price: GPU 0.227 $/h + disk 0.019 $/h = 0.246 $/h; internet 1.334 $/TB;
  - credit: 10.00 $ prepaid, 6.46 $ left after the destroy;
  - **spend 3.54 $**, about 14.2 instance-hours, against the approved maximum of 9 $.
- **Code:** commit `f96351a` (tag `vast-code-v1`), as written in `instance_extra/CODE_VERSION.txt` and in every segment record. `templates/PROPOSAL.md` was not sent to the instance (personal data). The chain of phases 3–5 is `instance_extra/chain_phases_3_5.sh`.
- **Inputs:**
  - **50B:** `baselines/50b/final_l3_mix.pt`, sha256 `957249a4…7898`, downloaded and verified by the preflight;
  - **Italian corpus:** `data_it_v3`, pushed from the Mac; sha256 checked by the preflight (`dev_it.bin` `2e9ffc74…d589`, `train_it.bin` `809dca05…4fa6`);
  - **English corpus:** the course data (`ultrafineweb_3b`, replay from `val_l2.bin` `cd9b0e5c…81a8`). It was downloaded and checked on the instance and never left it (course L3 notice).
- **Settings:** as in the PROPOSAL:
  - A 0% replay, B 20% replay (mix 50/25/25);
  - 6,103 updates × 163,840 = 999,915,520 tokens;
  - peak LR 1× (Muon 8e-4 / AdamW 6e-4), warmup 62 updates, linear decay over the last 20% (from update 4,882);
  - stable checkpoints at updates 1,220 / 2,441 / 4,882;
  - branches at 0.25B (1,525 updates, from 1,220) and 0.5B (3,051 updates, from 2,441);
  - seed 1337, micro-batch and geometry from `vast/run_3090.py`; `torch.compile` on.
- **Ledger rows:** `templates/PROPOSAL.md`: "RTX 3090 session: setup, smoke run, 50B", "A — control (RTX 3090)", "B — candidate (RTX 3090)".

## Commands

On the instance, in `/workspace/trackf`, each in its own tmux session. `R` = `python3 vast/run_3090.py`. Times are UTC; all records are in `sessions/20261211T224046Z_48df18ed/session_log.jsonl`.

| # | Command | Exit | Start–end | Duration |
|---:|---|---:|---|---|
| 1 | `python3 vast/mac_sync.py push …` (Mac) | 0 | 22:20–22:27 | ~7 min |
| 2 | `R install` | 0 | from 22:35 | — |
| 3 | `R preflight` (14 steps, `preflight.json`) | 0 | 22:40:48–23:00:57 | 20 min |
| 4 | `R train smoke`, stopped with Ctrl-C at update 60 | 1 | 23:02:52–23:13:26 | 632 s |
| 5 | `R train smoke` (resume from update 50) | 0 | 23:14:23–23:23:25 | 542 s |
| 6 | `R branch smoke 90u` (from update 72) | 0 | to 23:32:28 | 495 s |
| 7 | `R evaluate smoke --quick` (pipeline check, never reported) | 0 | 23:32:42–23:40:12 | 7.5 min |
| 8 | `R evaluate 50B` | 0 | 23:40:25–00:03:22 | 23 min |
| 9 | `R train A` | 0 | 00:08:03–04:21:53 | 15,229 s |
| 10 | `R branch A 0.25B` | 0 | to 04:42:12 | 1,196 s |
| 11 | `R branch A 0.5B` | 0 | to 05:14:50 | 1,938 s |
| 12 | `R evaluate A`, `A_0.25B`, `A_0.5B` | 0 | 05:15:04–05:47:32 | 32 min |
| 13 | `R train B` | 0 | 05:47:49–09:59:31 | 15,102 s |
| 14 | `R branch B 0.25B` | 0 | to 10:19:21 | 1,167 s |
| 15 | `R branch B 0.5B` | 0 | to 10:51:48 | 1,926 s |
| 16 | `R evaluate B`, `B_0.25B`, `B_0.5B` | 0 | 10:52:03–11:25:18 | 33 min |
| 17 | `R final-test` (50B, A, B; once) | 0 | 11:25:27–11:28:21 | 3 min |
| 18 | `python3 vast/mac_sync.py pull …` (Mac, final, without `--every`) | 0 | to 11:56:52 | 1 min |

Commands 9–17 ran as one chain (`chain_phases_3_5.sh`, tmux `main`).

The Italian benchmarks (`it_bench`) run only on the 50B and on the 1B endpoints (A, B). The branch endpoints get the Italian dev, the English validation and the English benchmarks.

## Result

All numbers are from the full evaluations of this session (RTX 3090, bf16).

English results are development-set results: the frozen validation and the public benchmarks.

### Italian test (final test, used once) — `evals/final_test/*.json`

| Model | CE | bits per byte |
|---|---:|---:|
| 50B | 4.2141 | 2.2137 |
| A (1B) | 1.9457 | **1.0221** |
| B (1B) | 1.9789 | **1.0395** |

### Italian dev, English validation and English benchmarks — `evals/<model>/{it_dev,en_val,en_bench}.json`

| Model | IT dev bpb | IT dev CE | EN val CE | HellaSwag acc_norm | PIQA acc | ARC-E acc | ARC-C acc_norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50B | 2.2162 | 4.2224 | 2.7996 | .3923 | .6795 | .5838 | .2765 |
| A 0.25B | 1.1042 | 2.1038 | 4.3332 | .2850 | .5626 | .3295 | .2329 |
| A 0.5B | 1.0613 | 2.0221 | 4.4449 | .2815 | .5729 | .3237 | .2287 |
| A 1B | 1.0259 | 1.9546 | 4.4829 | .2823 | .5658 | .3207 | .2244 |
| B 0.25B | 1.1267 | 2.1466 | 3.2042 | .3245 | .6235 | .4992 | .2543 |
| B 0.5B | 1.0809 | 2.0594 | 3.1930 | .3226 | .6273 | .4853 | .2423 |
| B 1B | 1.0432 | 1.9875 | 3.1766 | .3198 | .6338 | .4870 | .2500 |

The 50B on the 3090 reproduces the course reference values: English CE 2.799646 against 2.799718, and the four benchmarks to the fourth digit. On the Kaggle T4 (fp16) the Italian dev was 2.2155 bpb.

### Italian benchmarks (main metric; Evalita is the mean over prompts) — `evals/<model>/it_bench/summary.json`

| Benchmark | 50B | A 1B | B 1B | chance |
|---|---:|---:|---:|---:|
| MultiBLiMP acc | .5639 | .9527 | .9483 | .500 |
| HellaSwag-it acc_norm | .2900 | .3117 | .3170 | .250 |
| ARC-it acc_norm | .2412 | .2335 | .2352 | .250 |
| XCOPA-it acc | .494 | .554 | .548 | .501 |
| Global PIQA-it acc | .50 | .63 | .67 | .500 |
| Evalita TE acc | .516 | .504 | .481 | .500 |
| Evalita SA F1 | .347 | .342 | .286 | .467 |
| Evalita WiC F1 | .444 | .278 | .415 | .499 |
| Evalita HS F1 | .614 | .536 | .590 | .477 |
| Evalita AT acc | .199 | .191 | .189 | .200 |
| Evalita FAQ acc | .259 | .260 | .263 | .249 |

Standard errors are in the summary files. 32 requests were truncated on every model.

### Prediction of the PROPOSAL (thresholds fixed before the runs), at 1B

- **English retention.** Rise in English validation CE over the 50B:
  - A: 4.4829 − 2.7996 = 1.6833;
  - B: 3.1766 − 2.7996 = 0.3770.
  
  B's rise is 22.4% of A's, a reduction of 77.6%. The threshold is a reduction of at least 50%: **met**.
- **Italian cost.** B's Italian dev bpb is 1.0432 against A's 1.0259, **+1.69%**. The threshold is at most +2%: **met**. On the test split the difference is +1.70% (1.0395 against 1.0221).

The interpretation, benchmark differences with their standard errors and the error analysis belong to the report.

### Speed, memory, checkpoints

- **Speed:** A ran at about 68,600 tok/s and B at about 69,300 tok/s. The course reference is about 75k.
- **Compile:** about 7 minutes per segment.
- **Memory:** peak 19.25 GiB allocated, 19.38–19.43 GiB reserved (branches 19.48 / 19.66).
- **Final checkpoints, sha256:**

  | Run | sha256 |
  |---|---|
  | A | `b192ceec…4e4d` |
  | A_0.25B | `2f30ad96…3fc7` |
  | A_0.5B | `d3361d86…909c` |
  | B | `1bfc3fa1…1cb0` |
  | B_0.25B | `cbfd09a4…b2a6` |
  | B_0.5B | `6a485331…31d4` |

  Full hashes of every checkpoint are in `runs/*/hashes.json` and `MANIFEST.sha256`. The checkpoints are in the Mac backup `~/MiniPLE-TrackF-data/backup_3090` (29 GB). The last pull verified 214 files: 0 changed, 0 missing (`pull_log.jsonl`).

## Notes

- **Smoke run labelled "failed (exit 1)".** The planned Ctrl-C at update 60 is recorded as `failed (exit 1)` rather than `interrupted`: Python's KeyboardInterrupt ends with exit 1. The label is wrong, but nothing else is affected.
  - The resume worked: loss 3.0414 at update 60 before the stop, 3.0413 after; 10 replayed updates; 56 s downtime.
  - The launcher was not changed during the session, because a code change would have required a new preflight.
- **Address change and monitoring gap.** At about 02:30 UTC on 12 December the instance's public IP changed from `79.226.155.218` to `87.169.222.79`. The port, the host key and the uptime stayed the same (7 days, no reboot). The work on the instance was not affected.
  - From the Mac, nothing reached the instance from 02:30 to 11:24 UTC:
    - the 30-minute pulls failed from 02:34 UTC; the last good one was at 02:03;
    - the divergence check of `vast/PROCEDURE.md` (the operator, every 5 minutes) last ran at 02:28 UTC, at A update 3,290.
  - The group reported the new address at 11:24 UTC. After that the pulls and checks resumed.
  - The divergence rule was then applied, after the fact, to all logged training losses: it never triggers.
    - A: maximum after update 62 is 3.000, against 4.119 at update 10.
    - B: maximum 2.947, against 3.784.
- **Step counter.** `evals/final_test/A.json` and `B.json` report `"step": 6102`, while the evaluation summaries report 6103. The checkpoint sha256 is the same (`b192ceec…`, `1bfc3fa1…`), so it is the same model. `evaluate_loss_it.py` reports the checkpoint's 0-based `step` and computes `training_tokens` as (step + 1) × 163,840 = 999,915,520. Both are correct; they count differently.
- **Harmless log lines.** "Runtime error during autotuning" lines in the `train.log` files come from inductor skipping kernel configurations. They do not affect the results.
- **Instance records.** Before the destroy, the files outside the pulled folders were copied to `instance_extra/`, and their sha256 were checked against the instance:
  - the install logs;
  - the chain script;
  - `CODE_VERSION.txt`;
  - the tmux screens of each session, without the progress bars.

## Decision

- A and B are complete at 1B, with branches at 0.25B and 0.5B. The final test was run once.
- Both thresholds of the prediction are met.
- The instance was destroyed after the verified final pull. The two host keys were then removed from the Mac's `known_hosts`.
- Recorded in the PROPOSAL (ledger, "Changes to the plan") and in the progress diary.
- Next:
  - plots;
  - MultiBLiMP error analysis;
  - report and `result.json`;
  - a second copy of the Mac backup.

## Files in this folder

Small result files only; checkpoints (`*.pt`) stay in the Mac backup. Files above 100 kB are gzipped (`gzip -9n`).

| Path | Contents |
|---|---|
| `runs/<run>/` | `run_info.json`, `lineage.json`, `segments.jsonl`, `metrics.jsonl`, `train.log`, `hashes.json`, `code_sha256.json`, `status` |
| `evals/<model>/` | `it_dev`, `en_val`, `en_bench` (JSON and log), `it_bench/summary.json` and `records.jsonl.gz` (50B, A, B), `evaluations.jsonl`, environment |
| `evals/final_test/` | 50B, A and B on the Italian test split |
| `evals/smoke_quick/` | quick pipeline check, never reported |
| `sessions/20261211T224046Z_48df18ed/` | preflight, step logs, session log, environment of every segment |
| `MANIFEST.sha256`, `pull_log.jsonl` | hashes of the instance files and the pull checks |
| `instance_extra/` | install logs, chain script, `CODE_VERSION.txt`, tmux screens, `remote_sha256.txt` |
