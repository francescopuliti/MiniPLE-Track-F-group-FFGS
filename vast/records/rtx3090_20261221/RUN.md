# rtx3090_20261221: the second RTX 3090 session on Vast.ai (ablation C1 and C2, B evaluated again)

- **Status:** Done. Every command exited 0 (`CHAIN_EXIT=0`).
- **Purpose:** the ablation brought back on 21 December 2026 (PROPOSAL, "Changes to the plan"; `vast/PROCEDURE.md`, "Session 2"):
  - C1 = 10% English replay and C2 = 40%, mix 50/25/25, 1B tokens, everything else as B, no branch endpoints;
  - B evaluated again on the new instance, as a check across machines;
  - dev only: no final test (the test split stays with the 50B, A and B).
- **Authorised:** group (Francesco Puliti), 21 December 2026:
  - rental of this offer, with its 200 W power limit: "sì, andiamo avanti con questa macchina, via n. 1";
  - the whole chain, with the Mac switched off: "sì, lancia tutta la catena, il Mac non resta acceso a casa…";
  - destroy: on 22 December, after the verified final pull, on the operator's report;
  - this record: "sì, procedi con scheda, PROPOSAL e diario senza commit" (22 December).
- **When (UTC):**
  - instance active from about 11:51 on 2026-12-21;
  - code pushed 11:52–13:01 (the push took 1 h 09 because of the Mac's upload speed; `install` started at 12:03, once the code had arrived);
  - chain started 13:03:13 and ended 03:10:45 on 2026-12-22 (`CHAIN_EXIT=0`);
  - final verified pull 08:22:28 on 2026-12-22;
  - destroyed by the group shortly after; the exact time was not recorded.
- **Where:** Vast.ai, offer `m:153430` (host 728260) in Austria, instance `C.67119949`. Template `trackf-cuda128`, as in December:
  - image `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04`;
  - SSH launch mode with direct SSH;
  - 100 GB disk.

  Address `77.242.68.135:20024` for the whole session. SSH host key ED25519 `SHA256:CqMDgUSMD+XdHmtLvECA6eW99gbiVkBh3mM3C5v8bhY`.

  A first rental the same morning (offer `m:17295`, host 70700, North Macedonia) never started: Docker Hub answered with a TLS handshake timeout while pulling the image. The group destroyed it at once (about 0.01 $).
- **Hardware and software:**
  - 1 × RTX 3090, UUID `GPU-35e44f26-9478-b70d-b37d-cec56740e333`;
  - driver 595.91.07, CUDA 13.2, **power limit 200 W** (default 420 W; December's card ran at 300 W), 16 CPU cores, 62 GB RAM;
  - Ubuntu 24.04.1, Python 3.12.3, torch 2.8.0+cu128;
  - bf16, FlashAttention, Liger loss.

  The environment of every segment is in `sessions/…/segments/*/environment.json` and `nvidia_smi_q.txt`; power limit and system details are in `instance_extra/system_info.txt`. Packages are in `instance_extra/install_logs/*_pip_freeze.txt`: version check 85 pinned, 0 mismatches.
- **Price and spend:**
  - price: GPU 0.200 $/h + disk 0.028 $/h = 0.228 $/h; internet 6.667 $/TB;
  - credit: 6.45 $ before this session (after the failed rental), **1.41 $ left after the destroy**;
  - **spend 5.04 $**, about 20.7 instance-hours. The hours alone are about 4.72 $; the rest is mostly data transfer (not itemised here);
  - project total: 10.00 − 1.41 = **8.59 $**, against the approved maximum of 9 $.
- **Code:** commit `1a8b4b7` (tag `vast-code-v2`), as written in `instance_extra/CODE_VERSION.txt` and in every segment record. Not sent to the instance: `templates/PROPOSAL.md` and `vast/records/` (personal data). The training code is unchanged since `vast-code-v1` (`f96351a`); the new commit adds the C1/C2 arms, the tests and the `mac_sync.py` exclusion.
- **Inputs:** the same as in December (`vast/records/rtx3090_20261211/RUN.md`), checked again by the preflight:
  - **50B:** `baselines/50b/final_l3_mix.pt`, sha256 `957249a4…7898`;
  - **Italian corpus:** `data_it_v3`, pushed from the Mac (`dev_it.bin` `2e9ffc74…d589`, `train_it.bin` `809dca05…4fa6`);
  - **English corpus:** the course data, downloaded and checked on the instance and never moved off it (course L3 notice);
  - **B:** `runs/B` restored from the Mac backup `~/MiniPLE-TrackF-data/backup_3090` (`mac_sync.py push --restore-run B`; 13 files identical, `final.pt` `1bfc3fa1…1cb0`).
- **Settings:** as B, except the replay share:

  | Run | Replay | Sequences per update (it / L2 / QA / style) |
  |---|---:|---|
  | C1 | 10% | 72 / 4 / 2 / 2 |
  | B (December) | 20% | 64 / 8 / 4 / 4 |
  | C2 | 40% | 48 / 16 / 8 / 8 |

  Common to all three runs:
  - 6,103 updates × 163,840 = 999,915,520 tokens;
  - peak LR 1× (Muon 8e-4 / AdamW 6e-4), warmup 62 updates, linear decay over the last 20% (from update 4,882);
  - stable checkpoint at update 4,882;
  - seed 1337, `torch.compile` on.
- **Ledger rows:** `templates/PROPOSAL.md`: "RTX 3090 session 2: setup, B evaluated again", "C1 — ablation", "C2 — ablation".

## Commands

On the instance, in `/workspace/trackf`. `R` = `python3 vast/run_3090.py`. Times are UTC; all records are in `sessions/20261221T130314Z_6740e333/session_log.jsonl`.

| # | Command | Exit | Start–end | Duration |
|---:|---|---:|---|---|
| 1 | `python3 vast/mac_sync.py push … --backup-dir ~/MiniPLE-TrackF-data/backup_3090 --restore-run B` (Mac) | 0 | 11:52–13:01 | 1 h 09 |
| 2 | `R install` (tmux `install`) | 0 | 12:03:04–12:05:50 | 3 min |
| 3 | `R preflight` (14 steps, `preflight.json`) | 0 | 13:03:15–13:21:56 | 19 min |
| 4 | `R evaluate B` | 0 | 13:22:06–13:40:15 | 18 min |
| 5 | `R train C1` | 0 | 13:40:29–20:01:38 | 22,869 s |
| 6 | `R evaluate C1` | 0 | 20:01:49–20:19:18 | 17.5 min |
| 7 | `R train C2` | 0 | 20:19:31–02:52:44 | 23,593 s |
| 8 | `R evaluate C2` | 0 | 02:52:55–03:10:45 | 18 min |
| 9 | `python3 vast/mac_sync.py pull … --backup-dir ~/MiniPLE-TrackF-data/backup_3090_ablation --every 30` (Mac) | — | 19:46 to 08:08 | 25 pulls |
| 10 | `python3 vast/mac_sync.py pull …` (Mac, final, without `--every`) | 0 | to 08:22:28 | 11 s |

Commands 3–8 ran as one chain in tmux `ablation`:

```
R preflight && R evaluate B && R train C1 && R evaluate C1 && R train C2 && R evaluate C2; echo CHAIN_EXIT=$?; date -u
```

The preflight ran the course and Track F tests (97, 1 skipped) and the launcher tests (33, 4 skipped), all OK, and the 14 checks found no problems.

## Result

All numbers are from the full evaluations of this session (RTX 3090, bf16). They are development-set results: Italian dev, English frozen validation, public benchmarks. The 50B and A rows come from the December session (`vast/records/rtx3090_20261211/`).

### B evaluated again: check across machines

The comparison rule of `vast/PROCEDURE.md` ("Session 2") asks for agreement to the fourth decimal. The re-evaluation of B is **identical** to December's:
- 337 numeric fields (timings left out) of `it_dev.json`, `en_val.json`, `en_bench.json` and `it_bench/summary.json`: maximum difference 0;
- `en_val.json` and `en_bench.json` are byte-identical; `it_dev.json` and `summary.json` differ only in timings and environment;
- the 47,345 per-question records of the Italian benchmarks (`records.jsonl.gz`) are identical;
- same checkpoint, sha256 `1bfc3fa1…1cb0`.

So the two machines (Belgium, 300 W, December; Austria, 200 W, this session) give the same numbers. C1 and C2 can be compared with the December runs.

### Italian dev, English validation and English benchmarks — `evals/<model>/{it_dev,en_val,en_bench}.json`

| Model | Replay | IT dev bpb | IT dev CE | EN val CE | HellaSwag acc_norm | PIQA acc | ARC-E acc | ARC-C acc_norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 50B | — | 2.2162 | 4.2224 | 2.7996 | .3923 | .6795 | .5838 | .2765 |
| A 1B | 0% | 1.0259 | 1.9546 | 4.4829 | .2823 | .5658 | .3207 | .2244 |
| C1 1B | 10% | 1.0334 | 1.9690 | 3.3133 | .3106 | .6175 | .4533 | .2295 |
| B 1B | 20% | 1.0432 | 1.9875 | 3.1766 | .3198 | .6338 | .4870 | .2500 |
| C2 1B | 40% | 1.0683 | 2.0354 | 3.0534 | .3383 | .6409 | .5194 | .2449 |

### The four points of the ablation, against the PROPOSAL's measures

Rise in English validation CE over the 50B (2.7996), and Italian dev cost against A (bpb, from the four-decimal values, as in the December record):

| Replay | Run | EN CE rise | Share of A's rise | IT dev bpb vs A |
|---:|---|---:|---:|---:|
| 0% | A | 1.6833 | 100% | — |
| 10% | C1 | 0.5137 | 30.5% | +0.73% |
| 20% | B | 0.3770 | 22.4% | +1.69% |
| 40% | C2 | 0.2538 | 15.1% | +4.13% |

The PROPOSAL fixes no threshold for the ablation; the interpretation belongs to the report.

### Italian benchmarks (main metric; Evalita is the mean over prompts) — `evals/<model>/it_bench/summary.json`

| Benchmark | 50B | A 1B | C1 1B | B 1B | C2 1B | chance |
|---|---:|---:|---:|---:|---:|---:|
| MultiBLiMP acc | .5639 | .9527 | .9600 | .9483 | .9436 | .500 |
| HellaSwag-it acc_norm | .2900 | .3117 | .3189 | .3170 | .3182 | .250 |
| ARC-it acc_norm | .2412 | .2335 | .2121 | .2352 | .2301 | .250 |
| XCOPA-it acc | .494 | .554 | .546 | .548 | .544 | .501 |
| Global PIQA-it acc | .50 | .63 | .60 | .67 | .67 | .500 |
| Evalita TE acc | .516 | .504 | .483 | .481 | .496 | .500 |
| Evalita SA F1 | .347 | .342 | .288 | .286 | .335 | .467 |
| Evalita WiC F1 | .444 | .278 | .433 | .415 | .417 | .499 |
| Evalita HS F1 | .614 | .536 | .564 | .590 | .599 | .477 |
| Evalita AT acc | .199 | .191 | .188 | .189 | .178 | .200 |
| Evalita FAQ acc | .259 | .260 | .264 | .263 | .260 | .249 |

Standard errors are in the summary files. 32 requests were truncated on every model, as in December.

### Training health, speed, memory, checkpoints

- **Divergence rule** (`vast/PROCEDURE.md`: loss above the update-10 value after the warmup): never triggers, checked on all logged losses after the chain.
  - C1: 3.9508 at update 10; after update 62 maximum 3.0058, minimum 2.0298.
  - C2: 3.4718 at update 10; after update 62 maximum 2.9435, minimum 2.2853.
  - No NaN, 0 skipped updates in both runs.
- **Speed:** C1 about 44,900 tok/s and C2 about 42,800 tok/s (medians), against about 68,600–69,300 in December: about 37% slower, which is consistent with the 200 W power limit. Training took 6.4–6.6 h per run instead of about 4.2 h.
- **Memory:** peak 19.25 GiB allocated, 19.42 GiB reserved, as in December.
- **Final checkpoints, sha256** (identical on the instance, `instance_extra/remote_sha256.txt`, and in the Mac backup):

  | Run | `final.pt` | `stable_004882.pt` |
  |---|---|---|
  | C1 | `033d884c…420c` | `aa0b7020…5301` |
  | C2 | `25889598…ad71` | `4632d824…32e0` |

  Full hashes are in `runs/*/hashes.json` and `MANIFEST.sha256`. The checkpoints are in the Mac backup `~/MiniPLE-TrackF-data/backup_3090_ablation` (14 GB). The last pull verified 95 files: 0 changed, 0 missing (`pull_log.jsonl`).

## Notes

- **Deviation: the B comparison came after the start of the chain, not before C1.** `vast/PROCEDURE.md` ("Session 2") puts the comparison of B with December before C1. The group had to leave with the Mac switched off, so the whole chain was launched at once (with the group's go).
  - From 13:03 to 19:36 UTC nothing on the Mac watched the instance: no pulls, no divergence checks.
  - At 19:36 UTC the comparison was done (identical, see above) while C1 was at update 5,700. Had it failed, the plan was to stop and let the group decide; C1 would then have been at risk of being discarded.
  - The 30-minute pulls ran from 19:46 UTC until the end. The divergence rule was applied after the fact to all logged losses (see above).
- **Slower GPU.** The card was capped at 200 W by the host. The group chose to go on with this machine. The numbers are not affected (see the B check); only the time and the cost grew.
- **Idle time.** The chain ended at 03:10 UTC; the instance ran idle until the destroy in the morning (about 5.4 h, about 1.2 $), because nobody was awake to destroy it. A chain that ends at night should end with a final pull and a notice, or be timed for the day.
- **Instance records.** Before the destroy, the files outside the pulled folders were copied to `instance_extra/`:
  - the install logs;
  - `CODE_VERSION.txt`;
  - `remote_sha256.txt` (checkpoints on the instance, matching the backup);
  - `system_info.txt` (`nvidia-smi`, power limit, CPU, memory, OS);
  - the tmux screens without the progress bars. The `ablation` screen keeps only the end of the chain (the evaluation of C2), because tmux keeps only the last 2,000 lines and most were progress bars; everything is in the step logs.
- **B's run folder** is not copied here: it is December's run, restored unchanged, and is already in `vast/records/rtx3090_20261211/runs/B/`. Only its new evaluation is here (`evals/B/`).

## Decision

- C1 and C2 are complete at 1B and evaluated (dev and Italian benchmarks). B's re-evaluation matches December exactly.
- The instance was destroyed after the verified final pull. Its host key was removed from the Mac's `known_hosts`.
- Recorded in the PROPOSAL (ledger, "Changes to the plan") and in the progress diary.
- Next: report, `result.json`, plots with C1 and C2.

## Files in this folder

Small result files only; checkpoints (`*.pt`) stay in the Mac backup. Files above 100 kB are gzipped (`gzip -9n`).

| Path | Contents |
|---|---|
| `runs/C1/`, `runs/C2/` | `run_info.json`, `lineage.json`, `segments.jsonl`, `metrics.jsonl.gz`, `train.log.gz`, `hashes.json`, `code_sha256.json`, `status` |
| `evals/<model>/` | B, C1, C2: `it_dev`, `en_val`, `en_bench` (JSON and log), `it_bench/summary.json` and `records.jsonl.gz`, `evaluations.jsonl`, environment |
| `sessions/20261221T130314Z_6740e333/` | preflight, step logs, session log, environment of every segment |
| `MANIFEST.sha256`, `pull_log.jsonl` | hashes of the instance files and the pull checks |
| `instance_extra/` | install logs, `CODE_VERSION.txt`, `remote_sha256.txt`, `system_info.txt`, tmux screens |
