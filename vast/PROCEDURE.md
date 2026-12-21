# Procedure for the RTX 3090 work on Vast.ai

This is the step-by-step procedure for the final runs of Track F. It follows the course's Vast.ai quickstart (SSH key, instance choice, disk fixed at creation, `~/.no_auto_tmux`, tmux, copy results out before destroying), `docs/SETUP.md` (installation and checks in its order) and `docs/PROTOCOL.md` (what is recorded). The tools are `vast/run_3090.py` (on the instance) and `vast/mac_sync.py` (on the Mac), described in `vast/README.md`.

**Status (21 December 2026):** sections 1–8 were used for session 1 (11–12 December, record `vast/records/rtx3090_20261211`) and are left as they were. Session 2, the ablation C1/C2 decided on 21 December, is at the end ("Session 2").

**Status (11 December 2026):** written and checked against the tools; not yet used. On 11 December the group reduced the plan to A and B at 1B tokens, with branches at 0.25B and 0.5B and no C1, C2 or D, all on one instance (PROPOSAL "Changes to the plan"). Budget approved on 11 December: 10 $ of prepaid Vast.ai credit, no automatic top-up, maximum spend 9 $ (PROPOSAL).

**Folders on the Mac** (chosen on 11 December 2026). Both are in the home folder: outside the repository, outside `/tmp`, and not synced to iCloud.
- `ITALIAN_DIR` = `~/MiniPLE-TrackF-data/italian_corpus/fineweb2_ita_3b_v3`. This is the output of the Kaggle notebook `miniple-track-f-data-it-v3` (record `data_it_v3`), downloaded on 11 December 2026. Its three `.bin` files match `data.sha256` and the PROPOSAL hashes, and its other files are identical to the record's copies.
- `BACKUP_DIR` = `~/MiniPLE-TrackF-data/backup_3090`. Up to about 50 GB; the disk has more than 300 GB free.
- Time Machine is not set up on this Mac. A second copy of `BACKUP_DIR` goes to an external disk or a cloud service chosen by the group: once A is finished, and again at the end, before the instance is destroyed.

## Roles and rules

- **The group** (on the Vast.ai website): rents the instance, copies its SSH command, and destroys the instance at the end. Only the group sees the Vast.ai account, its payment data and its API key; none of them is used by the tools.
- **The operator** (in the Mac terminal, over ssh): runs every command on the instance and keeps the backups running.
  - The ssh key stays in the macOS keychain. It is never copied to the instance or read.
  - Every command that spends GPU time is shown to the group before it runs, and runs only after an explicit go.
- **Nothing private on the instance:**
  - no Kaggle, Hugging Face, GitHub or Vast.ai credentials;
  - no personal data (`mac_sync.py` sends the code without `templates/PROPOSAL.md` and checks it for names and student IDs).
- **The English corpus never leaves the instance** (course L3 notice: no rehosting). `mac_sync.py pull` copies only `runs/`, `evals/` and `sessions/`.
- **Nothing is deleted or overwritten.** The tools refuse to repeat completed work, and keep interrupted attempts.

## Phases on one instance

All the work runs on one instance, which is destroyed only after every result is copied to the Mac and verified. Hours are estimates from the reference throughput (about 75,000 tokens/s); phase 2 measures the real speed.

| Phase | Work | Hours (estimate) | Cost at 0.18 $/h |
|---|---|---:|---:|
| 1 | Setup and checks (sections 2–4) | ~1 | ~0.2 $ |
| 2 | Smoke run (100 updates) with an interruption and resume, a branch, a quick evaluation; full evaluation of the 50B | ~1.5–2 | ~0.3 $ |
| — | **Stop.** The operator reports the measured speed, memory and evaluation times and the recomputed estimate; phases 3–5 start only after the group's go | — | the instance is billed while it waits |
| 3 | A (1B, 0% replay), its branches A_0.25B and A_0.5B; evaluation of the three | ~5–5.5 | ~1 $ |
| 4 | B (1B, 20% replay), its branches B_0.25B and B_0.5B; evaluation of the three | ~5–5.5 | ~1 $ |
| 5 | The Italian test split, once, on the 50B, A and B | <0.5 | <0.1 $ |
| | **Total** | **~13–15** | **~2.5 $** |

The price depends on the offer chosen. Disk and network may be billed separately (see the offer). The maximum spend is 9 $, from 10 $ of prepaid credit without automatic top-up; the operator reports the spend at every progress report. If an estimate grows by more than about 25% (for example, because phase 2 measures a lower speed), work stops and the plan is discussed again. The plan before 11 December used four instances (one per session) and about 46–52 hours.

## 1. Choosing and renting the instance (group, on the website)

Filters on the Vast.ai search page:
- **GPU:** 1 × RTX 3090 (24 GB).
- **Max CUDA:** 12.8 or higher. The course installer uses PyTorch 2.8.0 with CUDA 12.8, so the driver must support it.
- **Rental type:** on-demand, not interruptible. An interruptible instance can be stopped by a higher bid in the middle of a run.
- **Reliability:** 98% or higher.
- **CPU and memory:** at least 8 CPU cores and 32 GB of RAM. Training uses 4 threads, and compilation uses 4 more.
- **Network:** download of at least 200 Mbps. A host in Europe makes the upload of the Italian corpus from the Mac faster.
- **Disk (container):** 100 GB. The size is fixed at creation, and peak use is estimated below 50 GB:

  | Item | Size |
  |---|---|
  | environment | ~10 GB |
  | English corpus | 12 GB during extraction, 6 GB after |
  | Italian corpus | 6 GB |
  | 50B | 1.4 GB |
  | checkpoints of the smoke run | about 6 GB |
  | checkpoints of A and B with their branches | about 10 GB each |
  | compiler caches | a few GB |

  No separate volume is needed: the Mac keeps the backup.

**Image:** CUDA 12.8 on Ubuntu 24.04, whose system Python is 3.12, the version the course installer requires. For example, use the template with the `nvidia/cuda` image and the tag `12.8.1-cudnn-devel-ubuntu24.04`; check that the tag exists when choosing. The `devel` variant contains the CUDA compiler, which `docs/SETUP.md` needs only if the FlashAttention wheel cannot be used. Launch mode: **SSH**.

Then:
1. Note the offer's price per hour, the host's location and its reliability.
2. Rent the instance. Wait for the **Connect** button, and copy the SSH command from the SSH Connect dialog (for example `ssh -p 41234 root@ssh5.vast.ai`).
3. Give the command to the operator. The operator reads the host and the port from it.

## 2. First connection and basic tools (the operator, over ssh)

In what follows, `HOST` is `root@<address>` and `PORT` is the port. Every ssh command uses `-o BatchMode=yes -o StrictHostKeyChecking=accept-new`, as `mac_sync.py` does.

```bash
ssh -p PORT HOST 'touch ~/.no_auto_tmux && nvidia-smi && df -h / /workspace 2>/dev/null; cat /etc/os-release | head -2'
ssh -p PORT HOST 'apt-get update && apt-get install -y python3.12 python3.12-venv python3-pip rsync tmux && python3.12 --version'
```

These are checked before going on:
- the GPU is an RTX 3090 and the driver reports CUDA 12.8 or higher;
- the disk has the size requested;
- `python3.12`, `rsync` and `tmux` work.

The host key fingerprint shown at the first connection is noted in the record card (section 8).

## 3. Code and Italian corpus (the operator, on the Mac)

The working tree must be committed, except for `templates/PROPOSAL.md`. The push sends exactly the committed code, plus `CODE_VERSION.txt`. It also sends the Italian corpus `data_it_v3`, and checks the corpus hashes on both sides.

```bash
python3 vast/mac_sync.py push --host HOST --port PORT --italian-dir ITALIAN_DIR
```

`ITALIAN_DIR` is given above. The first push of a commit tags it `vast-code-vN`.

## 4. Installation and checks (the operator, on the instance, in tmux)

Long commands run in a named tmux session, so they survive a lost connection. For example:

```bash
ssh -p PORT HOST "cd /workspace/trackf && tmux new-session -d -s install 'python3 vast/run_3090.py install; echo EXIT=\$?; exec bash'"
ssh -p PORT HOST "tmux capture-pane -p -t install | tail -20"      # progress
```

1. **`python3 vast/run_3090.py install`.** It runs the course installer unchanged, with the package versions tested on the Mac (`vast/constraints_3090.txt`). The installer itself checks that torch, FlashAttention and Liger load and that CUDA works. At the end it compares the installed versions with the file, and stops if any differs. If it stops, nothing else runs and the difference is discussed.
2. **`python3 vast/run_3090.py preflight`.** It runs the `docs/SETUP.md` checks in their order, stops at the first failure, and records each step in `sessions/<id>/`:
   - pip freeze and `nvidia-smi`;
   - `check_starter`, and `verify_artifacts` without checkpoints;
   - the course and Track F tests, and the launcher tests;
   - download and validation of the English corpus, and its sha256 check;
   - download and check of the 50B;
   - the Italian hashes and the plan constants;
   - `scripts/debug.sh`.
3. `python3 vast/run_3090.py status`: GPU, disk free, runs.

## 5. Backups during the work (the operator, on the Mac)

As soon as training starts, a pull every 30 minutes runs on the Mac. It keeps the Mac awake (`caffeinate`), so the Mac must stay on power and online.

```bash
caffeinate -i python3 vast/mac_sync.py pull --host HOST --port PORT --backup-dir BACKUP_DIR --every 30
```

`BACKUP_DIR` is given above; the tool refuses folders inside the repository or under `/tmp`.
- Each pull copies `runs/`, `evals/` and `sessions/`, and checks every file against the instance's sha256 manifest. Files rewritten after hashing (`latest.pt`, logs) are copied again at the next pull.
- `BACKUP_DIR/pull_log.jsonl` records every pull.
- If the Mac sleeps or goes offline, training continues; only the backups pause.

## 6. The work on the instance (the operator, in tmux, after a go)

**Phase 2**
1. `train smoke`: 100 updates with 20% replay, compiled, at the course launcher's settings. It saves every 25 updates and evaluates every 50.
2. **Interrupt and resume.** When the log shows an update after 50, the operator sends Ctrl-C to the tmux session (`tmux send-keys -t smoke C-c`). The segment ends as `interrupted`. `train smoke` is then run again: it resumes from the newest checkpoint, and records the downtime and the replayed updates.
3. `branch smoke 90u`: a shorter endpoint, decayed from a stable-phase checkpoint.
4. `evaluate smoke --quick`: every evaluator, on a few windows and questions. This checks the pipeline only, and is never reported.
5. `evaluate 50B`: the full evaluation of the 50B on the RTX 3090 (Italian dev, English validation, English and Italian benchmarks). This is the starting point of the report.
6. **What phase 2 measures** (`status`, `segments.jsonl`, `metrics.jsonl`):
   - tokens per second after compilation;
   - the compile time;
   - peak allocated and reserved memory (about 19 GiB expected);
   - the time of each evaluation.

   **Stop.** The operator reports these numbers with the estimate recomputed from them. The plan is confirmed or revised with the group, and phases 3–5 start only after its go.

**Phases 3–5**, after the go, as one chain in a tmux session:
```bash
train A && branch A 0.25B && branch A 0.5B && evaluate A && evaluate A_0.25B && evaluate A_0.5B \
  && train B && branch B 0.25B && branch B 0.5B && evaluate B && evaluate B_0.25B && evaluate B_0.5B \
  && final-test
```
Each name stands for `python3 vast/run_3090.py NAME`. The branches start from the stable checkpoints that `train` leaves (updates 1,220 and 2,441). `final-test` runs once: the untouched Italian test split on the 50B, A and B; the launcher refuses a second run. If one command fails, the chain stops there, and nothing after it runs.

The operator checks progress with `status` and reports to the group at agreed times.

**Divergence check.** The PROPOSAL also stops a run whose training loss stays above its starting value after the warmup (62 updates). The launcher stops a run by itself only for a non-finite loss or gradients, so this check is the operator's. At every progress check after update 62, the operator compares the latest training losses in `runs/<run>/metrics.jsonl` with the first logged one (update 10). If they stay above it, the operator stops the run with Ctrl-C in its tmux session, reports to the group, and the group decides. The segment ends as `interrupted`, and the run is kept as it is.

## 7. Problems

| Problem | What happens |
|---|---|
| Installation reports different versions | Stop; the difference is discussed before anything else runs |
| A preflight step fails | Stop; `sessions/<id>/preflight.json` names the step; fixed and recorded before a new preflight |
| Training stops on its own (exit 3: loss or gradients not finite) | Stop; the run is kept as it is, and the group decides |
| The training loss stays above its starting value after the warmup (divergence, PROPOSAL stopping condition) | The operator stops the run (see "Divergence check" in section 6); the run is kept as it is, and the group decides |
| The connection drops | Nothing is lost: the work continues in tmux; reconnect and check `status` |
| The process dies (out of memory, crash) | `train ARM` again resumes from the newest checkpoint; the segment is recorded as interrupted or failed |
| The instance or host goes down | Rent a new instance (steps 1–4), then `push … --backup-dir BACKUP_DIR --restore-run ARM` and `train ARM`. It resumes from the last backed-up checkpoint (`latest.pt` every 1,000 updates, about 40 minutes of training). The replayed compute and the downtime are recorded. Everything already finished is sent back too (for example `--restore-run A --restore-run A_0.25B --restore-run A_0.5B --restore-eval 50B --restore-eval A`), because `final-test` needs the runs and dev evaluations of A and B and the evaluation of the 50B. Restored files never replace files on the instance and are checked by sha256. |
| Disk almost full | `status` shows it; nothing is deleted on the instance without a backup and a go |
| Cost above the agreed maximum | Stop at the next checkpoint and discuss |

## 8. End of the work on the instance

1. Wait until every command in tmux has finished (`status`: no run `running`).
2. Run a final `pull` without `--every`, then check that `pull_log.jsonl` shows 0 files changed and 0 missing. Also check that every `hashes.json` of the runs matches the copied checkpoints.
3. The operator reports the result to the group (what ran, times, verified files). Only then does the group **destroy** the instance from the website. Destroy, not stop: a stopped instance keeps charging for storage, and may not get its GPU back.
4. On the Mac, remove the old host key, because Vast.ai reuses addresses and ports: `ssh-keygen -R "[ADDRESS]:PORT"`.
5. **Record.** A record card for the instance, with:
   - the commands, exits and times;
   - the GPU and driver, and the instance and price;
   - the host key fingerprint;
   - the code version (`CODE_VERSION.txt`, tag `vast-code-vN`);
   - the small result files (`segments.jsonl`, `metrics.jsonl`, environment records, evaluation JSONs, `hashes.json`).

   Checkpoints stay in `BACKUP_DIR`. The card also updates the PROPOSAL ledger and the progress diary. RTX 3090 records are kept separate from the development runs of `kaggle/runs/`.

## Session 2: ablation C1 and C2 (decided 21 December 2026)

On 21 December the group brought back the ablation C1 (10% replay) and C2 (40% replay), at 1B tokens and otherwise identical to B, with no branches (PROPOSAL "Ablations" and "Changes to the plan"). It runs on a new instance. Sections 1–8 apply as written, with the differences below.

**What changes from session 1**
- **No smoke run.** The training code is the same as on 12 December (`adapt_italian.py`, `train.py` and the files in `TRAINING_CODE` are unchanged; only the plan in `vast/run_3090.py` and the PROPOSAL changed). The preflight still runs every check, including the tests and `scripts/debug.sh`.
- **The check across machines is B.** B's saved run is sent to the new instance and evaluated again; its numbers are compared with those of 12 December before C1 and C2 start.
- **New backup folder.** `BACKUP_DIR2` = `~/MiniPLE-TrackF-data/backup_3090_ablation`. Pulls go there, never to `backup_3090`: a pull into the old folder would replace the 12 December `evals/B` and `MANIFEST.sha256` with the new ones. `backup_3090` is only read, as the source of B.
- **Record cards are not uploaded.** Since 21 December `mac_sync.py push` leaves out `vast/records/`: the 12 December card names who authorised each step, and the personal-data check would otherwise stop the push.
- **No final test.** The ablation uses the dev split only; `final-test` is not run (on the new instance it would stop by itself, since the dev evaluations of the 50B and A are not there).

**Steps**

| Step | Work | Hours (estimate, from 12 December) |
|---|---|---:|
| 1 | Rent and connect (sections 1–2), with the same filters | — |
| 2 | Push the code and the Italian corpus, and send B back (below) | ~0.3 (B's run is 6.6 GB) |
| 3 | `install`, `preflight`, `status` (section 4) | ~0.5 |
| 4 | `evaluate B`, then the comparison with 12 December | ~0.4 |
| — | **Stop if the comparison fails** (below) | — |
| 5 | `train C1 && evaluate C1 && train C2 && evaluate C2`, in one tmux session, after the group's go | ~9.2 |
| 6 | Final pull, checks, destroy, record (section 8) | ~0.2 |
| | **Total** | **~10–11, about 2.5–3.5 $** |

Step 2:
```bash
python3 vast/mac_sync.py push --host HOST --port PORT --italian-dir ITALIAN_DIR \
  --backup-dir ~/MiniPLE-TrackF-data/backup_3090 --restore-run B
```
The restored files are checked by sha256 after the copy.

Step 4, the comparison. The operator compares the new `evals/B` with `backup_3090/evals/B`:
- the same checkpoint SHA256 in `evaluations.jsonl`;
- Italian dev bits per byte and CE, and English validation CE;
- the four English benchmarks and the main metric of every Italian benchmark.

The numbers are expected to agree to the fourth decimal: on 12 December the 50B reproduced the course reference within 0.0001 of English CE, and the English benchmarks to the fourth digit. If they agree, C1 and C2 start after the group's go. If any number differs more, the work stops, the difference is shown to the group, and the group decides. The comparison is recorded in the session's record card either way.

Step 5 and backups: as in sections 5 and 6, with `--backup-dir ~/MiniPLE-TrackF-data/backup_3090_ablation`. The divergence check of section 6 applies to C1 and C2.

**Lesson from session 1.** On 12 December the instance's public address changed during the night, and the Mac lost contact for about 9 hours: no backups and no divergence check in that time (record `rtx3090_20261211`). If ssh stops answering, the group checks the instance's current SSH command on the Vast.ai website, and the operator reconnects with the new address and port (same host key).

**Record.** A new record card `vast/records/rtx3090_<date>/` as in section 8, with the B comparison. The PROPOSAL ledger rows "RTX 3090 session 2", "C1" and "C2" are filled from it.
