# vast/: Track F runs on the rented RTX 3090 (Vast.ai)

Two tools; the plan they follow is in `miniple-challenge/templates/PROPOSAL.md`, the course rules in
`miniple-challenge/docs/SETUP.md` and `docs/PROTOCOL.md`, the instance setup in the course's Vast.ai quickstart.
The step-by-step procedure (one instance; plan of 11 December: A and B to 1B) is in [PROCEDURE.md](PROCEDURE.md).
The record of the RTX 3090 session (11–12 December 2026: setup, 50B, A, B, final test) is [records/rtx3090_20261211/RUN.md](records/rtx3090_20261211/RUN.md).

| File | Runs on | Purpose |
|---|---|---|
| `run_3090.py` | the instance | install, preflight (SETUP order), training runs and resumes, branches, evaluations, records |
| `mac_sync.py` | the Mac | push the committed code (without PROPOSAL.md) and the Italian corpus; pull results and check their hashes |
| `constraints_3090.txt` | the instance | the package versions tested on the Mac (`kaggle/runs/constraints_mac_check_v1`), used by `install` |
| `test_run_3090.py`, `test_mac_sync.py` | both | `python -m unittest discover -s vast -p "test_*.py"` from the Track F folder |

## Commands

On the Mac (the ssh key must be in the agent: `ssh-add --apple-load-keychain`):

```bash
python3 vast/mac_sync.py push --host root@ADDRESS --port PORT --italian-dir DATA_IT_V3_DIR
python3 vast/mac_sync.py pull --host root@ADDRESS --port PORT --backup-dir STABLE_DIR --every 30
# on a new instance: also send saved runs and evaluations back (never replacing files there; sha256 checked)
python3 vast/mac_sync.py push --host root@ADDRESS --port PORT --italian-dir DATA_IT_V3_DIR --backup-dir STABLE_DIR \
  --restore-run A --restore-eval A
```

On the instance, in `/workspace/trackf`, inside tmux:

```bash
python3 vast/run_3090.py install                # course installer, with the versions of constraints_3090.txt
python3 vast/run_3090.py preflight
python3 vast/run_3090.py train smoke            # then A and B
python3 vast/run_3090.py branch A 0.5B          # 0.25B and 0.5B, for A and B
python3 vast/run_3090.py evaluate A             # 50B, A, A_0.25B, A_0.5B, B, B_0.25B, B_0.5B
python3 vast/run_3090.py final-test             # once, at the end: Italian test split on 50B, A, B
python3 vast/run_3090.py status
```

`install` runs `scripts/install.sh` and `requirements-eval.txt` unchanged, with `PIP_CONSTRAINT` set to
`constraints_3090.txt` and PyPI added as an extra index (the PyTorch index that `install.sh` uses for torch
lacks three of the tested versions of torch's dependencies). It then compares pip freeze with the file and
stops if any version differs. `--no-constraints` runs the plain course installer.

`train` resumes by itself from the newest checkpoint of the run, recording each segment
(`runs/<run>/segments.jsonl`: start, end, downtime, replayed updates). Nothing is deleted or overwritten:
an attempt without checkpoints is moved aside only with `--restart-fresh`, an interrupted benchmark folder is
kept as `*.incomplete_<time>`.

## What is recorded where

- `sessions/<id>/`: `environment.json` (GPU model, UUID, driver, CUDA, PyTorch, FlashAttention, Liger,
  threads, machine, disk), `nvidia_smi_q.txt` (the full `nvidia-smi -q`: power limits, clocks, persistence
  and compute mode), `environment.txt` (pip freeze), `code_sha256.json`, `preflight.json`,
  `session_log.jsonl` (every command with exit code and duration), `logs/`, and one environment record per
  training segment.
- `runs/<run>/`: `metrics.jsonl` and `run_info.json` from `adapt_italian.py` (losses, evaluations, peak
  allocated and reserved memory), `train.log`, `segments.jsonl`, `status`, `code_sha256.json`, checkpoints,
  `hashes.json`, `lineage.json`.
- `evals/<model>/`: evaluator outputs and logs, `evaluations.jsonl`, the environment of each evaluation.
- `MANIFEST.sha256`: written by `run_3090.py hashes` before every pull; the Mac checks its copies against it.
