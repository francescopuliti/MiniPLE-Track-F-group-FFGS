# env_3090_mac_check_v1: the RTX 3090 software environment rebuilt on the Mac, and every check that runs without a GPU

- **Status:** Done
- **Purpose:** find differences of software environment before paying for RTX 3090 time. Both earlier Kaggle failures had this kind of cause: `bench_it_check_v1` and `bench_it_check_v2`. The group's rule since 10 December is to recreate the target machine's environment on the Mac and run everything there before launching.

  This check rebuilds the environment of the course installer (`scripts/install.sh`, `docs/SETUP.md`) on the Mac. It then runs, on a copy of the code made like the uploads, the tests and every evaluation path that works on a CPU. Each is compared with the Kaggle-like environment of 10 December.

  Nothing here is a result for the report: CPU, fp32, quick checks.
- **Authorised:** 10 December 2026, group (Francesco Puliti): "sì, ricrea l'ambiente della 3090 sul Mac, però mi raccomando non cancellare niente che sia importante senza tenerne traccia"; recorded with "sì, registra il controllo dell'ambiente 3090".
- **When (UTC):** 2026-12-10, 22:22–22:46: environment 22:23, tests to 22:25, fingerprints 22:26, quick run 22:26–22:29, dry run 22:30–22:35, loss and English checks 22:36–22:46.
- **Where:** the Mac (Apple M5, macOS 27.2.1), CPU only.
- **Environment ("3090-like"):** a new virtual environment with Python 3.12.16, from python-build-standalone, the same interpreter as the Mac's usual environment. The packages were installed with the course installer's commands, in its order (`install.log`):
  1. `pip install --upgrade pip`;
  2. `pip install torch==2.8.0`;
  3. `pip install -r requirements.txt packaging ninja psutil einops==0.8.2`;
  4. `pip install --no-deps liger-kernel==0.8.4`;
  5. `pip install -r requirements-eval.txt`, the pinned `lm_eval`, installed the same way as in the notebooks.

  Differences from a real RTX 3090 machine, which cannot be avoided on a Mac:
  - torch 2.8.0 is the CPU build for macOS, not the `cu128` build;
  - the FlashAttention wheel (Linux, CUDA) is not installed;
  - the installer's checks for Linux, CUDA and the GPU are not run.

  The packages are in `pip_freeze.txt`. `versions_vs_kaggle_like_env.txt` lists the 40 that differ from the Kaggle-like environment, for example:
  - pandas 3.1.2 against 2.3.3;
  - numpy 2.5.5 against 2.1.3;
  - pyarrow 26.0.1 against 23.0.1;
  - scikit-learn 1.10.0 against 1.6.1.
- **Code:** commit `2b585a6`. The copy was made like `kaggle/sync_code.sh`: `git archive` of `miniple-challenge`, without `templates/PROPOSAL.md`. The git tag `run/env_3090_mac_check_v1` marks the commit that adds this folder.
- **Inputs:**
  - **50B:** `baselines/50b/final_l3_mix.pt`, sha256 `957249a4…7898`, downloaded with `scripts/download_checkpoints.py` on 10 December.
  - **Italian benchmarks:** downloaded again, into a new empty Hugging Face cache.
  - **Italian dev:** `dev_it.bin` of `data_it_v3`, downloaded alone from the output of notebook `miniple-track-f-data-it-v3`; sha256 `2e9ffc74…d589`, as in its `data.sha256`. It came with its `metadata.json`, `tokenizer.json`, `data.sha256` and `dev_it_docs.jsonl`, from the earlier download of the same output.
  - **Pilot model:** `pilot_lr_1_final_weights.pt`, sha256 `4491d96e…`, used only for the Python check.
- **Ledger row:** `templates/PROPOSAL.md`, "3090 environment Mac check".

## Commands

Run from `miniple-challenge/` of the copy. `$S` is a session scratch folder and is not kept; `python` is the 3090-like environment unless "Kaggle-like" is said.

| # | Command | Exit | Duration |
|---:|---|---:|---|
| 1 | `python scripts/check_starter.py` | 0 | seconds |
| 2 | `python scripts/verify_artifacts.py --checkpoints none` | 0 | seconds |
| 3 | `python -m unittest discover -s tests -v` (`tests.log.gz`) | 0 | 70 s |
| 4 | `HF_HOME=$S/hf_3090_env python scripts/evaluate_it_benchmarks.py --fingerprints-only > fingerprints.json` (empty cache) | 0 | about 1 min |
| 5 | `HF_HOME=$S/hf_3090_env HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python scripts/evaluate_it_benchmarks.py --checkpoint <50B> --out-dir $S/env3090/quick_50b --dtype fp32 --attn sdpa --batch-size 16 --limit 20` | 0 | 2 min 54 s |
| 6 | `python make_tiny_full_context_model.py <copy> $S/env3090/dry/tiny_full_ctx.pt <50B>`: untrained tiny model with the real vocabulary and context length; the 50B is read only for its `max_seq_len`, 2048 | 0 | seconds |
| 7 | the command of step 5 with `--checkpoint $S/env3090/dry/tiny_full_ctx.pt --out-dir $S/env3090/dry/out` and no `--limit` | 0 | 5 min 9 s |
| 8 | `bash run_loss_checks.sh` (`loss_checks.log.gz`): `evaluate_loss_it.py` and `evaluate.py --limit 20` in both environments, then `evaluate_loss.py` in the 3090-like one | 0 | 3 min |
| 9 | `bash run_loss_it.sh` (`loss_it.log`): `evaluate_loss_it.py --splits dev --english --max-windows 64 --batch-size 4 --device cpu --dtype fp32 --attn sdpa --loss-backend chunked`, in both environments | 0 | 2 × 3 min 21 s |
| 10 | `python checkpoint_python_version_check.py <50B> <pilot_lr_1>`, in both environments (`checkpoint_python_version_check.txt`) | 0 | seconds |
| 11 | `python -I compare.py …` (`comparison.txt`, with every command) | 0 | seconds |

In step 8 the two `evaluate_loss_it.py` runs stopped at once (exit 1, `FileNotFoundError`). Our data folder lacked `dev_it_docs.jsonl`, which the script needs to count bytes; this was a setup mistake of the check, not a problem of the code. The file was added and step 9 repeated only that part. The other three runs of step 8 exited 0.

## Result

All the checks that can run without a GPU pass, and the 3090-like environment gives the same numbers as the Kaggle-like one. Details are in `comparison.txt`.

- **Course checks and tests:**
  - `check_starter.py` and `verify_artifacts.py` pass.
  - 96 tests pass. Two are skipped: the GPU test, and the comparison with `templates/PROPOSAL.md`, which is not in the copy.
  - The tests of `adapt_italian.py` cover the data mixture, the replay shares, resume, branches, the schedule with the real numbers and the stopping conditions. They pass with torch 2.8.0.
- **Italian benchmarks:**
  - **Fingerprints:** after a fresh download, the 41 fingerprints and question counts equal the pinned ones, and those of the Kaggle-like and Mac environments.
  - **Quick run on the 50B (820 questions):** identical to the Kaggle-like environment, with the same log-likelihoods to the last bit in all 2,560 options. Against the Kaggle T4 run (`bench_it_check_v3`, fp16) the questions and answers are the same; the differences are fp16 noise, as already recorded there.
  - **Dry run on all questions (47,345 questions, 153,225 options):** status complete in 5 min 9 s, with 32 options cut to the context length. All log-likelihoods and all 286 metric values equal those of the Kaggle-like environment.
  - **One expected difference:** in 16 MultiBLiMP questions the harness's own `doc_hash` differs. These are the 16 rows whose unused `sample_weight` column pandas 2 and pandas 3 read with a different last digit (`../bench_it_check_v2/diagnosis/`). The sentences are identical, and our fingerprint, which rounds decimals, is the same. Consequence: records from Kaggle (pandas 2) and from the RTX 3090 (pandas 3) must be matched on `(task, doc_id)`, not on `doc_hash`.
- **Losses and English benchmarks, 50B, CPU fp32:**
  - **Italian dev, first 64 windows:** CE 4.239904, identical in both environments.
  - **English validation:** CE 2.796270, identical in both environments, on all 128 sequences with `evaluate_loss_it.py --english` and with the course's `evaluate_loss.py`. The Kaggle T4 in fp16 gave 2.79636 (`eval_50b_dev_v3`), and the official RTX 3090 reference in BF16 is 2.79972.
  - **English benchmarks with `--limit 20`:** identical in both environments.
- **Python version and checkpoints** (`checkpoint_python_version_check.txt`):
  - **What fails:** the pilot model saved on Kaggle (Python 3.13) does not open with Python 3.12 (`No module named 'pathlib._local'`).
  - **Why:** `adapt_italian.py` saves its options, including folder paths as `pathlib` objects, through the course's `save_checkpoint`. Python 3.13 records their class under `pathlib._local`, a name Python 3.12 does not have.
  - **What works:** the 50B also holds `pathlib` objects, but it was saved with Python 3.12, and it opens with both versions.
  - **Effect:** only files made on Kaggle are affected when they are opened on the RTX 3090. The final runs start from the 50B and save and resume on the same machine.
- **Not checkable on the Mac:**
  - BF16, FlashAttention, Liger and `torch.compile` on the GPU. Our adaptation script has so far run only in fp16 with sdpa, on the T4.
  - GPU memory at micro-batch 20; the reference is 19.25 GiB of 24.
  - The real speed: the 3090 time estimates come from the course's reference throughput.

## Decision

The environment of the course installer runs our code on the CPU with the same results as Kaggle. Nothing here changes the plan.

Things to settle before the RTX 3090 (Vast.ai), each with its own go from the group:
1. **Launcher:** a script for the 3090 that records what the Kaggle notebooks record:
   - commit and code version, commands, exit codes and times;
   - `pip freeze`, the GPU and driver, the machine.
2. **Package versions:** a constraints file with the versions tested here. Only torch, datasets, einops, Liger, FlashAttention and `lm_eval` are pinned by the course; everything else would be resolved on the day of installation.
3. **Paths in checkpoints:** `adapt_italian.py` should save paths as text, so that checkpoints open with any Python version; with a test.
4. **Vast.ai procedure:**
   - an image with Python 3.12, and a host whose driver supports CUDA 12.8;
   - an on-demand instance and enough disk, chosen at creation;
   - no credentials and no personal data on the machine; the Italian corpus is copied from the Mac and checked against `data.sha256`;
   - results are copied off the machine during the runs.
5. **First run on the 3090:** a short check before A and B (a few updates, save and resume, quick evaluations), for what the Mac cannot test.

## Files in this folder

- `RUN.md`.
- `pip_freeze.txt`, `versions_vs_kaggle_like_env.txt` and `install.log`.
- `tests.log.gz` and `fingerprints.json`.
- `quick_50b/`: `summary.json`, `records.jsonl.gz` and the log. Quick check only, never reported.
- `dry_run_tiny_model_summary.json` and `make_tiny_full_context_model.py`. The dry run's records (5 MB) are not kept; their sha256 is in `comparison.txt`.
- The loss and English benchmark results:
  - `loss_it_dev64_3090_env.json` and `loss_it_dev64_kaggle_like_env.json`;
  - `loss_en_full_3090_env.json`;
  - `bench_en_limit20_3090_env.json` and `bench_en_limit20_kaggle_like_env.json`.
- `run_loss_checks.sh`, `run_loss_it.sh` and their logs (`loss_checks.log.gz`, `loss_it.log`).
- `compare.py` and `comparison.txt`.
- `checkpoint_python_version_check.py` and `checkpoint_python_version_check.txt`.
