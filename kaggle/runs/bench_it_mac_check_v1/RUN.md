# bench_it_mac_check_v1: Italian benchmark evaluator, dataset fingerprints and a short real check on the Mac

- **Status:** Done
- **Purpose:** level 2 of the checks decided on 9 December (`templates/PROPOSAL.md`, Final evaluation, "Italian benchmark evaluator"). The offline tests use fake tasks; this check runs the evaluator on the real datasets and a real model before any GPU time.
  1. Compute the question counts and content fingerprints of the 41 tasks from the pinned dataset revisions, to pin them in the script.
  2. Run all 41 tasks with one pilot model and 20 questions per task. **The scores are not used:** 20 questions mean nothing, and the output is marked "quick check only (--limit): never reported".
- **Authorised:** 10 December 2026, group (Francesco Puliti): "sì, fai il commit e la prova breve sul Mac"; recorded with "sì, registra la prova e prepara il notebook Kaggle".
- **When (UTC):** 2026-12-09, fingerprints about 23:20, quick check 23:22:19–23:25:06 (2 min 47 s, of which 93 s scoring).
- **Where:** the Mac (Apple Silicon arm64, macOS 27.2.1), CPU only, fp32, sdpa, batch 16. Python 3.12.16, torch 2.15.0, datasets 5.0.1, numpy 2.5.5, `lm_eval` 0.4.14.dev0 at commit `d6de81643928d653435c431bae19945d41d32520` (from `requirements-eval.txt`). Packages in `pip_freeze.txt`.
- **Code:**
  - `miniple-challenge/scripts/evaluate_it_benchmarks.py` at commit `be94a9e` (sha256 `e8aa7799e12c9b32531d0d4f33abd7332bf09df5ef197df60e11a79c37df0b53`).
  - The fingerprints were computed with the script of commit `b22fb90`, whose fingerprints were not yet pinned. The quick check ran on the working tree with the fingerprints inserted, which was committed unchanged right after as `be94a9e`.
  - The git tag `run/bench_it_mac_check_v1` marks the commit that adds this folder.
  - `run_with_shim.py`, written for this check and stored here, lets Python 3.12 open the pilot model. That model was saved on Kaggle with Python 3.13, whose pickles refer to `pathlib._local`. The wrapper maps that name onto Python 3.12's `pathlib` and then runs the script unchanged. On Kaggle (Python 3.13) no wrapper is needed.
- **Inputs:**
  - The eleven datasets, downloaded from the Hugging Face Hub into a new, empty cache at the revisions of the PROPOSAL. The cache folders carry exactly those revisions.
  - The pilot model `kaggle/runs/pilot_lr_v1/models/pilot_lr_1_final_weights.pt`, sha256 `4491d96ed5811a44766a60c81217fd1a6ed59307ee869b3fbaa7518786b3906c` (as in `../pilot_lr_v1/models.sha256`), at step 183.
  - The frozen tokenizer in `miniple-challenge/baselines/validation/`.
- **Ledger row:** `templates/PROPOSAL.md`, "bench_it Mac check".

## Commands

Run from `miniple-challenge/`. `$S` is a session scratch folder and is not kept. `$S/hf_bench` started empty; `$S/hf_home` is the cache filled by the collector on 7 December.

| Step | Command | Exit | Duration |
|---|---|---:|---|
| 1 | `HF_HOME=$S/hf_bench python scripts/evaluate_it_benchmarks.py --fingerprints-only > fingerprints.json` | 0 | about 1 min |
| 2 | `HF_HOME=$S/hf_home HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python scripts/evaluate_it_benchmarks.py --fingerprints-only` | 0 | under 1 min |
| 3 | `HF_HOME=$S/hf_bench HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python run_with_shim.py scripts/evaluate_it_benchmarks.py --checkpoint ../kaggle/runs/pilot_lr_v1/models/pilot_lr_1_final_weights.pt --out-dir $S/level2/pilot_1x_limit20 --limit 20` | 0 | 2 min 47 s |

Between steps 2 and 3, the 41 fingerprints of step 1 were written into `FINGERPRINTS` in the script, and the test was changed to require all of them; the 11 tests pass.

## Result

**Fingerprints** (`fingerprints.json`):
- All 41 tasks have the expected number of questions.
- The fresh download (step 1) and the 7 December cache (step 2) give byte-identical outputs. The questions to be scored are therefore the ones checked for decontamination.
- The six prompts of each Evalita-LLM task share one fingerprint, so they use the same questions.

**Quick check** (`pilot_1x_limit20_summary.json`, `pilot_1x_limit20_records.jsonl.gz`):
- **The run:** all 41 tasks ran. 820 records, 20 per task, each with the right number of options:
  - 2 options: TE, WiC, HS, MultiBLiMP, Global PIQA and XCOPA;
  - 4 options: SA, FAQ, HellaSwag and ARC;
  - 5 options: AT.
- **Checks:** 0 truncated requests. The dataset check passed for every task. Every metric recomputed from the records matched the harness value; a mismatch would have stopped the run.
- **Evalita-LLM:** the six prompts of each task have the same questions (`questions_aligned_across_prompts`).
- **MultiBLiMP:** the records keep both sentences, the phenomenon, the feature change, the distance, the attractor flag and the treebank sentence id.
- **Status:** "quick check only (--limit): never reported". The scores are not read or used.
- **Size and speed:** the records take about 80 KB for 820 questions, so about 5 MB per model for a full run of about 47,000 questions. Scoring speed on the Mac CPU was about 9 questions per second.
- **Warnings in the log:** sklearn warned "Recall is ill-defined" on some 20-question Evalita subsets, where a class does not occur. The F1 values follow the harness definitions unchanged.

## Decision

The evaluator works on the real datasets, and the fingerprints are pinned (`be94a9e`). Next: the Kaggle T4 check run with the 50B and the three pilot models (decision 6), prepared as notebook `kaggle/bench_it_check/`.

## Files in this folder

| File | What it is |
|---|---|
| `RUN.md` | this card |
| `fingerprints.json` | step 1 output: question count and fingerprint of the 41 tasks |
| `fingerprints.log.gz` | step 1 stderr (download progress) |
| `run_with_shim.py` | the Python 3.12 wrapper used in step 3 |
| `pilot_1x_limit20_summary.json`, `pilot_1x_limit20_records.jsonl.gz` | step 3 outputs (quick check, not reported) |
| `pilot_1x_limit20_stdout.json`, `pilot_1x_limit20.log.gz` | step 3 stdout and stderr |
| `pip_freeze.txt` | packages of the Mac environment |
