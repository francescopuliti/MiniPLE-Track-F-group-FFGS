# MiniPLE Challenge, Track F: teaching the 50B model Italian without forgetting English

Francesco Puliti, Sara Marini — FDS course project (Sapienza), December 2026.

**Report:** [`miniple-challenge/templates/REPORT.md`](miniple-challenge/templates/REPORT.md) (same text as the submitted PDF).

The course gives a small English language model, the **50B** (146.5M parameters, trained on 50 billion English
tokens). We continue its pretraining on Italian text. The risk is that it forgets English. Our hypothesis is that
**English replay** (mixing some of the English data the model last trained on into every update), at 20%, limits
the forgetting of English at a small cost in Italian; 10% and 40% replay are the ablation.

Everything is compared at the same budget: **1 billion training tokens** per model, same starting weights,
optimizer, learning rate schedule, data order and seed (1337). Only the amount of English replay changes.

| Model | English replay | Italian dev, bits per byte ↓ | English validation, loss ↓ | Italian test, bits per byte ↓ |
|---|---:|---:|---:|---:|
| 50B (start) | — | 2.2162 | 2.7996 | 2.2137 |
| A | 0% | 1.0259 | 4.4829 | 1.0221 |
| C1 (ablation) | 10% | 1.0334 | 3.3133 | — |
| B | 20% | 1.0432 | 3.1766 | 1.0395 |
| C2 (ablation) | 40% | 1.0683 | 3.0534 | — |

- **Main result (A against B, decided before the runs):** with 20% replay the English loss rises by 0.38
  instead of 1.68, i.e. 22% of A's rise (the prediction required at most 50%), and Italian costs 1.7% in bits
  per byte (the prediction allowed at most 2%). The prediction is confirmed, with a narrow margin on Italian.
- **Ablation:** the first 10% of replay does most of the work (C1 keeps only 30% of A's English rise for 0.7%
  of Italian); going to 20% or 40% buys less and less. On the English benchmarks the gain keeps growing up to
  40%, while the Italian benchmarks hardly separate the four replay levels (MultiBLiMP grammar is the exception:
  C1 is best).
- All results are from one seed. The Italian test split was scored once, at the end, on 50B, A and B only.

The full plan, every decision with its date and the ledger of all runs (failed ones included) and costs are in
the proposal: [`miniple-challenge/templates/PROPOSAL.md`](miniple-challenge/templates/PROPOSAL.md).
The course's result metadata is filled for B in [`miniple-challenge/templates/result.json`](miniple-challenge/templates/result.json),
and in the same format for A, C1 and C2 (`result_A.json`, `result_C1.json`, `result_C2.json`, same folder); `analysis/make_result_json.py`
rebuilds all four from the run records.

## What is where

| Folder | What it holds |
|---|---|
| [`miniple-challenge/`](miniple-challenge/) | The course repository ([spindro/miniple-challenge](https://github.com/spindro/miniple-challenge) at `99aa2da`, tag `upstream-99aa2da`) with our additions, listed below. The course files we did not list are unchanged. |
| [`vast/`](vast/) | The launcher for the rented RTX 3090 (`run_3090.py`), the Mac-side copy tool (`mac_sync.py`), the tested package versions, the procedure, and the **records of the two RTX 3090 sessions** in `vast/records/`: commands, logs, metrics, evaluations, hashes. |
| [`kaggle/`](kaggle/) | The Kaggle notebooks used for development on a free T4 (corpus preparation, starting-point measurements, smoke test, learning-rate pilot, benchmark checks) and one record per attempt in `kaggle/runs/`, failed attempts included. These are development runs; no reported number comes from them. |
| [`analysis/`](analysis/) | `make_plots.py` (all figures, with their data as CSV in `analysis/plots/data/`) and `benchmark_stats.py` (paired tests, error examples; results in `analysis/stats/`). |

Our code in `miniple-challenge/`:

| File | What it does |
|---|---|
| `prepare_italian_data.py` | Builds the Italian corpus from FineWeb2 (train, dev, test), removes near-duplicates of dev/test and documents that contain benchmark text. |
| `scripts/collect_benchmark_texts.py` | Lists the questions and answers of the 11 Italian benchmarks, for the decontamination above. |
| `adapt_italian.py` | Continued pretraining from the 50B weights with a fixed share of English replay. Reuses the course's `train.py` without changing it. |
| `scripts/evaluate_loss_it.py` | Italian loss and bits per byte on the dev (or, once, the test) split. |
| `scripts/evaluate_it_benchmarks.py` | The 11 Italian benchmarks (41 tasks) with the course's pinned `lm_eval`, one saved record per question. |
| `scripts/evaluate.py` | Course file; we added `--attn` and `--dtype` so it also runs on a T4. The defaults are unchanged. |
| `tests/test_*.py` | One test file for each of the above (`python -m unittest discover -s tests`). |

## Results, figures and statistics

- Records of the final runs: [`vast/records/rtx3090_20261211/RUN.md`](vast/records/rtx3090_20261211/RUN.md)
  (50B, A, B, the final test) and [`vast/records/rtx3090_20261221/RUN.md`](vast/records/rtx3090_20261221/RUN.md)
  (ablation C1 and C2, and B evaluated again on the second machine: identical numbers).
- Figures: `analysis/plots/en/` (report), `analysis/plots/en_slides/` (presentation), `analysis/plots/it/`
  (Italian labels). Figures 1-5 are the ones shown on 21 December; 6-8 add the ablation.
- Paired tests between models, the Evalita sentiment failure case and the MultiBLiMP error examples:
  `analysis/stats/`.

## How to reproduce

The numbers come from one RTX 3090 (Vast.ai), Ubuntu 24.04, Python 3.12, PyTorch 2.8.0 + CUDA 12.8, bf16,
FlashAttention. The exact package versions are in [`vast/constraints_3090.txt`](vast/constraints_3090.txt);
every session also saved its full environment (`vast/records/*/sessions/`).

**1. Setup.** Follow the course setup (`miniple-challenge/docs/SETUP.md`): install, download the prepared
English 3B corpus and the 50B checkpoint, and check their hashes. Our launcher does the same with the tested
versions:

```bash
python3 vast/run_3090.py install      # course installer + requirements-eval.txt, pinned to constraints_3090.txt
python3 vast/run_3090.py preflight    # the course checks, in the order of SETUP.md
```

**2. Italian corpus** (CPU only, about 3 hours; we ran it on Kaggle, record `kaggle/runs/data_it_v3/`):

```bash
cd miniple-challenge
python scripts/collect_benchmark_texts.py --out benchmark_texts.jsonl
python prepare_italian_data.py --out-dir data_it/fineweb2_ita_3b_v3 --cache-dir /tmp/fineweb2_ita_cache \
  --train-tokens 3000000000 --dev-tokens 5000000 --test-tokens 5000000 --seed 1337 \
  --benchmark-texts benchmark_texts.jsonl
```

The result must match the SHA256 values in the proposal (train `809dca05…`, dev `2e9ffc74…`,
test `2cb14159…`). FineWeb2 is read at revision `af9c13333eb981300149d5ca60a8e9d659b276b9`.

**3. Training** (about 4.2 hours per model on a 300 W RTX 3090). The launcher builds the command from the plan,
records everything and resumes by itself after an interruption:

```bash
python3 vast/run_3090.py train A      # 0% English; also: B (20%), C1 (10%), C2 (40%)
```

For B it runs exactly this (from `vast/records/rtx3090_20261211/runs/B/segments.jsonl`; A, C1 and C2 differ
only in `--replay-share`):

```bash
python -u adapt_italian.py --italian-dir data_it/fineweb2_ita_3b_v3 --english-dir data/ultrafineweb_3b \
  --out-dir runs/B --init-checkpoint baselines/50b/final_l3_mix.pt \
  --init-sha256 957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898 \
  --replay-share 0.2 --replay-mix l2_qa_style --end-tokens 1000000000 --branch-tokens 250000000 500000000 \
  --lr-scale 1.0 --warmup-tokens 10000000 --decay-fraction 0.2 --seq-len 2048 --micro-batch 20 \
  --dtype bf16 --attn flash --loss-backend liger --compile-mode max-autotune-no-cudagraphs \
  --eval-interval 250 --eval-it-sequences 256 --eval-en-sequences 128 --eval-batch 8 \
  --save-interval 1000 --log-interval 10 --seed 1337 --compile
```

**4. Evaluation** of one model (`python3 vast/run_3090.py evaluate B` runs all four):

```bash
python scripts/evaluate_loss_it.py --checkpoint CKPT --data-dir data_it/fineweb2_ita_3b_v3 --splits dev --english \
  --batch-size 4 --dtype bf16 --attn flash --out it_dev.json
python scripts/evaluate_loss.py --checkpoint CKPT --data-dir baselines/validation --batch-size 20 --dtype bf16 --out en_val.json
python scripts/evaluate.py --checkpoint CKPT --data-dir baselines/validation --batch-size 8 --dtype bf16 --attn flash --out en_bench.json
python scripts/evaluate_it_benchmarks.py --checkpoint CKPT --batch-size 16 --dtype bf16 --attn flash --out-dir it_bench
```

**5. Figures and statistics** (no GPU; they read only `vast/records/`):

```bash
python analysis/make_plots.py --lang en            # also: --lang it, --lang en --slides
python analysis/benchmark_stats.py
python -m unittest analysis/test_benchmark_stats.py
```

**Which code ran.** The code sent to each machine is tagged in this repository: `kaggle-code-v1` … `kaggle-code-v10`
for the Kaggle notebooks, `vast-code-v1` for the first RTX 3090 session (50B, A, B) and `vast-code-v2` for the
second (C1, C2). Every record names its tag, and the launcher saved the SHA256 of every code file it ran.

## Models

The final checkpoints are in the [Release `models-v1`](../../releases/tag/models-v1) of this repository (too large
for Git). They are the files written by the training runs, unchanged (full training state: weights, optimizer and
data position; about 1.4 GB each).

| File | Model | SHA256 |
|---|---|---|
| `A_final.pt` | A, 0% English | `b192ceecfe953bf230d902b8af4e23015ddb0394518f248164579d5a62634e4d` |
| `B_final.pt` | B, 20% English | `1bfc3fa1f54707b6079960d14beef06382bf5ac5842fb853781affd3fc261cb0` |
| `C1_final.pt` | C1, 10% English | `033d884c8704a9dcfa272dc916d82667823deb511b52b9c58634a5d1c265420c` |
| `C2_final.pt` | C2, 40% English | `2588959856428a5b2f70e838484fddc724b64fdb6da8b8fbab7f0edfaa79ad71` |

The starting point is the course's 50B checkpoint `final_l3_mix.pt` (SHA256 `957249a4…7898`, course release
`v1.1.0`). To use a model, check its hash and load it with the course code (it is a pickle, so load only files
whose hash matches). Generation needs an NVIDIA GPU, as in the course's `generate.py`:

```bash
shasum -a 256 B_final.pt
cd miniple-challenge
python scripts/evaluate_loss_it.py --checkpoint ../B_final.pt --data-dir data_it/fineweb2_ita_3b_v3 --splits dev
python scripts/generate.py --checkpoint ../B_final.pt --data-dir baselines/validation --prompt "La capitale d'Italia è"
```

## Data, licences and credits

- **Italian text:** FineWeb2 (`HuggingFaceFW/fineweb-2`, config `ita_Latn`, revision `af9c1333…`), ODC-By 1.0.
  The corpus files are not in this repository; step 2 rebuilds them exactly.
- **English replay and validation:** the course's prepared corpus (Ultra-FineWeb, Apache 2.0, and
  Ultra-FineWeb-L3, see `miniple-challenge/docs/DATA_ATTRIBUTION.md` and `docs/licenses/`). It is not
  redistributed here, as the L3 notice asks.
- **Model, tokenizer and training code:** the course repository and its credits (`miniple-challenge/README.md`,
  `docs/DATA_ATTRIBUTION.md`; tokenizer from nanochat, MIT).
- **Benchmarks**, all used through the course's pinned `lm_eval` at the dataset revisions listed in the proposal:
  Evalita-LLM (Magnini et al., 2025), MultiBLiMP, Global PIQA, XCOPA, and the Okapi translations of HellaSwag and
  ARC. Their cards give CC BY, CC BY-SA, CC BY-NC or CC BY-NC-SA. **The Evalita word-in-context task
  (`evalitahf/word_in_context`) declares no licence** on its dataset card at the pinned revision; it only points
  to the original task, [WiC-ITA](https://wic-ita.github.io/index.html). Our saved records keep question text
  only for MultiBLiMP; for every other benchmark they keep answers and scores, not the questions.

## How we worked

Plan first, then runs: every choice was written into the proposal before the run it affected, and the thresholds
of the main prediction were fixed before A and B were trained. Development happened on Kaggle's free T4; all
reported numbers come from the RTX 3090. Total GPU spend: about 8.6 US dollars on Vast.ai, plus about 8.5 free
Kaggle T4 hours and 4.9 Kaggle CPU hours (corpus preparation).
