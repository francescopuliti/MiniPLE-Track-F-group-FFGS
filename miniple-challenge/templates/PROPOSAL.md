# Experiment proposal

- Team / authors: [to be completed: names and student IDs]
- Primary track (A/B/C/D/E/F; specify D objective or F starting condition): **F — Italian model, starting condition 1: continued pretraining of the supplied 50B English base model** (not scratch training, no SFT).
- One-sentence research question: When the 50B model is adapted to Italian with a fixed budget of 3B training tokens, how much English replay (0–40% of the tokens, drawn from the 50B's final English data mixture) is needed to limit English forgetting, and how much Italian quality does it cost?
- Hypothesis and mechanism: Continued pretraining on Italian alone reuses the model's limited capacity (146.5M parameters) for a strongly shifted distribution, so English quality degrades (catastrophic forgetting). Mixing a fixed share of the English data the model last trained on rehearses that distribution and should reduce forgetting, at the cost of fewer Italian tokens. Measurable prediction at 3B tokens: 20% replay (B) reduces the rise in English validation CE over the unmodified 50B by at least half compared with 0% replay (A), while B's Italian dev bits-per-byte is at most 2% worse than A's. The hypothesis is rejected if B's English retention is not clearly better than A's, or if B's Italian cost exceeds 2%. The thresholds are fixed before the final runs and are not changed afterwards.
- Primary metric and exact success criterion:
  - Italian quality: bits per byte (and token CE) on the full Italian dev split (5,000,541 tokens, all 2,441 windows of 2,048 tokens), computed with `scripts/evaluate_loss_it.py`.
  - English retention: full-vocabulary CE on the frozen L2 validation (128 × 2,048), plus the four original zero-shot benchmarks without `--limit` (HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm`).
  - Success criterion: the prediction above, evaluated at the final 3B checkpoints of A and B; benchmark differences are reported with their standard errors.
  - Starting point of the 50B (development measurement on a Kaggle T4, fp16, sdpa): Italian dev CE 4.2211 / 2.2154 bits per byte; English validation CE 2.7964 (official reference 2.79972, RTX 3090 BF16); HellaSwag 0.3906, PIQA 0.6779, ARC-Easy 0.5829, ARC-Challenge 0.2782 (official 0.3923 / 0.6795 / 0.5838 / 0.2765). For the report, the 50B is re-measured on the RTX 3090 with the same settings as the adapted models.
- Control and treatment (what changes, what is held fixed):
  - Reference: the unmodified 50B (no adaptation).
  - Control A: 0% replay (Italian only).
  - Treatment B: 20% English replay.
  - Changes between A and B: only the replay share. With the same total budget, B reads 2.4B Italian + 0.6B English tokens; A reads 3.0B Italian.
  - Held fixed: starting weights, fresh optimizer and its settings, total token budget, learning-rate schedule, batch geometry, the Italian document order (B reads a prefix of the same Italian stream as A), replay composition, seed 1337, evaluation protocol, hardware and precision.
- Parameters: total / trainable / active / auxiliary; expected peak VRAM:
  - Parameters: 146,496,016 total = trainable = active; no auxiliary heads or experts; architecture unchanged.
  - Expected peak VRAM: the reference training used 19.25 GiB on the RTX 3090 (micro-batch 20, full softmax, BF16, FlashAttention), and we keep the same model and batch. On the Kaggle T4 (16 GB) we use a smaller micro-batch with more gradient accumulation and the same tokens per update. Measured in the smoke test: micro-batch 5 (16 micro-batches per update) peaks at 13.5 GiB; micro-batch 8 or more runs out of memory.
- Starting seed or checkpoint SHA256 and inherited training budget:
  - Starting checkpoint: `baselines/50b/final_l3_mix.pt`, SHA256 `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`.
  - Inherited budget: 49,999,872,000 English training tokens, ending with LR = 0.
  - Only the model weights are loaded. The optimizer state stored in the checkpoint is not loaded: a new optimizer of the same type (Muon for hidden matrices + auxiliary AdamW) starts from zero. Seed 1337.
- Data sources/revisions, tokenizer, splits, mixture, planned repeat exposure:
  - Tokenizer: the frozen course tokenizer (SHA256 `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`). Measured efficiency on Italian: 2.75 bytes/token and 2.38 tokens/word, against about 4.66 bytes/token on the English validation. This is why we report bits per byte next to CE.
  - Italian source: FineWeb2 `ita_Latn` at revision `af9c13333eb981300149d5ca60a8e9d659b276b9` (ODC-By 1.0), prepared with `prepare_italian_data.py` and seed 1337.
  - Italian train: `train_it.bin`, 3,000,000,001 tokens (2,610,377 documents) from `train/000_00000.parquet`, in seeded row-group order with a shuffle of documents within blocks.
    - 35,282 documents were removed as near-duplicates of dev/test (sharing at least 50 word 13-grams, or at least half of their own), plus 105 with the same URL and 4 internal duplicates.
    - SHA256 `0bb15db4b30b711868c3ab65e421ea62af81311cbf58729fac51c7ab8f2f06c6`.
  - Italian dev: `dev_it.bin`, 5,000,541 tokens (4,099 documents), SHA256 `d1de26d62b3e5720605cf8aaeaa116648ec79a010dddec38623a540ca92076ed`.
  - Italian test: `test_it.bin`, 5,001,665 tokens (4,134 documents), SHA256 `5d6164a2a10f56dc72e7da1ca8044ef869b7ac67c511c2594e22c6a824b9e9bc`.
  - Dev and test come from the official FineWeb2 test split, are document-disjoint and are protected against near-duplicates. Dev/test were reproduced byte-identically on two machines.
  - English replay source: the course's prepared 3B English corpus (Ultra-FineWeb L2 at `02c85641e3d19a854be2e09139c25adaa9518063`, Ultra-FineWeb-L3 QA and Multi-Style at `bc3b1ba986fcaef6871b9790a413b16267c2de0f`).
    - Composition is the 50B's final cooldown mixture: 50% L2 / 25% QA / 25% style.
    - `val_l2.bin` is never used for training.
    - The L3 data are not redistributed: on Kaggle they are downloaded into temporary storage only.
  - Mixing: every update reads 80 sequences of 2,048 tokens, and a fixed per-sequence pattern gives the exact replay share. For example, 20% = 64 Italian, 8 L2, 4 QA and 4 style sequences in every update. Each source is read once, in order, from its start. The data of an update therefore does not depend on the micro-batch size, so the Kaggle T4 and the RTX 3090 read the same sequences.
  - Repeat exposure: none within a run (Italian ≤ 3.0B of 3.0B tokens, English ≤ 1.2B of the available streams). The English replay documents were very likely already seen by the 50B, since they come from the same sources; this is the intended rehearsal and will be stated in the report.
- Training token budget, evaluation grid, learning-rate schedule:
  - Budget per arm: 18,310 updates × 163,840 tokens = 2,999,910,400 predicted tokens (Italian + English together). Ablations stop at the 1B branch point.
  - Evaluation grid:
    - every 250 updates (40,960,000 tokens), a quick check on a fixed subset of the Italian dev plus the English validation;
    - at each branch endpoint (0.5 / 1 / 2 / 3B), the full Italian dev, the English validation and the four English benchmarks;
    - Italian benchmarks at the final checkpoints.
  - Learning-rate schedule: a re-warmed warmup–stable–decay (WSD) schedule with a new linear warmup to a peak LR, a constant phase, then a linear decay to 0.
    - Warmup: 10M tokens, rounded up to 62 updates (10,158,080 tokens), from 0 to the peak LR.
    - Decay: linear to 0 over the last 20% of each endpoint. Branch endpoints at 0.5 / 1 / 2 / 3B are produced by decaying from checkpoints of the constant phase. For example, the 1B point decays from the 0.8B checkpoint. The branch decays add about 0.7B tokens per main arm.
    - Peak LR: chosen in the pilot among the 50B peak (Muon 8e-4 / AdamW 6e-4), ½ and ¼ of it (both optimizers scaled together), then fixed for all arms.
    - Selection rule, fixed before the pilot: the lowest Italian dev bits per byte at the end of the pilot run wins. If two values are within 0.01 bpb, the lower LR is chosen, since it should cause less forgetting. A value is discarded if the English validation CE rises above 3.5.
    - Other optimizer settings are unchanged from the 50B: weight decay 0.1, same betas, gradient clipping at 1.0.
    - Full-vocabulary softmax throughout (no sampled softmax).
- GPU model/allocation, estimated per-run and total GPU-hours:
  - No GPU budget was announced, so the team declares its own.
  - Final runs: 1 × NVIDIA RTX 3090 24 GB (rented: Vast.ai or Runpod), BF16, FlashAttention.
  - Development runs: Kaggle Tesla T4 (fp16, sdpa). These are recorded separately and never mixed with final numbers. A T4 with fp16 reproduced the 50B English validation CE within 0.0034 and all eight benchmark scores within 0.0033 (less than half a standard error).
  - Estimates for the RTX 3090, from the reference throughput with full softmax (about 75,000 tokens/s; the 3B reference took 10.6 h):

    | Run | Replay | Tokens | Estimated hours |
    |---|---|---|---|
    | A | 0% | 3B, with branches | ~15–17 |
    | B | 20% (50/25/25) | 3B, with branches | ~15–17 |
    | C1 | 10% (50/25/25) | 1B | ~4–5 |
    | C2 | 40% (50/25/25) | 1B | ~4–5 |
    | D | 20% (L2 only) | 1B | ~4–5 |
    | Evaluations, including the 50B re-measurement | — | — | ~2–3 |
    | **Total** | | | **~44–52 GPU-hours** |

  - Kaggle T4: about 0.8 GPU-hours used so far (smoke test included), plus about 1.9 CPU-hours for corpus preparation. Planned pilot: about 5–6 GPU-hours.
- Pilot, correctness check, and ablation:
  - Correctness checks: CPU unit tests on a tiny model, before any GPU run. They check that:
    - the loaded weights are identical to the 50B and the optimizer state is fresh;
    - the replay share is exact and deterministic for a given seed;
    - dev, test and `val_l2.bin` never enter training;
    - the LR schedule has the intended shape at warmup, constant and decay boundaries;
    - stopping and resuming gives the same result as an uninterrupted run;
    - token accounting is correct.
  - Smoke test (done on 5 December, 23 minutes on a Kaggle T4 after a queue of about 8.5 hours): 24 updates on the real 50B with 20% replay and ½× peak LR.
    - Micro-batch 5 fits (13.5 GiB peak); throughput about 6,700 tokens/s; fp16 skipped no update and the loss stayed finite.
    - The mixture was exact (64/8/4/4 sequences per update) and the LR followed the planned warmup, constant and decay shape.
    - Resuming from the update-20 checkpoint read the same data and matched the uninterrupted run: evaluations equal to 4 decimals, weights within 0.0002 (GPU non-determinism; on CPU the match is exact).
    - Branching from a stable checkpoint gave the intended decay to the new endpoint.
  - Pilot on Kaggle T4: about 30M tokens per setting (10M warmup, 14M constant, 6M decay), about 75 minutes each at the measured speed. Every pilot run includes the decay, so that different peak LRs are compared fairly.
    - Three peak LRs with 20% replay, to choose the LR.
    - Then a first look at 0% against 20% at the chosen LR.
    - The pilot selects settings only. It is too short to predict final values.
  - Ablations on the RTX 3090, at 1B tokens and compared with the 1B branch points of A and B:
    - C1/C2 vary the replay share (10% / 40%) with the composition fixed;
    - D varies the composition (L2 only) with the share fixed at 20%.
    - One factor changes at a time.
- Stopping conditions and target-checkpoint saving:
  - Stop a run if:
    - the loss becomes non-finite or gradients overflow repeatedly;
    - the training loss diverges, i.e. stays above its starting value after warmup;
    - the English validation CE rises above 3.5 during the pilot, which indicates a learning rate far too high.
  - The pilot can also stop a setting early when it is clearly dominated.
  - Saved checkpoints:
    - the stable-phase branch checkpoints at 0.4 / 0.8 / 1.6 / 2.4B;
    - the decayed endpoints at 0.5 / 1 / 2 / 3B;
    - a recovery checkpoint every 1,000 updates.
  - The submitted model is the final decayed 3B checkpoint of each main arm, with its SHA256.
- Final evaluation / untouched test plan:
  - The untouched Italian test split is scored once at the end, with `--allow-test`, on the final checkpoints of A and B and on the unmodified 50B. All other decisions use the dev split only.
  - Final English and Italian evaluations run on the RTX 3090 with identical settings for every model, including the 50B.
  - Italian benchmarks: a fixed set from ItaEval / Evalita-LLM with original prompts and metrics. The list will be fixed and documented before the final runs.
  - The report will also include representative Italian errors.
- Primary references and code revisions:
  - Course repository `spindro/miniple-challenge`, upstream `main` at `99aa2da1d91f8873be886a2662cdc4d8d21f2547`.
  - Our changes:
    - new `prepare_italian_data.py`;
    - new `scripts/evaluate_loss_it.py`;
    - `scripts/evaluate.py` with new `--attn/--dtype` options (defaults unchanged), and a note in `docs/SETUP.md`;
    - new `adapt_italian.py`, which reuses `train.py` functions without modifying `train.py`;
    - tests for each change.
  - Code versions: our working folder is a local git repository whose first commit is the unmodified upstream tree (tag `upstream-99aa2da`). Every code version uploaded to Kaggle is a tagged commit (`kaggle-code-v1` … `kaggle-code-v5`), verified file by file against the Kaggle dataset. `git diff upstream-99aa2da <tag>` gives the exact patch at any point.
  - References:
    - Ibrahim et al., *Simple and Scalable Strategies to Continually Pre-train Large Language Models*, arXiv:2403.08763v4 (4 September 2024): LR re-warming, LR re-decaying and replay of previous data, including an English → German shift;
    - FineWeb2 (`HuggingFaceFW/fineweb-2`, config `ita_Latn`) dataset card at revision `af9c13333eb981300149d5ca60a8e9d659b276b9`;
    - Ultra-FineWeb (`openbmb/Ultra-FineWeb`) at revision `02c85641e3d19a854be2e09139c25adaa9518063` and Ultra-FineWeb-L3 (`openbmb/Ultra-FineWeb-L3`) at revision `bc3b1ba986fcaef6871b9790a413b16267c2de0f`, as pinned in `baselines/3b/`;
    - Attanasio et al., *ItaEval and TweetyIta: A New Extensive Benchmark and Efficiency-First Language Model for Italian*, CLiC-it 2024 (Pisa, 4–6 December 2024), code at `github.com/RiTA-nlp/ita-eval`. The code revision will be pinned when the Italian benchmarks are chosen.
- Known risks or uncertainties:
  - Each arm is run with a single seed, so results are preliminary and small differences may be noise.
  - The tokenizer is inefficient on Italian: 3B tokens are only about 1.26B Italian words, and the 2,048-token context holds about 860 Italian words.
  - The pilot is short (about 1% of a final run) and cannot predict final values.
  - fp16 on the T4 may overflow in training (mitigated by the gradient scaler).
  - RTX 3090 time estimates are extrapolated from the reference throughput; our script was measured only on the T4 (about 6,700 tokens/s).
  - The replay data overlaps the 50B's own training sources.
  - Tuning budget: the peak LR is selected once, in the pilot with 20% replay, and then used for every arm, including the 0% control. All arms therefore share one tuning budget instead of each arm being tuned separately. This is a deliberate simplification: the LR is fixed before the final runs and is not a setting given to one arm only. It is reported as a limitation.
  - The Italian benchmarks are not yet chosen.
  - Cost depends on rental prices and availability.

## Experiment ledger

Each row names its record folder in the Track F working repository: `kaggle/runs/<record>/RUN.md` holds the purpose, the code version (git tag), the exact commands with exit codes and durations, the inputs with their hashes, the result and the decision. `notebook_source.py` in the same folder holds the exact notebook code that ran. All rows so far are development runs (Kaggle T4 or CPU).

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| setup (Kaggle T4), `setup_v1` | Environment check, 50B English validation CE | — | eval only | 0.02 T4 | Done: 51/51 tests; CE fp16 2.79636 / fp32 2.79629 | Use T4 with fp16 + sdpa for development |
| data_it v1 (Kaggle CPU), `data_it_v1_failed` | Italian corpus preparation | 1337 | — | CPU | Failed: a `tests` package on Kaggle shadowed the repo tests | Discover tests by path |
| data_it v2 (Kaggle CPU), `data_it_v2` | Italian corpus preparation | 1337 | 3.0B / 5.0M / 5.0M | 1.92 CPU | Done: hashes verified; dev/test identical to the Mac trial | Corpus frozen |
| eval_before (Kaggle T4), `eval_before_v1` | 50B before adaptation: Italian dev + English validation | — | eval only | 0.26 T4 | Done: Italian CE 4.2211 / 2.2154 bpb; English CE 2.7964 | Starting point recorded |
| bench_before v1–v2 (Kaggle T4), `bench_before_v1`, `bench_before_v2` | 4 English benchmarks on the 50B | — | eval only | 0.04 T4 | Stopped by tests: v1 test assumed no GPU; v2 Kaggle served stale code | Fix test; check code hashes in the notebook |
| bench_before v3 (Kaggle T4), `bench_before_v3` | 4 English benchmarks on the 50B | — | eval only | 0.12 T4 | Done: within 0.0033 of the 3090 reference | T4 trusted for development |
| smoke test (Kaggle T4), `smoke_adapt_v1` | Adaptation script runs end-to-end | 1337 | 3.9M (+ resume and branch) | 0.4 T4 | Done: micro-batch 5 at 13.5 GiB; ~6,700 tok/s; no fp16 skips; resume and branch as planned | Pilot with micro-batch 5 (~75 min per run) |
| pilot (Kaggle T4) | Peak LR: 1, ½, ¼ × the 50B peak (20% replay); then 0% vs 20% | 1337 | ~30M each | ~5 T4 | Planned | Fix the peak LR |
| A — control (RTX 3090) | 0% replay | 1337 | 3.0B | ~15–17 | Planned | — |
| B — candidate (RTX 3090) | 20% replay (50/25/25) | 1337 | 3.0B | ~15–17 | Planned | — |
| C1 / C2 — ablation (RTX 3090) | 10% / 40% replay | 1337 | 1.0B | ~4–5 each | Planned | — |
| D — ablation (RTX 3090) | 20% replay, L2 only | 1337 | 1.0B | ~4–5 | Planned | — |
