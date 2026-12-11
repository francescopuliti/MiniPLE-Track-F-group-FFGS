# Experiment proposal

- Team / authors: Francesco Puliti, Sara Marini
- Primary track (A/B/C/D/E/F; specify D objective or F starting condition): **F — Italian model, starting condition 1: continued pretraining of the supplied 50B English base model** (not scratch training, no SFT).
- One-sentence research question: When the 50B model is adapted to Italian with a fixed budget of 1B training tokens, how much does English replay (20% of the tokens, drawn from the 50B's final English data mixture, against none) limit English forgetting, and how much Italian quality does it cost?
- Hypothesis and mechanism: Continued pretraining on Italian alone reuses the model's limited capacity (146.5M parameters) for a strongly shifted distribution, so English quality degrades (catastrophic forgetting). Mixing a fixed share of the English data the model last trained on rehearses that distribution and should reduce forgetting, at the cost of fewer Italian tokens. Measurable prediction at 1B tokens: 20% replay (B) reduces the rise in English validation CE over the unmodified 50B by at least half compared with 0% replay (A), while B's Italian dev bits-per-byte is at most 2% worse than A's. The hypothesis is rejected if B's English retention is not clearly better than A's, or if B's Italian cost exceeds 2%. The thresholds are fixed before the final runs and are not changed afterwards; they were kept unchanged when the budget was reduced from 3B to 1B tokens on 11 December 2026, before any final run.
- Primary metric and exact success criterion:
  - Italian quality: bits per byte (and token CE) on the full Italian dev split (5,000,022 tokens, all 2,441 windows of 2,048 tokens), computed with `scripts/evaluate_loss_it.py`.
  - English retention: full-vocabulary CE on the frozen L2 validation (128 × 2,048), plus the four original zero-shot benchmarks without `--limit` (HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm`; raw and normalized accuracy are both reported where available).
  - Success criterion: the prediction above, evaluated at the final 1B checkpoints of A and B; benchmark differences are reported with their standard errors.
  - Starting point of the 50B (development measurement on a Kaggle T4, fp16, sdpa): Italian dev CE 4.2211 / 2.2155 bits per byte on the decontaminated dev split (`eval_50b_dev_v3`; 2.2154 on the dev split before decontamination); English validation CE 2.7964 (official reference 2.79972, RTX 3090 BF16); HellaSwag 0.3906, PIQA 0.6779, ARC-Easy 0.5829, ARC-Challenge 0.2782 (official 0.3923 / 0.6795 / 0.5838 / 0.2765). For the report, the 50B is re-measured on the RTX 3090 with the same settings as the adapted models.
- Control and treatment (what changes, what is held fixed):
  - Reference: the unmodified 50B (no adaptation).
  - Control A: 0% replay (Italian only).
  - Treatment B: 20% English replay.
  - Changes between A and B: only the replay share. With the same total budget, B reads 0.8B Italian + 0.2B English tokens; A reads 1.0B Italian.
  - Held fixed: starting weights, fresh optimizer and its settings, total token budget, learning-rate schedule, batch geometry, the Italian document order (B reads a prefix of the same Italian stream as A), replay composition, seed 1337, evaluation protocol, hardware and precision.
- Parameters: total / trainable / active / auxiliary; expected peak VRAM:
  - Parameters: 146,496,016 total = trainable = deployed = active per token; no auxiliary heads or experts; architecture unchanged.
  - Expected peak VRAM: the reference training used 19.25 GiB on the RTX 3090 (micro-batch 20, full softmax, BF16, FlashAttention), and we keep the same model and batch. On the Kaggle T4 (16 GB) we use a smaller micro-batch with more gradient accumulation and the same tokens per update. Measured in the smoke test: micro-batch 5 (16 micro-batches per update) peaks at 13.5 GiB allocated; micro-batch 8 or more runs out of memory. Reserved memory was not logged in the smoke test; it is logged from the pilot on. In the pilot, micro-batch 5 peaked at 13.54 GiB allocated and 14.04 GiB reserved of the T4's 14.56 GiB, a margin of about 0.5 GiB.
- Starting seed or checkpoint SHA256 and inherited training budget:
  - Starting checkpoint: `baselines/50b/final_l3_mix.pt`, SHA256 `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`.
  - Inherited budget: 49,999,872,000 English training tokens, ending with LR = 0.
  - Only the model weights are loaded. The optimizer state stored in the checkpoint is not loaded: a new optimizer of the same type (Muon for hidden matrices + auxiliary AdamW) starts from zero. Seed 1337.
- Data sources/revisions, tokenizer, splits, mixture, planned repeat exposure:
  - Tokenizer: the frozen course tokenizer (SHA256 `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`). Measured efficiency on Italian, the same on train, dev and test (`tokenizer_stats_v1`): 0.369 tokens per character, 0.363 per byte (2.75 bytes/token) and 2.38 tokens/word, against 4.67 bytes/token on the English validation (the whole file, BOS excluded; `source_choice_v1`). The dev split uses 58% of the 32,768 token types, and 22% of its tokens are single bytes, mostly word endings and the two halves of accented letters (`più`, `così` and `però` end in two single-byte tokens). This is why we report bits per byte next to CE.
  - Italian source: FineWeb2 `ita_Latn` at revision `af9c13333eb981300149d5ca60a8e9d659b276b9` (ODC-By 1.0), prepared with `prepare_italian_data.py` and seed 1337.
    - Chosen on 2 December 2026 over Clean Italian mC4 (`gsarti/clean_mc4_it` at `167d5696e91ac89f17936f9d0059031cbc4c9e99`). As docs/TRACKS.md asks, both were measured with the frozen tokenizer before choosing (`source_choice_v1`): one mC4 validation shard against the FineWeb2 Italian test split.
    - The tokenizer does not favour either: 2.76 against 2.75 bytes/token, and 2.38 against 2.37 tokens/word. Median document lengths are 697 and 705 tokens; 9% and 14% of the documents are longer than 2,048 tokens.
    - FineWeb2 was chosen because the course reading list points to it, it has an official held-out test split, near-duplicates are removed across the language, and it comes from the same family as the English replay corpus. Its crawls run to 2024 (mC4: to 2020), which raises the risk of benchmark text in training; decontamination handles it.
  - Corpus version: `data_it_v3`, the corpus re-prepared without benchmark contamination (see "Decontamination" under Final evaluation). It replaces `data_it_v2`, which the smoke test and the pilot used. The v2 hashes are kept in its record.
  - Italian train: `train_it.bin`, 3,000,000,001 tokens (2,617,732 documents) from `train/000_00000.parquet`, in seeded row-group order with a shuffle of documents within blocks.
    - Coverage: 2,655,717 documents read (2,656 of the file's 3,333 row groups), about 1.1% of the 238,984,437 documents of `ita_Latn`, all from one of its 85 train files.
    - Document lengths: median 689 tokens, mean 1,145; 12% of the documents are longer than the 2,048-token context (dev: 14%, holding 49% of the dev tokens).
    - 35,427 documents were removed as near-duplicates of dev/test (sharing at least 50 word 13-grams, or at least half of their own), plus 105 with the same URL and 4 internal duplicates.
    - 2,348 documents were removed because they contain benchmark text, and were replaced by the next documents of the same stream.
    - SHA256 `809dca05b66504f5c443ead74f79ef6d082311c09da5bff0bb0c2adae9e84fa6`.
  - Italian dev: `dev_it.bin`, 5,000,022 tokens (4,100 documents), SHA256 `2e9ffc7448a46db80af6694224aa56f27141bfa92194f40e24daba57159ad589`.
  - Italian test: `test_it.bin`, 5,002,537 tokens (4,128 documents), SHA256 `2cb14159a4a63e0944a1f06dd054766cc9fc86e87b97244461165aeefd6a0bd7`.
  - Dev and test come from the official FineWeb2 test split, are document-disjoint and are protected against near-duplicates. The v2 dev/test were reproduced byte-identically on two machines. v3 was checked against v2: apart from the removed documents and their replacements, every document is the same and in the same order.
  - English replay source: the course's prepared 3B English corpus (Ultra-FineWeb L2 at `02c85641e3d19a854be2e09139c25adaa9518063`, Ultra-FineWeb-L3 QA and Multi-Style at `bc3b1ba986fcaef6871b9790a413b16267c2de0f`).
    - Composition is the 50B's final cooldown mixture: 50% L2 / 25% QA / 25% style.
    - `val_l2.bin` is never used for training.
    - The L3 data are not redistributed: on Kaggle they are downloaded into temporary storage only.
  - Mixing: every update reads 80 sequences of 2,048 tokens, and a fixed per-sequence pattern gives the exact replay share. For example, 20% = 64 Italian, 8 L2, 4 QA and 4 style sequences in every update. Each source is read once, in order, from its start. The data of an update therefore does not depend on the micro-batch size, so the Kaggle T4 and the RTX 3090 read the same sequences.
  - Repeat exposure: none within a run (Italian ≤ 1.0B of the 3.0B prepared tokens, read from the start of the stream; English ≤ 0.2B of the available streams). The English replay documents were very likely already seen by the 50B, since they come from the same sources; this is the intended rehearsal and will be stated in the report.
- Training token budget, evaluation grid, learning-rate schedule:
  - Budget per arm: 6,103 updates × 163,840 tokens = 999,915,520 predicted tokens (Italian + English together). It was reduced on 11 December 2026 from 18,310 updates (2,999,910,400 tokens), and the ablations C1, C2 and D were dropped, for time and cost (see "Changes to the plan").
  - Evaluation grid:
    - every 250 updates (40,960,000 tokens), a quick check on a fixed subset of the Italian dev plus the English validation;
    - at each branch endpoint (0.25 / 0.5 / 1B), the full Italian dev, the English validation and the four English benchmarks;
    - Italian benchmarks at the final checkpoints.
  - Learning-rate schedule: a re-warmed warmup–stable–decay (WSD) schedule with a new linear warmup to a peak LR, a constant phase, then a linear decay to 0.
    - Warmup: 10M tokens, rounded up to 62 updates (10,158,080 tokens), from 0 to the peak LR.
    - Decay: linear to 0 over the last 20% of each endpoint. The final 1B point decays from update 4,882 (0.8B). The branch endpoints at 0.25B (1,525 updates) and 0.5B (3,051 updates) are produced by decaying from checkpoints of the constant phase, at updates 1,220 (0.2B) and 2,441 (0.4B). The branch decays add about 0.15B tokens per main arm.
    - Peak LR: chosen in the pilot among the 50B peak (Muon 8e-4 / AdamW 6e-4), ½ and ¼ of it (both optimizers scaled together), then fixed for all arms. Chosen: 1×, i.e. Muon 8e-4 / AdamW 6e-4 (pilot of 6 December, confirmed by the group on 7 December; see "Changes to the plan").
    - Selection rule, fixed before the pilot: the lowest Italian bits per byte on the full dev split at the end of the pilot run wins. If two values are within 0.01 bpb, the lower LR is chosen, since it should cause less forgetting. A value is discarded if the English validation CE rises above 3.5.
    - Other optimizer settings are unchanged from the 50B: weight decay 0.1, same betas, gradient clipping at 1.0.
    - Full-vocabulary softmax throughout (no sampled softmax).
- GPU model/allocation, estimated per-run and total GPU-hours:
  - No GPU budget was announced, so the team declares its own. Budget for the RTX 3090 (approved by the group on 11 December 2026): 10 $ of prepaid Vast.ai credit, with a maximum spend of 9 $ and no automatic top-up.
    - It covers the reduced plan (about 13–15 GPU-hours) with a 25% margin for a slower machine, at up to about 0.30 $/h for GPU and disk together (the course slides assume 0.30 $/h), plus data transfer: about 7 $ in all.
    - If the spend approaches 9 $, the work stops at the next checkpoint and the group decides. The actual spend is recorded in the ledger.
  - Final runs: 1 × NVIDIA RTX 3090 24 GB rented on Vast.ai (chosen 10 December 2026), BF16, FlashAttention. The software environment is the course installer's (`scripts/install.sh`: Python 3.12, PyTorch 2.8.0 with CUDA 12.8); it was rebuilt on the Mac and checked without a GPU before renting (`env_3090_mac_check_v1`). The installer fixes only some versions, so every package is installed in the version tested on the Mac (`vast/constraints_3090.txt`, checked in `constraints_mac_check_v1`); the installation stops if any installed version differs.
  - Development runs: Kaggle Tesla T4 (fp16, sdpa). These are recorded separately and never mixed with final numbers. The instructor confirmed that development runs on a T4 are acceptable, provided the final results are run on an RTX 3090 (recorded 6 December 2026). A T4 with fp16 reproduced the 50B English validation CE within 0.0034 and all eight benchmark scores within 0.0033 (less than half a standard error).
  - Estimates for the RTX 3090, from the reference throughput with full softmax (about 75,000 tokens/s; the 3B reference took 10.6 h):

    | Run | Replay | Tokens | Estimated hours |
    |---|---|---|---|
    | Setup and checks, smoke run, 50B evaluation | — | — | ~2.5–3 |
    | A, with the evaluation of its three endpoints | 0% | 1B, with branches at 0.25 / 0.5B | ~5–5.5 |
    | B, with the evaluation of its three endpoints | 20% (50/25/25) | 1B, with branches at 0.25 / 0.5B | ~5–5.5 |
    | Italian test split, once (50B, A, B) | — | — | <0.5 |
    | **Total** | | | **~13–15 GPU-hours** |

    All of it runs on one rented instance, with a stop after the smoke run for the group to confirm the measured speed (`vast/PROCEDURE.md`). The plan before 11 December (A and B to 3B, plus C1, C2 and D) was estimated at about 44–52 GPU-hours.

  - Kaggle T4: about 8.5 GPU-hours used so far (smoke test, pilot, the 50B re-measurement and the Italian benchmark check included: two failed attempts and the full check run, 1.8; the pilot took 5.3), plus about 4.9 CPU-hours for corpus preparation (v2 1.9, v3 3.0).
- Pilot, correctness check, and ablation:
  - Correctness checks: CPU unit tests on a tiny model, before any GPU run. They check that:
    - the loaded weights are identical to the 50B and the optimizer state is fresh;
    - the replay share is exact and deterministic for a given seed;
    - dev, test and `val_l2.bin` never enter training;
    - the LR schedule has the intended shape at warmup, constant and decay boundaries;
    - stopping and resuming gives the same result as an uninterrupted run;
    - token accounting is correct.
  - Smoke test (done on 5 December, 23 minutes on a Kaggle T4 after a queue of about 8.5 hours): 24 updates on the real 50B with 20% replay and ½× peak LR.
    - Micro-batch 5 fits (13.5 GiB peak allocated; reserved memory not logged); throughput about 6,700 tokens/s; fp16 skipped no update and the loss stayed finite.
    - The mixture was exact (64/8/4/4 sequences per update) and the LR followed the planned warmup, constant and decay shape.
    - Resuming from the update-20 checkpoint read the same data and matched the uninterrupted run: evaluations equal to 4 decimals, weights within 0.0002 (GPU non-determinism; on CPU the match is exact).
    - Branching from a stable checkpoint gave the intended decay to the new endpoint.
  - Pilot on Kaggle T4, in one notebook (about 5 GPU-hours): three runs with 20% replay at 1×, ½× and ¼× the 50B peak LR.
    - Each run reads about 30M tokens (183 updates: 62 warmup, 84 constant, 37 decay), about 75 minutes at the measured speed. All three read the same data in the same order. Every run includes the decay, so that the peak LRs are compared fairly.
    - A quick evaluation every 25 updates (256 Italian dev sequences and the full English validation) shows the trend as well as the endpoint. If a lower LR is catching up, it would likely do better over a final run; this is reported as a secondary signal and does not change the rule.
    - At the end of each run, the full Italian dev split and the English validation are measured with `scripts/evaluate_loss_it.py` on the final checkpoint and on the checkpoint saved just before the decay (update 146). This measures what the decay adds.
    - The four English benchmarks are run on the three final checkpoints. This is also a rehearsal of the evaluation of adapted models before the RTX 3090.
    - The selection rule above is applied to the full-dev results. The three final models (weights only) are kept to try the Italian benchmarks later, without new training.
    - The 0% against 20% comparison is not part of the pilot: no decision depends on it, and A and B measure it at full scale.
    - The pilot selects settings only. It is too short to predict final values, and a short run tends to favour a higher LR; the tie rule partly offsets this.
  - Ablations: none in the final plan. C1/C2 (10% / 40% replay) and D (20% replay, L2 only), planned at 1B tokens, were dropped on 11 December 2026 for time and cost (see "Changes to the plan"). If time remains after A and B, one of them may be added as a declared extra run, compared with the 1B endpoints of A and B.
- Stopping conditions and target-checkpoint saving:
  - Stop a run if:
    - the loss becomes non-finite or gradients overflow repeatedly;
    - the training loss diverges, i.e. stays above its starting value after warmup;
    - the English validation CE rises above 3.5 during the pilot, which indicates a learning rate far too high.
  - Saved checkpoints:
    - the stable-phase branch checkpoints at 0.2 / 0.4 / 0.8B;
    - the decayed endpoints at 0.25 / 0.5 / 1B;
    - a recovery checkpoint every 1,000 updates.
  - The submitted model is the final decayed 1B checkpoint of each main arm, with its SHA256.
- Final evaluation / untouched test plan:
  - The untouched Italian test split is scored once at the end, with `--allow-test`, on the final checkpoints of A and B and on the unmodified 50B. All other decisions use the dev split only.
  - English retention is measured on the frozen L2 validation (128 × 2,048), which is public and was used during development. Following docs/PROTOCOL.md, English results are labelled development-set results; as far as the group knows, no separate English test set will be provided (11 December 2026).
  - Final English and Italian evaluations run on the RTX 3090 with identical settings for every model, including the 50B. English validation CE uses the course evaluator `scripts/evaluate_loss.py` (batch 20, BF16, FlashAttention), the settings of the official 50B value 2.79972. Our `scripts/evaluate_loss_it.py --english` is used for development and as a cross-check.
  - Italian benchmarks: the fixed list below (decided 7 December 2026, before any Italian benchmark result was seen). All tasks are zero-shot multiple choice with the task definitions, prompts and metrics of the course's pinned `lm_eval` (commit `d6de81643928d653435c431bae19945d41d32520`, from `requirements-eval.txt`), and the datasets pinned at the revisions given. Every task in the list is reported for the 50B and for the final checkpoints of A and B, whatever its outcome, with raw and normalized accuracy where the task defines both.
    - Native Italian, main set:
      - Evalita-LLM, the six multiple-choice tasks (group `evalita-mp_mc`): textual entailment (`evalitahf/textual_entailment` @ `0a8682cc9db5e906374d79cc218b92dac04d7567`, 400 items), sentiment analysis (`evalitahf/sentiment_analysis` @ `857e8f37991fbad7166846fa650bd03190bc2437`, 2,000), word in context (`evalitahf/word_in_context` @ `405129892e8645000ed01e5f0fa8c463da272eb2`, 500), hate speech detection (`evalitahf/hatespeech_detection` @ `59dd5c4518ef9c88ff9a04d1cca913f9214d9d1f`, 1,763), admission tests (`evalitahf/admission_test` @ `5643f1e8957acc5cce096ff5ddae1fee1919641f`, 500) and FAQ (`evalitahf/faq` @ `c78458ff3e660c06db8175550183cbe3febc39ae`, 401). Each task is run with all of its six official prompts; as in the Evalita-LLM paper, we report the mean over prompts and the best prompt. The generative Evalita-LLM tasks (summarization, lexical substitution, named entities, relation extraction) are excluded: our evaluator scores multiple-choice likelihood only, and a base model of this size is not expected to follow those instructions.
      - MultiBLiMP, Italian (`multiblimp_ita`; `jumelet/multiblimp` @ `de923efa8d2483d6b13364ee68e65308e990a991`, 2,999 grammatical minimal pairs): the model must prefer the grammatical sentence. It needs no instruction, so it is informative for a small base model, and its pairs give readable examples of errors.
      - Global PIQA, Italian, non-parallel split (`global_piqa_nonparallel_cloze_ita_latn`; `mrlbenchmarks/global-piqa-nonparallel` @ `7394a871c9257746234b2f189bc585734862aa18`, 100 items written by native speakers, often about Italian culture). With 100 items the standard error is about 5 points.
    - Translated, secondary set, labelled as translated in every table: XCOPA Italian (`xcopa_it`; `cambridgeltl/xcopa` @ `042f78955ba48e6404616762fa6e05e839c3907a`, 500 items, human translation), HellaSwag Italian (`hellaswag_it`; `alexandrainst/m_hellaswag` @ `9d31dc982bd6285e081e3e3136332a38b9c1d7b7`, 9,193 items, machine translation) and ARC-Challenge Italian (`arc_it`; `alexandrainst/m_arc` @ `69b0991ee606079105c4f9e271bcc1fef0014e03`, 1,169 items, machine translation). They mirror two of the English benchmarks; no Italian ARC-Easy exists in the pinned harness.
    - Decontamination, done before the RTX 3090 runs (docs/PROTOCOL.md: "avoid exact and near duplicates across training, validation, and benchmarks"; AGENTS.md: check leakage "before training"):
      - All eleven benchmarks are checked against the Italian train, dev and test splits. For each item the checked text is the input together with the correct answer: the Evalita-LLM text or question, MultiBLiMP's grammatical sentence, Global PIQA's prompt and correct solution, XCOPA's premise and correct alternative, HellaSwag's context and correct ending, ARC's question and correct answer.
      - Texts are normalized on both sides: lower case, quotes and apostrophes unified, punctuation removed, whitespace collapsed. For MultiBLiMP the checked text is the original treebank sentence, which the dataset keeps in its `metadata` field ("del fondo", "prenderli"), instead of the `sen` field with the treebank's split contractions ("di il fondo", "prender li"), so that the form found in web text is checked (docs/TRACKS.md: "transformed copies"). The texts are collected by `scripts/collect_benchmark_texts.py` (19,525 items; file `benchmark_texts_v1.jsonl`, SHA256 `72b13a566eda772523a82f150280ac05b705d80b2bc50e20e5727a3ddecf180e`).
      - An item matches a document if they share a sequence of 13 consecutive words. An item shorter than 13 words matches if its whole normalized text occurs in the document.
      - Every matching document is removed, with no threshold: train documents are replaced by the next unused documents of the same seeded FineWeb2 stream, so the train split keeps its size. Dev and test documents are dropped. The corpus is re-prepared once with `prepare_italian_data.py --benchmark-texts`, which writes the exclusion list (filtering manifest `excluded_benchmark_docs.jsonl`). The hashes given above are those of the re-prepared corpus.
      - The report gives, per benchmark, the number of matching items and removed documents, the method and the exclusion list. Short generic items, such as some XCOPA premises, can match by chance; this is stated.
      - Measured before the re-preparation (record `decon_count_v1`, Mac CPU): the rule removes 33 of the 41,029 held-out source documents and 172 of a seeded sample of 200,000 train documents (0.09%; about 2,300 of the documents the train split reads, all replaced). 147 of the 172 come from four short, common phrases ("buona scuola" 116, "non so cosa fare" 21, "ci siamo passati tutti" 8, others 2); 25 are real overlaps with public texts (Universal Declaration of Human Rights, Constitution, Civil Code, laws, utility FAQ pages). The rule is kept as declared, with no minimum item length and no splitting of tweets at anonymization placeholders (`mention_N`, `url`, `user`); the report states these chance matches.
      - Re-preparation done (record `data_it_v3`, Kaggle CPU, 7 December):
        - 2,355 documents removed: 2,348 from train (0.09% of the documents read) and 7 candidates for dev/test (4 from dev and 3 from test), all matched by "buona scuola" or "non so cosa fare".
        - Removed documents per benchmark: Evalita SA 1,977, MultiBLiMP 265, Evalita FAQ 48, Evalita WiC 40, Evalita HS 17, Evalita AT 11, HellaSwag 5, Evalita TE 2, Global PIQA 2, XCOPA and ARC 0. A document can match more than one benchmark.
        - Manifest SHA256 `1bf4bd841d01f692d885a72f5836fe96481abd24dd54dbaeb0adc9d0b5bbdc6c`.
        - Compared with v2:
          - train: 2,341 documents left and 9,696 new ones followed;
          - dev: 4 documents left and 5 joined, which were v2 test documents;
          - test: 8 documents left (3 excluded, 5 moved to dev) and 2 new ones joined.
  - Representative Italian errors come from MultiBLiMP, with a rule fixed now:
    - the evaluator saves each model's choice for every pair (the per-question records described below);
    - for the 50B, A and B, the report counts errors per grammatical phenomenon, so every error is accounted for. The Italian pairs cover five phenomena: subject–verb agreement in person (1,584 pairs), number (797) and gender (12), and subject–participle agreement in gender (303) and number (303);
    - in addition, two pairs per phenomenon are drawn at random (seed 1337) among the pairs that B gets wrong, and the choices of the 50B and A on the same pairs are shown next to B's.
    - Limitation: these are grammatical errors only. Errors that appear only in free generation, such as repetitions or English words, are not covered. The MultiBLiMP sentences come from Universal Dependencies treebanks and keep the treebank's split of contracted forms ("di il" for "del", "prender li" for "prenderli"). Both sentences of a pair share this, so the comparison stays fair, but accuracies are not those of natural text.
  - No free-generation samples are produced. The examples above meet the course's request for failure cases (docs/TRACKS.md, slide 15), and generated text would only illustrate them.
  - Italian benchmark evaluator, decided on 9 December 2026, before any Italian benchmark result was seen:
    - Structure: a new script `scripts/evaluate_it_benchmarks.py`. It reuses the model wrapper of `scripts/evaluate.py` without modifying it, so the English benchmark scores stay those of the course code. It runs the 41 tasks of the list with the pinned `lm_eval`: 36 Evalita-LLM prompt tasks (6 tasks × 6 prompts) and one task for each of the other five benchmarks.
    - Per-question records: one compact line per question for every task, about 47,000 lines and 2–3 MB compressed per model. Each line holds:
      - the task, the prompt and the document number;
      - the gold answer;
      - the log-likelihood and the length of every option;
      - the raw and normalized choice, and the per-question metric values;
      - the harness's document and prompt hashes, which show that every model saw the same questions.
    - Text is kept only for MultiBLiMP, for the error examples:
      - the grammatical and the ungrammatical sentence, the phenomenon and the feature change (for example SG -> PL);
      - the distance between the agreeing words, whether attractors are present, and the treebank sentence id.
    - The harness's own sample log, which repeats every prompt and option (about 100 MB per model), is not kept.
    - Metrics: each task's official metric from the pinned harness:
      - accuracy for TE, FAQ, AT, MultiBLiMP, Global PIQA, XCOPA, HellaSwag and ARC;
      - normalized accuracy as well where the task defines it;
      - F1 for SA, WiC and HS, whose classes are unbalanced. SA uses its own two-class average; WiC and HS use the F1 of the positive class.
    - The script recomputes every metric from the per-question records and stops if a value differs from the harness's.
    - Standard errors are computed by the script for every task, uniformly: the closed form for accuracies, and 1,000 bootstrap resamples (seed 1337) for F1. The harness's slow 100,000-draw bootstrap is turned off.
    - Each value is shown next to its chance level: the score of uniform random guessing, simulated with seed 1337.
    - There is no single average across tasks, and native and translated tasks are kept in separate tables.
    - Main metric per task, fixed now. All defined metrics are still reported (docs/PROTOCOL.md: report raw and normalized accuracy, never swap them). Where an English counterpart exists, we follow the course's choice for it (docs/PROTOCOL.md: HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm`):
      - HellaSwag Italian and ARC Italian (ARC-Challenge): `acc_norm`;
      - Global PIQA: `acc`;
      - MultiBLiMP: `acc` (the two sentences differ by one word);
      - Evalita AT: `acc`, its first metric;
      - every other task has a single metric.
    - For Evalita-LLM the main value is the mean over the six prompts. The best prompt is also reported, marked as optimistic, because it is chosen on the test data itself.
    - Dataset check: every dataset is requested at its pinned revision. After loading, the script checks the number of questions and a fingerprint of their content against values computed once from the pinned revisions, and stops if anything differs. This way all models answer the same questions that were checked for decontamination. In the fingerprint, decimal numbers are rounded to 12 significant digits. Without this, different versions of the libraries that read the files would give different values for the same data (added 10 December, after `bench_it_check_v2`).
    - Checks before any GPU use:
      - offline tests on the Mac with a tiny model and small fake tasks, mutation-checked;
      - a short real run on the Mac with one pilot model and about 20 questions per task, to make sure all 41 tasks load. This run also computes the expected fingerprints, and its scores are not used;
      - the same checks in a copy of the GPU machine's environment, built on the Mac with the same Python series and the same package versions. They run on a copy of the code exactly as uploaded. They include a run of all questions with an untrained tiny model that has the real vocabulary and context length (added 10 December, after `bench_it_check_v1` and `v2` stopped for differences of environment).
    - First full run, on a Kaggle T4, as a check only:
      - the 50B and the three pilot models, after a quick run with a few questions on the 50B; about 1.5–2 T4 hours (estimate);
      - it measures the time per model for the RTX 3090 budget, checks the full run end to end, and shows early which tasks stay at chance;
      - no decision depends on it: the list, the metrics and the plan stay as fixed;
      - its numbers are development values (T4, fp16), never mixed with the RTX 3090 results;
      - the pilot models were trained on `data_it_v2`, before decontamination, for 30M tokens; this is stated next to their scores.
- Primary references and code revisions:
  - Course repository `spindro/miniple-challenge`, upstream `main` at `99aa2da1d91f8873be886a2662cdc4d8d21f2547`.
  - Our changes:
    - new `prepare_italian_data.py`;
    - new `scripts/evaluate_loss_it.py`;
    - `scripts/evaluate.py` with new `--attn/--dtype` options (defaults unchanged), and a note in `docs/SETUP.md`;
    - new `adapt_italian.py`, which reuses `train.py` functions without modifying `train.py`. Since 11 December its checkpoints store paths as text, so they open with any Python version (`env_3090_mac_check_v1`); training is unchanged;
    - new `scripts/collect_benchmark_texts.py`, which collects the Italian benchmark texts for decontamination;
    - new `scripts/evaluate_it_benchmarks.py`, the Italian benchmark evaluator (see "Italian benchmark evaluator"), which reuses the model wrapper of `scripts/evaluate.py` without modifying it;
    - `prepare_italian_data.py` with a new `--benchmark-texts` option, which removes the matching documents and writes the exclusion manifest (without the option the output is byte-identical);
    - tests for each change;
    - outside the course tree, in the Track F working repository: `vast/run_3090.py`, the launcher for the RTX 3090, and `vast/mac_sync.py`, which copies code and data to the instance and results back to the Mac (11 December). They run `adapt_italian.py` and the evaluators unchanged, with the course launcher's settings (micro-batch 20, BF16, FlashAttention, Liger, compiled execution, 4 threads), and record what docs/PROTOCOL.md asks: GPU model and UUID, driver, power and clock settings (the full `nvidia-smi -q`), software versions, precision, compile flags, threads, source revision, every training segment with its downtime and replayed updates, commands, logs and hashes. Their tests run tiny real trainings on the CPU, including an interrupted and resumed run that ends with the same weights as an uninterrupted one. `vast/constraints_3090.txt` lists the package versions tested on the Mac. The launcher runs the course installer unchanged with these versions, and lets pip also use PyPI, because the PyTorch index lacks three of the tested versions of torch's dependencies. `vast/PROCEDURE.md` is the step-by-step procedure for the RTX 3090 sessions: instance choice, setup in the `docs/SETUP.md` order, backups during the runs, what to do if the instance fails, and the end of a session.
  - Code versions: our working folder is a local git repository whose first commit is the unmodified upstream tree (tag `upstream-99aa2da`). Every code version uploaded to Kaggle is a tagged commit (`kaggle-code-v1` … `kaggle-code-v10` so far), verified file by file against the Kaggle dataset. `git diff upstream-99aa2da <tag>` gives the exact patch at any point.
  - References:
    - Ibrahim et al., *Simple and Scalable Strategies to Continually Pre-train Large Language Models*, arXiv:2403.08763v4 (4 September 2024): LR re-warming, LR re-decaying and replay of previous data, including an English → German shift;
    - FineWeb2 (`HuggingFaceFW/fineweb-2`, config `ita_Latn`) dataset card at revision `af9c13333eb981300149d5ca60a8e9d659b276b9`;
    - Ultra-FineWeb (`openbmb/Ultra-FineWeb`) at revision `02c85641e3d19a854be2e09139c25adaa9518063` and Ultra-FineWeb-L3 (`openbmb/Ultra-FineWeb-L3`) at revision `bc3b1ba986fcaef6871b9790a413b16267c2de0f`, as pinned in `baselines/3b/`;
    - Attanasio et al., *ItaEval and TweetyIta: A New Extensive Benchmark and Efficiency-First Language Model for Italian*, CLiC-it 2024 (Pisa, 4–6 December 2024), code at `github.com/RiTA-nlp/ita-eval`. Used as background on Italian evaluation; its fork of `lm_eval` is not used (see "Changes to the plan", 7 December);
    - Magnini et al., *Evalita-LLM: Benchmarking Large Language Models on Italian*, arXiv:2502.02289 (2025);
    - Jumelet et al., *MultiBLiMP: A Massively Multilingual Benchmark of Linguistic Minimal Pairs*, arXiv:2504.02768 (2025);
    - Global PIQA (Chang et al., 2025, `mrlbenchmarks.github.io`), XCOPA (Ponti et al., 2020) and the Okapi translations of HellaSwag and ARC (Lai et al., 2023), as used by the pinned `lm_eval` tasks; full citations in the report.
- Known risks or uncertainties:
  - Each arm is run with a single seed, so results are preliminary and small differences may be noise.
  - The budget is 1B tokens per arm (reduced from 3B on 11 December, for time and cost). Nothing is measured beyond 1B, so whether the benefit of replay grows or shrinks over a longer adaptation is not known. Only one replay share (20%) and one English composition are tested.
  - The tokenizer is inefficient on Italian: 1B tokens are only about 0.42B Italian words, and the 2,048-token context holds about 860 Italian words. About half of the dev tokens are in documents longer than the context, so much text is seen without the start of its document.
  - The Italian train split comes from one of the 85 FineWeb2 `ita_Latn` files; whether that file represents the others was not checked.
  - The pilot is short (about 3% of a final run) and cannot predict final values.
  - fp16 on the T4 may overflow in training (mitigated by the gradient scaler).
  - RTX 3090 time estimates are extrapolated from the reference throughput; our script was measured only on the T4 (about 6,700 tokens/s in the smoke test, 6,160 in the pilot).
  - The chosen peak LR (1×) had the highest English cost in the pilot: English CE +14% over the 50B against +7% at ½×, and 3.1 to 8.5 points lower English benchmark accuracy than the 50B. During the constant phase ½× was closing the Italian gap, so a lower LR might do better over 1B tokens. Both are reported as limitations.
  - The replay data overlaps the 50B's own training sources.
  - Tuning budget: the peak LR is selected once, in the pilot with 20% replay, and then used for every arm, including the 0% control. All arms therefore share one tuning budget instead of each arm being tuned separately. This is a deliberate simplification: the LR is fixed before the final runs and is not a setting given to one arm only. It is reported as a limitation.
  - The instruction-style Evalita-LLM tasks may score near chance for a 146.5M base model, before and after adaptation. If so, this is reported as a result; the grammatical and completion tasks (MultiBLiMP, Global PIQA, translated set) are expected to be more informative. Global PIQA has only 100 items.
  - The licence of `evalitahf/word_in_context` is not stated on its dataset card; it will be checked before the report. The other benchmark datasets are CC BY, CC BY-SA, CC BY-NC or CC BY-NC-SA, which allow academic use.
  - The smoke test and the pilot used the corpus before decontamination (`data_it_v2`). They only chose settings. The decontaminated corpus differs from v2 by 2,341 of 2.61 million train documents, 4 of 4,099 dev documents and 8 of 4,134 test documents, all replaced. Italian dev values measured before the re-preparation, including the 50B's 2.2154 bpb, are measured again on the new dev split, and only the new values are compared. The 50B was measured again on 9 December (`eval_50b_dev_v3`): 2.2155 bpb, CE 4.2211. The same run reproduced the old value exactly on the old dev split, so the difference comes from the data alone.
  - Cost depends on rental prices and availability.
  - Deadline: the project is due on 29 December 2026. The submission channel and the storage for large files (the final checkpoints and, for Track F, the Italian corpus; docs/DELIVERABLES.md) are not yet known (11 December 2026).

## Changes to the plan

The proposal was first filled on 5 December 2026. Later changes, with their reasons:

- 5 December: replay is mixed per sequence (80 sequences of 2,048 tokens per update, for example 64 Italian, 8 L2, 4 QA and 4 style at 20%) instead of the starter's per-micro-batch source choice. This way the T4 and the RTX 3090 read identical data whatever the micro-batch. The warmup count was corrected to 62 updates, as `train.py` rounds up.
- 6 December: after the smoke test, the T4 uses micro-batch 5 and a pilot run takes about 75 minutes.
- 6 December: the pilot no longer includes the 0% against 20% comparison, because no decision depends on it and A and B measure it at full scale. It adds the quick-evaluation trend, the full-dev measurement before and after the decay, the English benchmarks, and keeps the final models. It now costs about 5 instead of 6 GPU-hours.
- 6 December: English validation CE for the report is measured with the course evaluator `scripts/evaluate_loss.py` on the RTX 3090. Reserved GPU memory is logged next to allocated memory (docs/PROTOCOL.md).
- 6 December: the code history was rebuilt as a local git repository, and every run has a record card (see the ledger note). No experimental setting changed.
- 7 December: pilot outcome and the English guard. The rule selected lr_scale 1×, and the group confirmed it. Full-dev Italian bpb at the end of the decay was 1.366 (1×), 1.411 (½×) and 1.490 (¼×), against 2.215 for the 50B; English CE was 3.186, 2.996 and 2.900, against 2.796.
  - The English bound of 3.5 was a guard against a degenerate run, not a limit on forgetting. It was a round value chosen before the pilot (the 50B's 2.80 plus about 25%), not derived from data. For reference, the 50B's own training reached 3.5 after about 0.57B of its 50B tokens.
  - The guard never triggered: the highest English CE was 3.25 (1×, update 150), and it fell to 3.19 during the decay. The outcome is the same for any bound above 3.19. A bound at the course's 3B baseline (3.008) would have selected ½×.
  - We did not use a tighter bound, because limiting forgetting is what the replay arms measure. As already stated under the stopping conditions, the guard applies to the pilot only, so it is not used in the RTX 3090 runs.
  - Record: `kaggle/runs/pilot_lr_v1/RUN.md`.
- 7 December: the Italian benchmark list is fixed (see "Final evaluation"), before any Italian benchmark result was seen. The course asks for a fixed set of suitable Italian tasks, not all of ItaEval or Evalita-LLM (docs/TRACKS.md, docs/READING.md). We keep:
  - the six multiple-choice Evalita-LLM tasks, the collection named by the course;
  - two native tasks that need no instruction (MultiBLiMP, Global PIQA), because docs/READING.md asks whether prompts suit a base model;
  - three translated tasks as a secondary set.
  - We do not use ItaEval's own fork of `lm_eval`, which is aligned with an older harness version, so all evaluations stay on the course's pinned harness.
- 7 December: the representative errors come from MultiBLiMP, with a selection rule fixed in advance (error counts per phenomenon, plus two random pairs per phenomenon with seed 1337). We considered generation samples from fixed Italian prompts and decided against them: they do not change any measurement or decision, and MultiBLiMP already provides the failure cases.
- 7 December: benchmark decontamination by removal, decided before any check was run. The course asks to avoid duplicates across training, validation and benchmarks, and to keep benchmark documents, including transformed copies, out of the training set before training (docs/PROTOCOL.md, AGENTS.md, docs/TRACKS.md). We therefore remove every matching document, instead of only reporting the overlap or removing it above a threshold. A threshold would have been an arbitrary number, like the pilot's English bound. Dev and test are checked as well. Because the train split is sized exactly for arm A, the corpus is re-prepared with an exclusion list instead of being cut. This happens before the RTX 3090 runs, so no final run is affected.
- 7 December: the removals of the decontamination rule were measured on a sample before the re-preparation (record `decon_count_v1`). Most come from a few short, common phrases, but the total is small (about 0.09% of train documents, which are replaced). The group kept the declared rule. A minimum item length of 5 words would have left only the 25 real overlaps of the sample, but it would have been a threshold chosen after seeing the data. Cutting tweets at their anonymization placeholders was rejected because it creates one-word items that match almost every document.
- 7 December: for MultiBLiMP, decontamination checks the original treebank sentence stored in the dataset's `metadata` field, instead of recomposing the split contractions with fixed rules. The original is exact, while rules would miss forms such as "colle mani" or "raccontami". The benchmark list and the matching rule are unchanged.
- 9 December: the corpus was re-prepared with the declared rule (record `data_it_v3`), and the group adopted it in place of `data_it_v2`. The train size is unchanged (3,000,000,001 tokens); the hashes under "Data sources" are now those of v3. The pilot's choice of LR is kept: it was made on v2, which differs by about 0.09% of the train documents.
- 9 December: the 50B was measured again on the new dev split (record `eval_50b_dev_v3`, Kaggle T4, same settings as `eval_before_v1`). The result is 2.2155 bits per byte and CE 4.2211, against 2.2154 and 4.2211 on the old dev; English CE is unchanged at 2.7964. A control on the old dev in the same run gave exactly the `eval_before_v1` values. The new values are the starting point for every Italian dev comparison.
- 9 December: the Italian benchmark evaluator was specified before any Italian benchmark result was seen (see "Italian benchmark evaluator" under Final evaluation):
  - a new script that leaves `scripts/evaluate.py` unchanged;
  - per-question records for every task;
  - the official metric of each task, with the main metric fixed now following the course's English choices;
  - our own standard errors and chance levels;
  - a check of the dataset contents;
  - tests before any GPU use;
  - a first check run on a Kaggle T4 with the 50B and the three pilot models, on which no decision depends.
- 10 December: the first two attempts of the Kaggle check run stopped before any model was scored, for differences between the Mac and Kaggle:
  - `bench_it_check_v1`: a test read `templates/PROPOSAL.md`, which is not uploaded to Kaggle. That comparison now runs only where the file exists.
  - `bench_it_check_v2`: Kaggle's pandas (2.3.3, against 3.1.2 on the Mac) read 16 values of an unused MultiBLiMP column with a different last digit, so the fingerprint differed although the questions were identical. The fingerprint now rounds decimals to 12 significant digits, and MultiBLiMP's value was pinned again; the other 40 did not change.
  - Since then the checks also run in a copy of Kaggle's environment on the Mac (see "Checks before any GPU use"). The list, the metrics and the plan are unchanged.
- 10 December: the RTX 3090 is rented on Vast.ai, chosen by the group, instead of "Vast.ai or Runpod". Before renting, the course installer's environment was rebuilt on the Mac and every check that needs no GPU was run there (`env_3090_mac_check_v1`).
- 11 December: after re-reading the course documents, English results are labelled development-set results (the frozen validation is public and no separate English test set is expected), and the project deadline (29 December 2026) is recorded. Two omissions in "Our changes" were corrected. The tokenizer statistics the track asks for (tokens per character and byte, corpus coverage, document lengths) were measured on `data_it_v3` and recorded (`tokenizer_stats_v1`). The launcher for the RTX 3090 was written and tested before renting (see "Our changes"); the commands on the instance are run over ssh from the Mac, so the instance holds no credentials. An audit of the work so far found that the measurements made before choosing the Italian corpus (2 December) and the English bytes-per-token figure (5 December) had no record. Both are now recorded in `source_choice_v1`, and the 2 December measurements were re-run with identical results. The English figure is corrected from about 4.66 to 4.67 bytes/token; the earlier value also divided by the BOS positions. The same audit corrected the dev token count of v3 (5,000,022, not v2's 5,000,541) and added the deployed parameter count. The RTX 3090 will be installed with the package versions tested on the Mac (`vast/constraints_3090.txt`). Without them, it would have taken older versions of three torch dependencies from the PyTorch index and the newest version of every other package (`constraints_mac_check_v1`). The procedure for the RTX 3090 sessions was written (`vast/PROCEDURE.md`). It plans one instance per session, destroyed after its results are copied to the Mac and verified: (1) setup, smoke run and the 50B evaluation; (2) A; (3) B; (4) C1, C2, D and the final test. For the last session `mac_sync.py` can now send saved runs and evaluations back to a new instance, checked by sha256. No experimental setting changed.
- 11 December, before any RTX 3090 run: the plan was reduced for time and cost. The group needs the results early enough to prepare the presentation before the deadline (29 December), and the full plan (about 46–52 GPU-hours in four rented sessions) was too long and too expensive.
  - A and B now end at 1B tokens (6,103 updates, 999,915,520 tokens) instead of 3B, with branch endpoints at 0.25B and 0.5B instead of 0.5, 1 and 2B. The stable-phase checkpoints are at 0.2 / 0.4 / 0.8B.
  - The ablations C1, C2 and D are dropped.
  - Unchanged: the comparison of A and B, the hypothesis and its thresholds (now evaluated at 1B), the peak LR (1×) and the shape of the schedule, the data and their order, the evaluations and the final test.
  - The course leaves the adaptation budget to the team and lists English replay as optional (docs/TRACKS.md). Every item of the track's minimum evidence is still produced.
  - Options considered: 2B with branches at 0.5 and 1B (about 21–24 GPU-hours), and 1B without branches (about 11–12). The branches were kept because they cost about 15% more and show how the Italian gain and the English loss evolve.
  - The estimate is now about 13–15 GPU-hours on one instance, with a stop after the smoke run for the group to confirm the measured speed (`vast/PROCEDURE.md`).
  - Stated as limitations: nothing is measured beyond 1B, and only one replay share and one English composition are tested.
- 11 December: the RTX 3090 budget was declared (see "GPU model/allocation"): 10 $ of prepaid credit, maximum spend 9 $.

## Experiment ledger

Each row names its record folder in the Track F working repository: `kaggle/runs/<record>/RUN.md` holds the purpose, the code version (git tag), the exact commands with exit codes and durations, the inputs with their hashes, the result and the decision. `notebook_source.py` in the same folder holds the exact notebook code that ran. All rows so far are development runs (Kaggle T4 or CPU).

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| source choice (Mac CPU), `source_choice_v1` | Clean mC4 IT against FineWeb2 `ita_Latn` with the frozen tokenizer, before choosing the corpus; English validation bytes/token | — | measurement only | CPU (Mac, minutes) | Done (2 Dec 2026; recorded and re-run identically 11 Dec): 2.76 / 2.75 bytes/token, 2.38 / 2.37 tokens/word; English 4.67 bytes/token | FineWeb2 chosen (group, 2 Dec) |
| setup (Kaggle T4), `setup_v1` | Environment check, 50B English validation CE | — | eval only | 0.02 T4 | Done: 51/51 tests; CE fp16 2.79636 / fp32 2.79629 | Use T4 with fp16 + sdpa for development |
| data_it v1 (Kaggle CPU), `data_it_v1_failed` | Italian corpus preparation | 1337 | — | CPU | Failed: a `tests` package on Kaggle shadowed the repo tests | Discover tests by path |
| data_it v2 (Kaggle CPU), `data_it_v2` | Italian corpus preparation | 1337 | 3.0B / 5.0M / 5.0M | 1.92 CPU | Done: hashes verified; dev/test identical to the Mac trial | Corpus frozen |
| eval_before (Kaggle T4), `eval_before_v1` | 50B before adaptation: Italian dev + English validation | — | eval only | 0.26 T4 | Done: Italian CE 4.2211 / 2.2154 bpb; English CE 2.7964 | Starting point recorded |
| bench_before v1–v2 (Kaggle T4), `bench_before_v1`, `bench_before_v2` | 4 English benchmarks on the 50B | — | eval only | 0.04 T4 | Stopped by tests: v1 test assumed no GPU; v2 Kaggle served stale code | Fix test; check code hashes in the notebook |
| bench_before v3 (Kaggle T4), `bench_before_v3` | 4 English benchmarks on the 50B | — | eval only | 0.12 T4 | Done: within 0.0033 of the 3090 reference | T4 trusted for development |
| smoke test (Kaggle T4), `smoke_adapt_v1` | Adaptation script runs end-to-end | 1337 | 3.9M (+ resume and branch) | 0.4 T4 | Done: micro-batch 5 at 13.5 GiB allocated; ~6,700 tok/s; no fp16 skips; resume and branch as planned | Pilot with micro-batch 5 (~75 min per run) |
| pilot (Kaggle T4), `pilot_lr_v1` | Peak LR: 1, ½, ¼ × the 50B peak, 20% replay; trend every 25 updates, full dev before and after the decay, English benchmarks | 1337 | ~30M each | 5.3 T4 | Done (6 Dec 2026, 00:17–05:37 UTC; code `run/pilot_lr_v1`): all three complete, no fp16 skips; full-dev Italian bpb 1.366 / 1.411 / 1.490 and English CE 3.186 / 2.996 / 2.900 (50B: 2.215 / 2.796); peak 14.04 GiB reserved of 14.56 | 1× confirmed by the group (7 Dec); next: Italian benchmarks, then A and B on the RTX 3090 |
| decon count (Mac CPU), `decon_count_v1` | Benchmark texts collected; documents the decontamination rule would remove, on the held-out source and a 200,000-document train sample | 1337 | sample | CPU (Mac, ~5 min) | Done (7 Dec 2026): 19,525 items; removes 33 / 41,029 held-out and 172 / 200,000 train documents (0.09%), 147 of them from four short common phrases, 25 real overlaps | Rule kept unchanged (group); next: re-prepare the corpus with the exclusion list (data_it_v3) |
| data_it v3 (Kaggle CPU), `data_it_v3` | Italian corpus re-prepared with benchmark decontamination (`--benchmark-texts`) | 1337 | 3.0B / 5.0M / 5.0M | 2.98 CPU | Done (7 Dec 2026, 17:38–20:37 UTC; code `run/data_it_v3`): 2,355 documents removed (train 2,348, dev 4, test 3); all comparisons with v2 passed; hashes verified | Adopted by the group (9 Dec); next: re-measure the 50B on the new dev |
| eval_before v3 (Kaggle T4), `eval_50b_dev_v3` | 50B on the decontaminated Italian dev (fp16, fp32) and English validation; dev v2 fp16 as a control | — | eval only | 0.35 T4 | Done (9 Dec 2026, 21:47–22:08 UTC; code `run/eval_50b_dev_v3` = `kaggle-code-v7`): Italian CE 4.2211 / 2.2155 bpb (fp32 2.2155); English CE 2.7964; control on dev v2 identical to `eval_before_v1` | New starting point; next: Italian benchmark evaluator |
| bench_it Mac check (Mac CPU), `bench_it_mac_check_v1` | Italian benchmark evaluator on the real datasets: fingerprints of the 41 tasks; one pilot model, 20 questions per task | — | eval only | CPU (Mac, ~4 min) | Done (9 Dec 2026): all 41 tasks load with the expected question counts; fingerprints pinned (`be94a9e`), identical from a fresh download and from the 7 December cache; quick check ran end to end, scores not used | Kaggle T4 check run |
| bench_it check v1 (Kaggle T4), `bench_it_check_v1` | Italian benchmark evaluator on the 50B and the three pilot models | — | eval only | 0.1 T4 | Failed (9 Dec 2026, 23:31–23:37 UTC; code `run/bench_it_check_v1` = `kaggle-code-v8`): stopped by the evaluator's tests, before any model ran; one test read `templates/PROPOSAL.md`, which is not uploaded to Kaggle (personal data) | Test fixed and checked on the Mac on a copy made like the Kaggle upload (10 Dec); relaunch as v2 |
| bench_it check v2 (Kaggle T4), `bench_it_check_v2` | Italian benchmark evaluator on the 50B and the three pilot models | — | eval only | 0.15 T4 | Failed (10 Dec 2026, 00:15–00:23 UTC; code `run/bench_it_check_v2` = `kaggle-code-v9`): tests passed; the dataset check stopped the quick run because Kaggle's pandas 2.3.3 read 16 values of an unused MultiBLiMP column differently from the Mac's pandas 3.1.2 | Fingerprint rounds decimals; checks repeated in a copy of Kaggle's environment on the Mac; relaunch as v3 |
| bench_it check v3 (Kaggle T4), `bench_it_check_v3` | Italian benchmark evaluator on the 50B and the three pilot models; time per model; which tasks stay at chance | — | eval only | 1.8 T4 | Done (10 Dec 2026, 00:52–02:38 UTC; code `run/bench_it_check_v3` = `kaggle-code-v10`): all four models complete, about 24 min each (13.5 scoring); MultiBLiMP 50B 0.563, pilots 1× 0.806 / ½× 0.774 / ¼× 0.730; HellaSwag-it about 0.29 (chance 0.25); Evalita (mean over prompts), Global PIQA, XCOPA and ARC-it at or near chance; development values (T4, fp16) | None depends on it, as planned; next, the RTX 3090 runs |
| 3090 environment Mac check (Mac CPU), `env_3090_mac_check_v1` | The RTX 3090 software environment of the course installer (Python 3.12, torch 2.8.0) rebuilt on the Mac; every check that runs without a GPU, compared with the Kaggle-like environment | — | eval only | CPU (Mac, ~0.4 h) | Done (10 Dec 2026): 96 tests pass; 41 fingerprints, quick run on the 50B, dry run on all questions, Italian and English losses identical to the Kaggle-like environment (English CE 2.796270, CPU fp32); pilot checkpoints saved with Python 3.13 do not open on 3.12; only some packages are pinned by the installer | Before the RTX 3090: launcher that records the run, pinned package versions, paths saved as text in checkpoints, Vast.ai procedure, short first run |
| tokenizer statistics (Mac CPU), `tokenizer_stats_v1` | Tokens per character/byte, corpus coverage and document lengths of `data_it_v3`, as the track asks | — | measurement only | CPU (Mac, seconds) | Done (11 Dec 2026): 0.369 tokens/character, 0.363 tokens/byte on all splits; about 1.1% of FineWeb2 `ita_Latn` documents, from 1 of 85 files; median document 689 tokens, 12% longer than 2,048 | No setting changes; numbers used in the report |
| package versions (Mac CPU), `constraints_mac_check_v1` | The tested package versions as a constraints file for the RTX 3090 installation | — | none | CPU (Mac, 10 min) | Done (11 Dec 2026): Mac environment rebuilt with the file is identical (84 packages; tests and fingerprints the same); all versions resolve for Linux, with PyPI added for three torch dependencies | Use the file for the 3090 installation |
| A — control (RTX 3090) | 0% replay | 1337 | 1.0B, with branches at 0.25 / 0.5B | ~5–5.5 | Planned (reduced from 3B on 11 Dec 2026) | — |
| B — candidate (RTX 3090) | 20% replay (50/25/25) | 1337 | 1.0B, with branches at 0.25 / 0.5B | ~5–5.5 | Planned (reduced from 3B on 11 Dec 2026) | — |
| C1 / C2 — ablation (RTX 3090) | 10% / 40% replay | 1337 | 1.0B | — | Dropped (11 Dec 2026, time and cost; never run) | — |
| D — ablation (RTX 3090) | 20% replay, L2 only | 1337 | 1.0B | — | Dropped (11 Dec 2026, time and cost; never run) | — |
