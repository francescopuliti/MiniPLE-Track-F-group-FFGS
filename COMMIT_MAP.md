# Public copy: what changed and commit map

This public repository is a copy of our working repository, rewritten once with git-filter-repo on 28 December 2026
to leave out personal data. Every commit date and the order of the 64 commits and 25 tags are unchanged; the hashes
changed. What was edited, in every version where it appears:

- `miniple-challenge/templates/PROPOSAL.md`: the student IDs in the author line.
- `vast/mac_sync.py` and `vast/test_mac_sync.py`: the hashes of the student IDs and of the e-mail name in
  `FORBIDDEN_SHA256` (the hash of a short number can be reversed by trying all numbers); the test counts 2 entries.
- Commit, tag and author e-mail: replaced with the GitHub no-reply address.
- Wording of the procedure and session notes (`vast/PROCEDURE.md`, `vast/records/*/RUN.md`, `README.md`,
  `avanzamento/genera_avanzamento.py`, `kaggle/runs/source_choice_v1/*.md`) and of a few commit and tag messages.
- Local temporary paths in run logs and summaries (`kaggle/runs/*`, also inside `.gz` files): replaced with `/tmp/work`.

Consequence: the sha256 recorded for `vast/PROCEDURE.md`, `vast/mac_sync.py` and `vast/test_mac_sync.py` in
`vast/records/*/runs/*/code_sha256.json` and `sessions/*/{code_sha256,preflight}.json`, and for `PROPOSAL.md` in
`miniple-challenge/source_manifest.json` and `baselines/3b/source_manifest.json`, refer to the original files.
The code that trained and evaluated the models (`adapt_italian.py`, the evaluation scripts, `vast/run_3090.py`, the
Kaggle notebooks) is unchanged, so its recorded sha256 still match. Run records (`CODE_VERSION.txt`, `RUN.md`)
cite the original commit hashes: find them in the first column below.

| Original | Public | Tags | Date | Subject |
|---|---|---|---|---|
| `c010289cea` | `15545fd4bc` | upstream-99aa2da | 2026-11-23 | Course repository spindro/miniple-challenge at 99aa2da (unmodified) |
| `63e660d756` | `f287fd7df2` | kaggle-code-v1 | 2026-12-06 | Kaggle code v1: Italian corpus preparation (FineWeb2 ita_Latn) |
| `9958e660c1` | `905b0b2d77` | kaggle-code-v2 | 2026-12-06 | Kaggle code v2: Italian dev loss and bits-per-byte evaluation |
| `356ac07784` | `d1267bb041` | kaggle-code-v3 | 2026-12-06 | Kaggle code v3: --attn/--dtype options for scripts/evaluate.py |
| `bf2343ef45` | `74811a211f` | kaggle-code-v4 | 2026-12-06 | Kaggle code v4: evaluate.py test works with and without a GPU |
| `73983dbf14` | `a59c3921e9` | kaggle-code-v5 | 2026-12-06 | Kaggle code v5: adaptation script adapt_italian.py |
| `06beea2ea0` | `aca2b1e83a` |  | 2026-12-06 | Track F records up to 6 Dec 2026: notebooks, run records, diary, traceability |
| `d94961ea82` | `646de4f10d` |  | 2026-12-06 | PROPOSAL: record folders in the ledger, code versions, pinned references, tuning-budget disclosure |
| `3f2182d6cb` | `cacec033d5` |  | 2026-12-06 | Diary: traceability work of 6 Dec (git history, run cards, where to find code versions) |
| `524013d634` | `1630c1964f` |  | 2026-12-06 | adapt_italian.py: log peak reserved GPU memory next to peak allocated |
| `0cca42284d` | `ec173dd51b` |  | 2026-12-06 | PROPOSAL: pilot as decided on 6 Dec, English evaluator, changes-to-the-plan section |
| `9527e41446` | `d340245954` |  | 2026-12-06 | Diary: instructor confirmation (T4 for development, finals on 3090), memory margin, 10 tests |
| `d1a869d3f2` | `7ecec23e01` |  | 2026-12-06 | Pilot notebook kaggle/pilot_lr (written, not launched) |
| `676feeb73d` | `765195e470` | kaggle-code-v6 run/pilot_lr_v1 | 2026-12-06 | PROPOSAL: team names and student IDs; keep PROPOSAL.md off Kaggle (personal data) |
| `71956478b3` | `f2623c385c` |  | 2026-12-06 | Pilot launched: run record pilot_lr_v1 (notebook source, checks), ledger and diary |
| `55de54c2e6` | `8d961eaa09` |  | 2026-12-07 | Pilot results recorded; group confirms peak LR 1x |
| `806ba9f464` | `949c8a5f5a` |  | 2026-12-07 | Italian benchmark list fixed (step 5, group decision of 7 December) |
| `57d8454339` | `26a41cedfb` |  | 2026-12-07 | Representative errors from MultiBLiMP; no generation samples (group decision) |
| `8a88cb674e` | `8e5747f485` |  | 2026-12-07 | Benchmark decontamination by removal, with dev/test (group decision) |
| `4b88d40f24` | `30fbf0fd90` |  | 2026-12-07 | Benchmark decontamination code (step 5): collector and --benchmark-texts |
| `ec79153c49` | `05bb980c7a` |  | 2026-12-07 | PROPOSAL: MultiBLiMP decontamination uses the original treebank sentence |
| `bc217a34ec` | `e6f42ef7c1` | run/decon_count_v1 | 2026-12-07 | Decontamination removals measured (decon_count_v1); rule kept unchanged |
| `e44205099e` | `26aaff66c0` | kaggle-code-v7 | 2026-12-07 | Notebook data_it_v3 (not launched) and held-out exclusion order fix |
| `d848e19482` | `5f9cec5917` | run/data_it_v3 | 2026-12-07 | Run card data_it_v3 (launching on Kaggle CPU, code kaggle-code-v7) |
| `f9ad9e5ff7` | `49efcfbf58` |  | 2026-12-09 | data_it_v3 recorded and adopted: run outputs, PROPOSAL hashes, diary |
| `0aa0173bdb` | `e70fea7c0f` | run/eval_50b_dev_v3 | 2026-12-09 | Notebook and run card eval_50b_dev_v3 (50B on the decontaminated dev, Kaggle T4) |
| `373a59e992` | `7576393a9c` |  | 2026-12-09 | eval_50b_dev_v3 recorded: 50B on the decontaminated dev = 2.2155 bpb |
| `9f84151885` | `a788ad6368` |  | 2026-12-09 | Italian benchmark evaluator specified (6 decisions, 9 Dec), before any result |
| `b22fb90586` | `c81189b565` |  | 2026-12-10 | Italian benchmark evaluator: scripts/evaluate_it_benchmarks.py + tests |
| `be94a9edd4` | `0aba0385d0` |  | 2026-12-10 | Pin the 41 dataset fingerprints of the Italian benchmark evaluator |
| `60bb54f696` | `b3afc8412a` | run/bench_it_mac_check_v1 | 2026-12-10 | Run record bench_it_mac_check_v1: fingerprints pinned, quick real check |
| `e9fdf78a7a` | `78a8cb4230` | kaggle-code-v8 | 2026-12-10 | Notebook bench_it_check (Italian benchmarks on 50B + 3 pilot models, Kaggle T4) |
| `1f62708c00` | `bf6785de66` | run/bench_it_check_v1 | 2026-12-10 | Run card bench_it_check_v1 (launching on Kaggle T4, code kaggle-code-v8) |
| `88a043c86c` | `9dd8cdbbe2` |  | 2026-12-10 | Run record bench_it_check_v1: Failed (test read PROPOSAL.md, not on Kaggle); test fixed |
| `69322ec7b7` | `fa3e2044ad` | kaggle-code-v9 | 2026-12-10 | Notebook bench_it_check: expect the fixed evaluator test (sha256 4bffe524) for v2 |
| `4c485c6fdd` | `75d9992a99` | run/bench_it_check_v2 | 2026-12-10 | Run card bench_it_check_v2 (launching on Kaggle T4, code kaggle-code-v9) |
| `ed06977ca6` | `02ec120afd` | kaggle-code-v10 | 2026-12-10 | Fingerprint rounds decimals (bench_it_check_v2 failed on pandas 2 vs 3); run record v2 Failed |
| `c5f6495fbe` | `3976cd2d43` | run/bench_it_check_v3 | 2026-12-10 | Run card bench_it_check_v3 (launching on Kaggle T4, code kaggle-code-v10) |
| `2b585a6ed4` | `653a06822c` |  | 2026-12-10 | Run record bench_it_check_v3: Completed (50B + 3 pilot models, Kaggle T4, 1 h 46 min) |
| `b36800e9e4` | `6ef5fa680b` | run/env_3090_mac_check_v1 | 2026-12-10 | Run record env_3090_mac_check_v1: RTX 3090 environment rebuilt on the Mac |
| `821a14b46c` | `bea32d2e7e` |  | 2026-12-11 | adapt_italian.py saves paths as text in checkpoints; RTX 3090 on Vast.ai |
| `bf44757900` | `aeeed321fc` | run/tokenizer_stats_v1 | 2026-12-11 | Run record tokenizer_stats_v1: tokenizer and corpus statistics; PROPOSAL re-read against course docs |
| `ad05fecd7a` | `e9112a99df` |  | 2026-12-11 | Launcher for the RTX 3090 (vast/run_3090.py) and Mac sync tool (vast/mac_sync.py), with tests |
| `4df0e422aa` | `cc1f85a2b3` | run/source_choice_v1 | 2026-12-11 | Run record source_choice_v1 and audit fixes |
| `98fce4209e` | `c40fbe29ee` | run/constraints_mac_check_v1 | 2026-12-11 | Tested package versions for the RTX 3090 (vast/constraints_3090.txt), record constraints_mac_check_v1 |
| `f45e5d12bd` | `2df23ac780` |  | 2026-12-11 | Procedure for the RTX 3090 sessions (vast/PROCEDURE.md); mac_sync restores runs and evaluations |
| `4a71905027` | `24b6ad639e` |  | 2026-12-11 | Procedure: Mac folders for the Italian corpus and the 3090 backups; diary |
| `a97bbe43c0` | `90a1d1f6c8` |  | 2026-12-11 | Procedure: divergence check by the operator; launcher help for --no-compile |
| `0e988273bc` | `ce346f8ec9` |  | 2026-12-11 | Reduced plan (group decision, 11 Dec): A and B to 1B, branches 0.25B/0.5B, no C1/C2/D, one instance |
| `f96351a1ae` | `40eb982494` | vast-code-v1 | 2026-12-11 | RTX 3090 budget approved: 10 $ prepaid Vast.ai credit, maximum spend 9 $ |
| `e853827b9f` | `1750cf267d` |  | 2026-12-12 | RTX 3090 session done: A and B to 1B, final test; record, PROPOSAL ledger, diary |
| `0550bcb9fa` | `6a19226c4b` |  | 2026-12-14 | Plots of the RTX 3090 results for the presentation and the report |
| `dc9aa63316` | `499c5516ae` |  | 2026-12-14 | Italian benchmark chart: native / translated label under each benchmark |
| `44c600f41d` | `ea065859b8` |  | 2026-12-14 | Plots: --slides mode for the presentation (compact figures, no titles or notes) |
| `42b4c3af5d` | `63f58d6c8b` |  | 2026-12-15 | Plots: proper axis titles instead of "lower is better"; "Score" on the Italian benchmarks |
| `8b727cc123` | `46793df6f9` |  | 2026-12-18 | Diary: correct the tokenizer statement (pages 1 and 4) |
| `8438b3680f` | `54e2422583` |  | 2026-12-18 | Diary: 13–18 December (plots, analyses, presentation, ablation decision) |
| `1a8b4b73ff` | `b05d0d72a4` | vast-code-v2 | 2026-12-21 | Ablation C1/C2 (10% / 40% replay, 1B) brought back; upload leaves out vast/records |
| `d958c6bf81` | `8c1b953b66` |  | 2026-12-22 | RTX 3090 session 2 done: ablation C1/C2 at 1B, B re-evaluated identical; record, PROPOSAL ledger, diary |
| `ad4df6a34f` | `89f66ec5d6` |  | 2026-12-28 | Ablation figures 6-8 (report and slide versions) and paired benchmark statistics |
| `264e01c3f1` | `6434619309` |  | 2026-12-28 | README: project summary, results, repository map, reproduction commands, models, licences |
| `28b945f161` | `57f28c8ff1` |  | 2026-12-28 | result.json filled for B, and in the same format for A, C1 and C2 |
| `b10e3b84ca` | `16d3b46649` |  | 2026-12-28 | Diary: 28 December (ablation analysis, analyses, README, result.json, submission decisions) |
| `eb5a2a4055` | `f2ee36cdc6` |  | 2026-12-28 | Plain-English comments and docstrings in our 8 code files; 3 Kaggle tests read pinned code from the run tags |
