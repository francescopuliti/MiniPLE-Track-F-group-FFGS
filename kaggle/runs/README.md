# Run records

One folder per execution, never overwritten. A failed attempt keeps its own folder.
Each folder has:

- `RUN.md`: the record card (purpose, code version, exact commands, inputs, result, decision);
- `notebook_source.py`: the exact notebook code that ran, as downloaded from Kaggle;
- the reports, logs and metrics written by the notebook.

All runs listed here are **development runs** (Kaggle T4, Kaggle CPU or the Mac). Their numbers are never mixed with the final RTX 3090 results.

## How to recover the exact code of a run

The working folder is a local git repository. Each Kaggle code version is a commit tagged `kaggle-code-vN`. Its content is verified to be identical, file by file, to version N of the Kaggle dataset `francescopuliti/miniple-trackf-code`. `upstream-99aa2da` is the unmodified course repository.

```bash
git show kaggle-code-v5 --stat                        # what that version changed
git diff upstream-99aa2da kaggle-code-v5 -- miniple-challenge   # all our changes to the course code at that point
git worktree add /tmp/code_v5 kaggle-code-v5         # a separate checkout of that exact code
```

From the pilot onwards, every launch also gets a tag `run/<folder name>`. The tag marks the commit that holds both the code and the notebook source used.

## Index

| Run | Date (UTC) | Kind | Code | Notebook version | Time | Status | Ledger row |
|---|---|---|---|---|---|---|---|
| [source_choice_v1](source_choice_v1/RUN.md) | 2026-12-02 (recorded 2026-12-11) | Mac CPU | `run/source_choice_v1` (scripts in the folder) | — | minutes | Done (FineWeb2 chosen; same tokenizer efficiency as Clean mC4; English 4.67 bytes/token; re-run identically) | source choice (Mac CPU) |
| [setup_v1](setup_v1/RUN.md) | 2026-12-02 | T4 | `kaggle-code-v1` | setup v1 | 3 min | Done | setup (Kaggle T4) |
| [data_it_v1_failed](data_it_v1_failed/RUN.md) | 2026-12-02 | CPU | `kaggle-code-v1` | data-it v1 | < 2 min | Failed | data_it v1 |
| [data_it_v2](data_it_v2/RUN.md) | 2026-12-02 | CPU | `kaggle-code-v1` | data-it v2 | 1.93 h | Done | data_it v2 |
| [eval_before_v1](eval_before_v1/RUN.md) | 2026-12-02 | T4 | `kaggle-code-v2` | eval-before v1 | 16 min | Done | eval_before |
| [bench_before_v1](bench_before_v1/RUN.md) | 2026-12-02 | T4 | `kaggle-code-v3` | bench-before v1 | < 2 min | Failed | bench_before v1–v2 |
| [bench_before_v2](bench_before_v2/RUN.md) | 2026-12-02 | T4 | `kaggle-code-v3` (stale) | bench-before v2 | < 2 min | Failed | bench_before v1–v2 |
| [bench_before_v3](bench_before_v3/RUN.md) | 2026-12-02 | T4 | `kaggle-code-v4` | bench-before v3 | 7 min | Done | bench_before v3 |
| [smoke_adapt_v1](smoke_adapt_v1/RUN.md) | 2026-12-05 | T4 | `kaggle-code-v5` | smoke-adapt v1 | 23 min | Done | smoke test |
| [pilot_lr_v1](pilot_lr_v1/RUN.md) | 2026-12-06 | T4 | `run/pilot_lr_v1` = `kaggle-code-v6` | pilot-lr v1 | 5.3 h | Done (1× chosen) | pilot |
| [decon_count_v1](decon_count_v1/RUN.md) | 2026-12-07 | Mac CPU | `run/decon_count_v1` (code `4b88d40`) | — | 5 min | Done (rule kept) | decon count (Mac CPU) |
| [data_it_v3](data_it_v3/RUN.md) | 2026-12-07 | CPU | `run/data_it_v3` = `kaggle-code-v7` | data-it-v3 v1 | 2.98 h | Done (2,355 docs excluded; adopted) | data_it v3 (Kaggle CPU) |
| [eval_50b_dev_v3](eval_50b_dev_v3/RUN.md) | 2026-12-09 | T4 | `run/eval_50b_dev_v3` (code `kaggle-code-v7`) | eval-50b-dev-v3 v1 | 21 min | Done (dev v3 2.2155 bpb; control exact) | eval_before v3 (Kaggle T4) |
| [bench_it_mac_check_v1](bench_it_mac_check_v1/RUN.md) | 2026-12-09 | Mac CPU | `run/bench_it_mac_check_v1` (code `be94a9e`) | — | 4 min | Done (41 fingerprints pinned; quick check, scores not used) | bench_it Mac check |
| [bench_it_check_v1](bench_it_check_v1/RUN.md) | 2026-12-09 | T4 | `run/bench_it_check_v1` = `kaggle-code-v8` | bench-it-check v1 | 6 min | Failed (a test read `PROPOSAL.md`, not uploaded to Kaggle) | bench_it check v1 (Kaggle T4) |
| [bench_it_check_v2](bench_it_check_v2/RUN.md) | 2026-12-10 | T4 | `run/bench_it_check_v2` = `kaggle-code-v9` | bench-it-check v2 | 8 min | Failed (MultiBLiMP fingerprint: Kaggle's pandas 2 vs the Mac's pandas 3) | bench_it check v2 (Kaggle T4) |
| [bench_it_check_v3](bench_it_check_v3/RUN.md) | 2026-12-10 | T4 | `run/bench_it_check_v3` = `kaggle-code-v10` | bench-it-check v3 | 1 h 46 min | Completed (4 models; about 24 min each; MultiBLiMP separates the models, most other tasks at chance) | bench_it check v3 (Kaggle T4) |
| [env_3090_mac_check_v1](env_3090_mac_check_v1/RUN.md) | 2026-12-10 | Mac CPU | `run/env_3090_mac_check_v1` (code `2b585a6`) | — | 24 min | Done (3090 installer environment on the Mac: tests, fingerprints, quick and dry runs, losses identical to the Kaggle-like env; pilot checkpoints from Python 3.13 do not open on 3.12) | 3090 environment Mac check |
| [tokenizer_stats_v1](tokenizer_stats_v1/RUN.md) | 2026-12-10 | Mac CPU | `run/tokenizer_stats_v1` (script in the folder) | — | 0.1 s | Done (0.369 tokens/character, 0.363 tokens/byte; 1.1% of FineWeb2 `ita_Latn` documents) | tokenizer statistics (Mac CPU) |
| [constraints_mac_check_v1](constraints_mac_check_v1/RUN.md) | 2026-12-11 | Mac CPU | `run/constraints_mac_check_v1` (`vast/constraints_3090.txt`) | — | 10 min | Done (tested versions reproduced; all resolve for Linux with PyPI added for three torch dependencies) | package versions (Mac CPU) |

Times are from the notebook's own start and end. The Kaggle queue is not included.

## Reconstruction note (6 December 2026)

Git was introduced on 6 December 2026, after the runs above. Their history was rebuilt and verified as follows:

- the course repository was cloned at `99aa2da1d9`, and its tree hash matches the first commit;
- all five versions of the Kaggle code dataset were downloaded, committed in order and compared file by file (0 differences);
- every version of every notebook was downloaded from Kaggle and stored as `notebook_source.py`.

The run-to-version mapping comes from the notebooks' sha256 checks (bench_before_v3, smoke_adapt_v1), from the failing test visible in the logs (bench_before_v1/v2), and from which files each run needed and when they first appeared (setup, data_it, eval_before).

New cards start from [RUN_TEMPLATE.md](RUN_TEMPLATE.md).
