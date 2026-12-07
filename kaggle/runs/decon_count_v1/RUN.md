# decon_count_v1: benchmark texts collected and decontamination removals measured

- **Status:** Done
- **Purpose:** before re-preparing the Italian corpus, measure how many documents the declared decontamination rule removes, and whether very short benchmark items or tweet placeholders call for a change. See `templates/PROPOSAL.md`, Final evaluation, "Decontamination", and Changes to the plan, 7 December.
- **Authorised:** 7 December 2026, group (Francesco Puliti): "sì, lancia il raccoglitore" and then "prima conta quanti documenti verrebbero tolti".
- **When (UTC):** 2026-12-07. Collector finished 17:16:46; measurement finished 17:24:54, about 4 minutes (19 s held-out source, 209 s train sample, plus remote reads).
- **Where:** the Mac (Apple Silicon arm64, macOS 27.2.1), CPU only. Python 3.12.16, numpy 2.5.5, pyarrow 26.0.1, datasets 5.0.1, huggingface_hub 1.33.0. No GPU, no Kaggle.
- **Code:**
  - The collector `miniple-challenge/scripts/collect_benchmark_texts.py` and the matching (`BenchmarkSet` in `miniple-challenge/prepare_italian_data.py`) ran from commit `4b88d40`. Commit `ec79153` touches only PROPOSAL.md, and the working tree was clean.
  - The measurement script was written for this check and is stored here unchanged: `count_benchmark_matches.py`, sha256 `98e8e8825437a60f68335fec5192bac52075027e936f1a740c022617727d3f5f`. It imports `prepare_italian_data` and applies the same rule that the re-preparation will apply.
  - The git tag `run/decon_count_v1` marks the commit that adds this folder.
- **Inputs:**
  - The benchmark texts `miniple-challenge/data/benchmark_texts/benchmark_texts_v1.jsonl`: 19,525 items, 9.4 MB, sha256 `72b13a566eda772523a82f150280ac05b705d80b2bc50e20e5727a3ddecf180e`. The file is kept out of git; the collector rebuilds it from the pinned dataset revisions.
  - FineWeb2 `ita_Latn` at revision `af9c13333eb981300149d5ca60a8e9d659b276b9`, read remotely with the LFS sha256 check of `HubSource`:
    - the whole held-out source `data/ita_Latn/test/000_00000.parquet` (41,029 documents);
    - 100 random row groups from each of the two train files, drawn with `numpy default_rng(1337)` (200,000 documents, about 3% of the 6.67 million). The list of row groups is in `count_v1.json`, key `train_row_groups`.
- **Settings:** n = 13. An item of at least 13 words matches a document that shares one 13-word sequence with it; a shorter item matches when its whole word sequence occurs. Two variants were measured:
  - A: the items as collected;
  - B: the tweets of Evalita SA and HS and of MultiBLiMP cut at the anonymization placeholders (`mention_N`, `person_N`, `url`, `user`, `hashtag`).

  For both variants, the effect of a minimum item length (1 to 13 words) was computed.
- **Ledger row:** `templates/PROPOSAL.md`, "decon count (Mac CPU)".

## Commands

| Step | Command (from `miniple-challenge/`) | Exit | Duration |
|---|---|---:|---|
| 1 | `python scripts/collect_benchmark_texts.py --out data/benchmark_texts/benchmark_texts_v1.jsonl` (output: `collect_benchmark_texts.log`) | 0 | about 1 min |
| 2 | `python count_benchmark_matches.py data/benchmark_texts/benchmark_texts_v1.jsonl count_v1.json --row-groups 100` | 0 | about 4 min |

Before step 2, a trial with `--row-groups 2` (4,000 train documents) gave the same held-out figures. Its output was overwritten and is not kept.

## Result

These are development measurements on a sample. They estimate the effect of the rule; they do not prepare data.

**Benchmark items** (`collect_benchmark_texts.log`)
- There are 19,525 items in all. 1,686 are shorter than 13 words and 56 are shorter than 5 words, for example "buona scuola", "ovviamente siamo noi" and "non so cosa fare".
- In 2,227 of the 2,999 MultiBLiMP sentences, the original treebank sentence differs from `sen`.

**Documents removed, variant A** (the declared rule)

| Source | Documents | Removed | Share |
|---|---:|---:|---:|
| Held-out source (dev/test candidates) | 41,029 | 33 | 0.080% |
| Train sample | 200,000 | 172 | 0.086% |

In the train sample:
- 147 of the 172 come from four short, common phrases: "buona scuola" (116, mostly articles on the 2015 school reform), "non so cosa fare" (21), "ci siamo passati tutti" (8), and two others with one each.
- 25 come from items of 13 words or more. These are real overlaps with public texts: the Universal Declaration of Human Rights, articles of the Italian Constitution and Civil Code, laws, FAQ pages of Acquedotto Pugliese, and a Gospel verse.
- Scaled to the about 2.65 million documents that the train split reads, this is about 2,300 documents removed. About 330 of them come from long items.

**A minimum length would change the removals as follows** (variant A, train sample)

| Short items checked if at least … words | 1 (declared) | 3 | 4 | 5 | 6–13 |
|---|---:|---:|---:|---:|---:|
| Documents removed | 172 | 56 | 55 | 25 | 25 |

**Variant B** (tweets cut at placeholders) is unusable as it stands. One-word pieces such as "di" or "e" match 99.99% of documents. With a 5-word minimum it adds 6 documents to variant A's 25. Variant A already finds tweet passages of 13 or more words between placeholders.

## Decision

The group decided on 7 December 2026 to keep the declared rule unchanged: no minimum length and no splitting at placeholders. The reasons:
- the measured cost is small (about 0.09% of train documents, which are replaced, so the size is unchanged);
- a threshold chosen now would be set after seeing the data.

The report states that most removals are chance matches of a few short, common phrases, and gives these numbers. This is recorded in `templates/PROPOSAL.md` (Decontamination, Changes to the plan, ledger) and in the progress diary.

## Files in this folder

- `RUN.md`: this card.
- `count_benchmark_matches.py`: the measurement script, exactly as run.
- `count_v1.json`: the full result. It holds, per split and variant:
  - removals per benchmark;
  - removals per minimum length;
  - the 25 items that remove most documents;
  - the train row groups read;
  - example document ids and URLs.
- `collect_benchmark_texts.log`: the collector output, with the per-benchmark length statistics and the MultiBLiMP examples.
