# tokenizer_stats_v1: tokenizer and corpus statistics of the Italian corpus

- **Status:** Done
- **Purpose:** docs/TRACKS.md (Track F) asks to "measure Italian tokens per character/byte, corpus coverage, and document lengths", and docs/DELIVERABLES.md says F includes "tokenizer statistics". This run collects those numbers for the corpus we train on (`data_it_v3`) in one place, with the script that computes them. No setting depends on them: the corpus and the tokenizer were already fixed. See `templates/PROPOSAL.md`, "Data sources/revisions, tokenizer", and Changes to the plan, 11 December.
- **Authorised:** 11 December 2026, group (Francesco Puliti): "sì, correggi il PROPOSAL e poi prepara le misure" (measurements in the scratchpad), then "sì, registra le misure e fai il commit".
- **When (UTC):** 2026-12-10 23:23:53 (11 December, 00:23 in Italy); the script runs in about 0.1 s. The same numbers were first computed interactively a few minutes earlier and matched.
- **Where:** the Mac (Apple M5, macOS 27.2.1), CPU only. Python 3.12.16, numpy 2.5.5, tokenizers 0.23.3 (the rebuilt environment `venv312_rebuilt`, see `env_3090_mac_check_v1`). No GPU, no Kaggle.
- **Code:** `measure_tokenizer_stats.py` in this folder, written for this run and stored exactly as run (sha256 `9af55818f20275f8f6e7c3f664cb22046acccd35ac648ce3722acddddd11d960`). It only reads its inputs. The git tag `run/tokenizer_stats_v1` marks the commit that adds this folder.
- **Inputs:**
  - The `data_it_v3` output downloaded from Kaggle (record `data_it_v3`): `metadata.json`, `dev_it_docs.jsonl`, `test_it_docs.jsonl`, `tokenizer.json`, and `dev_it.bin`. The script checks the sha256 of `tokenizer.json` (`78025606…`, the frozen course tokenizer) and of `dev_it.bin` (`2e9ffc74…`, as in `data.sha256`), and writes the sha256 of every input into the result. `train_it.bin` and `test_it.bin` are not on the Mac and are not needed: the train and test statistics were computed by `prepare_italian_data.py` on the full splits when the corpus was prepared, and are stored in `metadata.json` (`tokenizer_stats`).
  - FineWeb2 at the pinned revision `af9c13333eb981300149d5ca60a8e9d659b276b9`, read on 11 December 2026 from the public Hub:
    - the dataset card `README.md` (`https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/raw/af9c13333eb981300149d5ca60a8e9d659b276b9/README.md`, sha256 in the result; the `ita_Latn` row is copied into the result);
    - the file listings of `data/ita_Latn/train` and `data/ita_Latn/test` from the Hub API (`/api/datasets/HuggingFaceFW/fineweb-2/tree/<revision>/data/ita_Latn/{train,test}`), kept here.
- **Settings:** context 2,048 tokens (the model's), and the fixed list of example words in the script.
- **Ledger row:** `templates/PROPOSAL.md`, "tokenizer statistics (Mac CPU)".

## Commands

| Step | Command | Exit | Duration |
|---|---|---:|---|
| 1 | `curl` of the card and of the two Hub file listings above (into the scratchpad; the listings are copied here) | 0 | seconds |
| 2 | `python -I measure_tokenizer_stats.py <data_it_v3 dir> <dev_it.bin> <card README.md> fineweb2_tree_train.json fineweb2_tree_test.json tokenizer_stats_v1.json > measure.log` | 0 | 0.1 s |

## Result

All numbers are from `tokenizer_stats_v1.json`. Tokens are counted without the BOS that starts each document, except where stated.

**Tokens per character, byte and word**

| | train | dev | test |
|---|---:|---:|---:|
| Documents | 2,617,732 | 4,100 | 4,128 |
| Tokens | 2,997,383,723 | 4,995,922 | 4,998,409 |
| Tokens per character | 0.3686 | 0.3684 | 0.3687 |
| Tokens per UTF-8 byte | 0.3633 | 0.3635 | 0.3638 |
| Bytes per token | 2.752 | 2.751 | 2.749 |
| Characters per token | 2.713 | 2.715 | 2.712 |
| Tokens per whitespace word | 2.377 | 2.375 | 2.378 |

The statistics count whole documents (`SplitStats` in `prepare_italian_data.py`). `train_it.bin` stops at exactly 3,000,000,001 tokens and cuts its last document, so the train total here, plus one BOS per document, is 1,454 tokens more than the file holds. The three splits agree to the third digit. For comparison, the PROPOSAL gives about 4.66 bytes per token on the English validation (not measured in this run), so the same amount of text takes about 70% more tokens in Italian. (Note added 11 December: that figure was re-measured with a saved script in `source_choice_v1` as 4.67 bytes per token, BOS excluded; the comparison is unchanged.)

**Document lengths (tokens)**

| | mean | median | 10th pct | 90th pct | 99th pct | max | documents over 2,048 | share of tokens in documents over 2,048 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 1,145 | 689 | 208 | 2,296 | — | 239,612 | 12.1% | — |
| dev | 1,219 | 698 | 209 | 2,542 | 7,901 | 64,223 | 13.8% | 49.3% |
| test | 1,211 | 683 | 209 | 2,502 | 8,229 | 68,877 | 13.7% | 50.0% |

The 99th percentile and the token share use the dev/test indexes, which count the BOS; train has no index on disk, so those two cells are empty. About one document in eight is longer than the 2,048-token context, but these documents hold about half of the tokens: much of the text is seen in windows that do not include the start of its document.

**Coverage of FineWeb2 `ita_Latn`**
- The card lists 238,984,437 documents, 139,116,026,491 words, 739.24 GB of UTF-8 text and 332.47 GB on disk. The 85 train files on the Hub add up to 356,987,031,446 bytes, which is exactly 332.47 GiB, so the card's sizes are most likely in GiB.
- The train split read 2,655,717 documents and kept 2,617,732, that is **1.11% / 1.10% of the documents** of the language. Its 1.26 billion whitespace words are 0.91% of the card's words (the card may count words differently).
- All of it comes from **one of the 85 train files**, `000_00000.parquet` (4.84 GB, sha256 checked against the Hub), of which 2,656 of 3,333 row groups were read in a seeded random order. Whether this file is representative of the other 84 (for example, across Common Crawl dumps) was not checked; this is reported as a limitation.
- Dev and test come from the official held-out file `test/000_00000.parquet` (63.8 MB), the only test file of the language.

**Vocabulary use on the dev split**
- 18,924 of the 32,768 token types occur (57.8%). 111 types cover 50% of the tokens, 1,441 cover 90% and 7,321 cover 99%.
- 21.8% of the tokens are single bytes of the byte-level alphabet (ids 0–255). The most frequent are the word endings and letters `i` (3.7% of all tokens), `o` (3.3%), `a` (2.0%), `e` (1.2%), punctuation, and the two halves of accented letters (`Ã` and `¨`, the UTF-8 bytes of `è`).
- Examples (byte-level BPE shows UTF-8 bytes as Latin-1 symbols): `perché` → `per` `ch` `é`; `città` → `c` `itt` `à`; `più` → `pi` + 2 single bytes; `Però è già così.` → 12 tokens, with `ò`, `è` and `ì` each split into two bytes; `the city is` → 3 tokens.

These numbers support two points already in the PROPOSAL: bits per byte is reported next to CE, and 3B tokens are only about 1.26 billion Italian words.

## Decision

No setting changes. The numbers are recorded in `templates/PROPOSAL.md` (tokenizer line, Italian train line, known risks, Changes to the plan of 11 December, ledger) and in the progress diary. The tokenization examples are a starting point for the error analysis in the report.

## Files in this folder

- `RUN.md`: this card.
- `measure_tokenizer_stats.py`: the measurement script, exactly as run.
- `tokenizer_stats_v1.json`: the full result, with the sha256 of every input.
- `measure.log`: the script's output (identical to the JSON).
- `fineweb2_tree_train.json`, `fineweb2_tree_test.json`: the Hub file listings of FineWeb2 `ita_Latn` at the pinned revision (paths, sizes, LFS sha256).
