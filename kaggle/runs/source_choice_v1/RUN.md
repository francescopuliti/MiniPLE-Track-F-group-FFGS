# source_choice_v1: measurements before choosing the Italian corpus, and English bytes per token

- **Status:** Done. The measurements ran on 2 and 5 December 2026; this record was reconstructed on 11 December 2026 from the session transcript, and the measurements were re-run to check it.
- **Purpose:** docs/TRACKS.md (Track F) says: "Measure Italian tokens per character/byte, corpus coverage, and document lengths before choosing a dataset." On 2 December 2026 the two candidate corpora, Clean Italian mC4 and FineWeb2 `ita_Latn`, were measured with the frozen course tokenizer, and the group then chose FineWeb2. The scripts and numbers stayed in a temporary folder and in the chat; the audit of 11 December found that they were not in the repository. This record stores them. It also covers the PROPOSAL's English figure ("about 4.66 bytes/token"), which came from a quick check on 5 December that had no record, and re-measures it with a saved script.
- **Authorised:**
  - 2 December 2026, group (Francesco Puliti): "parliamo del corpus, confrontiamo Clean mC4 e FineWeb2"; then "sì, controlla se i documenti di FineWeb2 sono mescolati"; decision "Abbiamo scelto FineWeb2, fissiamo 3B di token".
  - 11 December 2026, group (Francesco Puliti): "sì, correggi i punti 1–5 e fai il commit" (this record, the re-run and the English re-measurement).
- **When (UTC):**
  - `tok_stats.py`: 2026-12-02 14:36:39 to 14:38:41.
  - `compare_corpora.py`: 2026-12-02 15:19:41 to 15:19:55.
  - FineWeb2 order check: 2026-12-02 15:26:59 and 15:27:26.
  - English quick check: 2026-12-05 10:38:59.
  - Re-download and re-run: 2026-12-11 00:27:48 to 00:30:58.
- **Where:** the Mac (Apple M5), CPU only, no GPU, no Kaggle.
  - 2 December: a scratch environment with the Mac's Python 3.9.6, tokenizers 0.22.2 and pyarrow 21.0.0. The numpy version was not recorded.
  - 5 December: a scratch Python 3.12 environment.
  - 11 December re-run: the rebuilt environment `venv312_rebuilt` (`env_3090_mac_check_v1`), with Python 3.12.16, numpy 2.5.5, tokenizers 0.23.3 and pyarrow 26.0.1.
- **Code:** all in this folder; the git tag `run/source_choice_v1` marks the commit that adds it.
  - `tok_stats.py` (sha256 `23008a54bd701b2fb160de6e32c4e270d79f21a8968a8019f4502692b7861572`) and `compare_corpora.py` (sha256 `53cf4490e0684818909e3165174c36607401ad449c3fe3e6f9ae08d199fd231c`): the 2 December scripts, extracted byte for byte from the transcript (the tool call that wrote them). They are unchanged.
  - `measure_english_bytes_per_token.py` (sha256 `ba2a515a49677f258f1bcccaa2b627147a0cb14431cdd083df10b974eb529707`): written on 11 December for the English re-measurement.
  - The FineWeb2 order check and the 5 December check were inline commands; they are copied verbatim, with their outputs, into `fw2_order_check_2dec.md` and `en_check_5dec.md`.
- **Inputs:**
  - The frozen course tokenizer `baselines/validation/tokenizer.json` (sha256 `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`).
  - The frozen English validation `baselines/validation/val_l2.bin`: 5,000,001 tokens, sha256 `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`, as in the course `manifest.json`. Only statistics of it are stored here, no text.
  - Clean Italian mC4, `gsarti/clean_mc4_it` at revision `167d5696e91ac89f17936f9d0059031cbc4c9e99` (ODC-By): the validation shard `clean-mc4-it/c4-it-validation.tfrecord-00000-of-00008.json.gz`, 14,612,431 bytes, sha256 `9e7fe0bc24db43fefd14745454511ead6d1315c2406bf45471c0a2ee70dd2aa2`.
  - FineWeb2, `HuggingFaceFW/fineweb-2` at revision `af9c13333eb981300149d5ca60a8e9d659b276b9` (ODC-By): the Italian test split `data/ita_Latn/test/000_00000.parquet`, 63,821,346 bytes, sha256 `2daa4433781837cb71c9d2caa23ac89c0f6c2228fe4366ad54df3002b7e40c42`. This is the file that dev and test were later drawn from.
  - On 2 December the hashes of the two downloads were not recorded, but their sizes were, and they match the above. The first FineWeb2 download that day was truncated (38.9 MB); this was noticed from the size, and the file was downloaded again before measuring.
  - On 11 December both files were downloaded again from the same revisions. Their sha256 equal the hashes the Hub lists for them (the mC4 file listing; `kaggle/runs/tokenizer_stats_v1/fineweb2_tree_test.json` for FineWeb2).
  - The order check read only the Parquet metadata of FineWeb2 `data/ita_Latn/train/000_00000.parquet` over HTTP, at the same revision.
- **Settings:** none to choose. Context 2,048 tokens. `compare_corpora.py` draws its two example documents with seed 0.
- **Ledger row:** `templates/PROPOSAL.md`, "source choice (Mac CPU)".

## Commands

Paths of the downloads are shortened. `$P` is the Python of the environment named above.

| Step | Command | Exit | Duration |
|---|---|---:|---|
| 1 (2 Dec) | `curl` of the mC4 shard and of the FineWeb2 test file at the pinned revisions | 0 | about 1 min |
| 2 (2 Dec) | `$P -I tok_stats.py tokenizer.json c4-it-validation...-00000-of-00008.json.gz val_l2.bin` → `tok_stats_2dec.log` | 0 | about 2 min |
| 3 (2 Dec) | `$P -I compare_corpora.py tokenizer.json <mC4 shard> ita_test.parquet` → `compare_corpora_2dec.log` | 0 | 14 s |
| 4 (2 Dec) | FineWeb2 order check, two inline scripts (`fw2_order_check_2dec.md`) | 0 | seconds |
| 5 (5 Dec) | English quick check, inline script (`en_check_5dec.md`) | 0 | seconds |
| 6 (11 Dec) | `curl -sfL --retry 3` of the same two files; `shasum -a 256` | 0 | seconds |
| 7 (11 Dec) | step 2 again, unchanged script → `tok_stats_rerun.log` | 0 | 8 s |
| 8 (11 Dec) | step 3 again, unchanged script → `compare_corpora_rerun.log` | 0 | 13 s |
| 9 (11 Dec) | from `miniple-challenge/`: `$P -I measure_english_bytes_per_token.py baselines/validation/tokenizer.json baselines/validation/val_l2.bin english_bytes_per_token.json` | 0 | 0.7 s |

**Re-run check.** The 11 December outputs are identical to the 2 December ones, with a different tokenizers version (0.23.3 instead of 0.22.2). The `*_2dec.log` files are the outputs as the transcript holds them; the transcript dropped the first, empty line of `compare_corpora`'s output. `tok_stats_2dec.log` also begins with the `ls -la` that ran in the same command.

## Result

**Italian candidates, same tokenizer (2 December; identical on 11 December)**

| | Clean mC4 IT (validation shard 0) | FineWeb2 `ita_Latn` (test split) |
|---|---:|---:|
| Documents | 12,670 | 41,029 |
| Tokens (no BOS) | 12,889,225 | 49,966,014 |
| Bytes per token | 2.76 | 2.75 |
| Characters per token | 2.72 | — |
| Tokens per whitespace word | 2.38 | 2.37 |
| Document length, tokens: 10th pct / median / mean / 90th pct | 276 / 697 / 1,017 / 1,958 | 211 / 705 / 1,218 / 2,513 |
| Documents under 200 tokens | 4.5% | 8.8% |
| Documents over 2,048 tokens | 9.1% | 13.7% |
| Crawl years | 2013–2020 | 2013–2024 |
| Documents containing "cookie" | 1.2% | 2.3% |
| Documents containing "©" or "tutti i diritti riservati" | 0.7% | 3.0% |
| Documents with mojibake (`Ã` + continuation byte) | 0.2% | 0.0% |
| Documents in a near-duplicate cluster (FineWeb2's `minhash_cluster_size` > 1) | — | 65.6% |

- The tokenizer treats the two corpora the same: about 2.75 bytes and 2.38 tokens per word.
- They differ in cleaning. mC4 has fewer page fragments (cookie notices, footers), because it drops every line without final punctuation. FineWeb2 fixes the text encoding and removes near-duplicates across the whole language. One of the two random mC4 examples is a text followed by a shoe advertisement.
- `tok_stats.py` also checked that every mC4 document decodes back to the same text (0 failures). It found no exact duplicate documents in the shard. It printed how nine Italian words are split.

**Corpus coverage, as known on 2 December** (from the Hub listings and the dataset cards)

| | Clean mC4 IT | FineWeb2 `ita_Latn` |
|---|---|---|
| Train | 1,024 files of about 100M tokens | 85 files of about 4.85 GB, 357 GB in all |
| Held-out data | 8 validation files | 1 official test file (41,029 documents, about 50M tokens) |

The share of FineWeb2 that the final corpus covers (about 1.1% of the documents, from 1 of 85 files) is in `tokenizer_stats_v1`.

**Order of the documents inside a FineWeb2 file (2 December)**

The 3,333 row groups of `train/000_00000.parquet` (1,000 documents each) are not shuffled. They follow the 96 crawl dumps in chronological order, in several passes:
- row group 0 is from 2013, 277 from 2018, 554 from 2019, 831 from 2021 and 1,108 from 2023;
- row group 1,385 is back at 2018.

Neighbouring row groups come from the same dump or the next one: 641 runs of 1 to 26 row groups, and 349 row groups that span two dumps. The first ~880 row groups (about 1B tokens) cover 2013–2021 only. Reading the file from its start would therefore give a sample biased by crawl period. This is why `prepare_italian_data.py` reads row groups in a seeded random order and shuffles documents within blocks.

**English validation, bytes per token**

| Method | Tokens counted | Bytes per token |
|---|---:|---:|
| 5 December quick check: byte length of every token string, divided by every position of the file, BOS included | 5,000,001 | **4.6627** |
| Same bytes, divided by the tokens that are not BOS (5,809 BOS) | 4,994,192 | 4.6682 |
| Complete documents decoded to text (5,808 documents; the 1,911 tokens after the last BOS are a cut document and are left out), BOS excluded: the convention of the Italian numbers | 4,992,281 | **4.6682** |
| 2 December, `tok_stats.py`: complete documents in the first 2,000,000 tokens only | 1,997,270 | 4.69 |

On the complete documents (`english_bytes_per_token.json`):
- 4.646 characters per token, 0.2152 tokens per character, 0.2142 tokens per byte and 1.342 tokens per whitespace word;
- documents of 451 tokens median, 860 mean, 142 at the 10th percentile and 1,603 at the 90th;
- 6.9% of the documents are longer than 2,048 tokens, and they hold 40.5% of the tokens.

The UTF-8 bytes of the decoded text equal the summed byte lengths of the token strings, so the two ways of counting bytes agree.

- The 5 December figure, 4.6627, is reproduced exactly. It was slightly low because it also divided by the 5,809 BOS positions, which carry no text.
- With the same convention as Italian, the English validation has **4.67 bytes per token**, against 2.75 for Italian. The same text therefore needs about 1.70 times as many tokens in Italian (4.668 / 2.752).

## Decision

- **2 December 2026:** the group chose FineWeb2 `ita_Latn`. The reasons given were:
  - the course repository points to it (docs/READING.md);
  - it has an official held-out test split for dev and test;
  - near-duplicates are removed across the language and the encoding is fixed;
  - it comes from the same family as the English replay corpus (Ultra-FineWeb).

  The tokenizer did not favour either corpus. The risk that FineWeb2's later crawls (up to 2024) contain Italian benchmark text was handled afterwards by decontamination (`decon_count_v1`, `data_it_v3`).
- **11 December 2026:** the PROPOSAL's English figure is corrected from "about 4.66" to 4.67 bytes/token (whole validation, BOS excluded). The choice of corpus and its measurements are now stated in the PROPOSAL, with this record. No experimental setting changes.

## Files in this folder

- `RUN.md`: this card.
- `tok_stats.py`, `compare_corpora.py`: the 2 December scripts, exactly as run.
- `tok_stats_2dec.log`, `compare_corpora_2dec.log`: their 2 December outputs, from the transcript.
- `tok_stats_rerun.log`, `compare_corpora_rerun.log`: the 11 December re-run outputs.
- `fw2_order_check_2dec.md`: the FineWeb2 order check, commands and outputs.
- `en_check_5dec.md`: the 5 December English check, command and output.
- `measure_english_bytes_per_token.py`, `english_bytes_per_token.json`: the English re-measurement and its result. The script's standard output was identical to the JSON.
