# data_it_v3: Italian corpus re-prepared without benchmark contamination

- **Status:** Done
- **Purpose:** remove every document that contains an item of the eleven Italian benchmarks from train, dev and test, before the RTX 3090 runs. See `templates/PROPOSAL.md`, Final evaluation, "Decontamination"; the rule was measured and kept in `decon_count_v1`.
- **Authorised:** 7 December 2026, group (Francesco Puliti): "sì, lancia il notebook data_it_v3". Results recorded on 9 December 2026 with the go "sì, copiali nel repo e completa la scheda".
- **When (UTC):** started 2026-12-07T17:38:11Z, finished 2026-12-07T20:37:08Z (2.98 h; no queue).
- **Where:** Kaggle notebook `francescopuliti/miniple-track-f-data-it-v3`, version 1, on a Kaggle CPU session (4 CPUs, Intel Xeon @ 2.20GHz, no GPU, Python 3.13.18). Machine details in `machine.txt`, packages in `pip_freeze.txt`. This is a new notebook, so the `data_it_v2` output stays mountable.
- **Code:** git tag `run/data_it_v3`. The code is Kaggle dataset `francescopuliti/miniple-trackf-code` version 7 (tag `kaggle-code-v7`, commit `e442050`). The notebook checked the sha256 of five files and copied `CODE_VERSION.txt` into its output; the copy here reports commit `e44205099e4f42733fae24a9eeeb0d1804b9bc85`.
- **Notebook source:** `notebook_source.py` (sha256 `5b210ed3857bc6ddc9e84f633af7148aa3163480a1593e8e2fb2c0b50dab1c7a`), downloaded from Kaggle notebook version 1 on 9 December 2026. It is byte-identical to `kaggle/data_it_v3/data_it_v3.py` at the tag.
- **Inputs:**
  - FineWeb2 `ita_Latn` at revision `af9c13333eb981300149d5ca60a8e9d659b276b9`, downloaded inside the notebook and checked against the LFS sha256.
  - The benchmark texts, rebuilt inside the notebook by `scripts/collect_benchmark_texts.py`. Their sha256 was `72b13a566eda772523a82f150280ac05b705d80b2bc50e20e5727a3ddecf180e`, the same as the Mac file measured in `decon_count_v1`.
  - `data_it_v2`, mounted read-only for the comparison; the sha256 of its `data.sha256` was `29b83ca949f1d6a79b172fc0db79bfcfa6dc1fef1b2274142fb273cc316a85cf`, as required.
- **Settings:** the same as `data_it_v2`: `--train-tokens 3000000000 --dev-tokens 5000000 --test-tokens 5000000 --seed 1337`, n-gram 13, shuffle window 32. On top of that, `--benchmark-texts`, with the rule of the PROPOSAL and no minimum item length. The tokenizer is unchanged (sha256 `78025606…4272`, as in v2).
- **Ledger row:** `templates/PROPOSAL.md`, "data_it v3 (Kaggle CPU)".

## Checks the notebook makes

1. Code sha256 and `CODE_VERSION.txt`; the identity of the mounted `data_it_v2`.
2. The offline tests of both scripts.
3. The sha256 of the benchmark texts.
4. `sha256sum -c data.sha256`, and file sizes against `metadata.json`.
5. The comparison with `data_it_v2`:
   - train has the same number of tokens;
   - the train document sequence is v2's, minus the removed documents, followed by new ones, and the removed documents number at most the train exclusions;
   - dev is v2's dev minus the excluded documents, followed by the next ones;
   - no excluded document is in test.

All checks passed. The log ends with "data_it_v3 complete; all checks passed."

## Commands

Working directory: the repository copy `/tmp/miniple-challenge`. Exit code and seconds come from `data_it_v3_report.json`. Checks 1, 3 and 5 run inside the notebook's Python code, so they are not listed as commands.

| # | Command | Exit | Seconds |
|---:|---|---:|---:|
| 1 | `(nproc; lscpu; echo; free -h; echo; df -h /tmp /kaggle/working) > /kaggle/working/machine.txt; cat /kaggle/working/machine.txt` | 0 | 0.1 |
| 2 | `grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt` | 0 | 0.0 |
| 3 | `/usr/bin/python3 -m pip install -q -r /tmp/requirements_no_torch.txt` | 0 | 7.4 |
| 4 | `/usr/bin/python3 -m pip freeze > /kaggle/working/pip_freeze.txt` | 0 | 1.1 |
| 5 | `/usr/bin/python3 -m unittest discover -s tests -p test_prepare_italian_data.py -v` | 0 | 8.6 |
| 6 | `/usr/bin/python3 -m unittest discover -s tests -p test_collect_benchmark_texts.py -v` | 0 | 0.7 |
| 7 | `/usr/bin/python3 scripts/collect_benchmark_texts.py --out /tmp/benchmark_texts/benchmark_texts_v1.jsonl > /tmp/collect.log 2>&1; tail -n 40 /tmp/collect.log` | 0 | 20.8 |
| 8 | `/usr/bin/python3 prepare_italian_data.py --out-dir /kaggle/working/fineweb2_ita_3b_v3 --cache-dir /tmp/fineweb2_ita_cache --train-tokens 3000000000 --dev-tokens 5000000 --test-tokens 5000000 --seed 1337 --benchmark-texts /tmp/benchmark_texts/benchmark_texts_v1.jsonl` | 0 | 10578.9 |
| 9 | `sha256sum -c data.sha256` | 0 | 21.8 |

The train comparison with v2 took 81 s more.

## Result

Development run (Kaggle CPU). Numbers from `data_it_v3_report.json` and `metadata.json`.

**Corpus v3**

| File | Tokens | Documents | sha256 |
|---|---:|---:|---|
| `train_it.bin` | 3,000,000,001 | 2,617,732 (last one truncated) | `809dca05b66504f5c443ead74f79ef6d082311c09da5bff0bb0c2adae9e84fa6` |
| `dev_it.bin` | 5,000,022 | 4,100 | `2e9ffc7448a46db80af6694224aa56f27141bfa92194f40e24daba57159ad589` |
| `test_it.bin` | 5,002,537 | 4,128 | `2cb14159a4a63e0944a1f06dd054766cc9fc86e87b97244461165aeefd6a0bd7` |

The sha256 of `data.sha256` itself is `ddd0e78474c23d1d54c57c22dff0d972d34ab233f87366945f78ad183d24ed01`.

**Documents excluded by the benchmark rule:** 2,355 in total.

- Train: 2,348 of 2,655,717 documents read (0.09%). The `decon_count_v1` sample estimate was about 2,300.
- Held-out source: 7. These are candidates for dev or test, all matched by the short sentiment items "buona scuola" (`evalita_sa` 735) or "non so cosa fare" (`evalita_sa` 1552). `decon_count_v1` found 33 over all 41,029 source documents. Dev and test read only the source documents they need, so fewer are checked.
- The manifest `excluded_benchmark_docs.jsonl` (sha256 `1bf4bd841d01f692d885a72f5836fe96481abd24dd54dbaeb0adc9d0b5bbdc6c`) has one line per excluded document: split, id, URL, dump and the matched benchmark items. It does not contain the document text.

| Benchmark | Documents excluded | Distinct items matched |
|---|---:|---:|
| `evalita_sa` | 1,977 | 6 |
| `multiblimp_ita` | 265 | 159 |
| `evalita_faq` | 48 | 20 |
| `evalita_wic` | 40 | 21 |
| `evalita_hs` | 17 | 14 |
| `evalita_at` | 11 | 2 |
| `hellaswag_it` | 5 | 4 |
| `evalita_te` | 2 | 6 |
| `global_piqa_ita` | 2 | 2 |
| `xcopa_it`, `arc_challenge_it` | 0 | 0 |

A document can match items of more than one benchmark, so the column sums to more than 2,355.

**Other train filters**, the same rules as v2:

| Filter | Documents dropped |
|---|---:|
| Near duplicate of held-out | 35,427 |
| URL of held-out | 105 |
| Exact duplicate in train | 4 |

Test also skipped 20 near duplicates of dev.

**Comparison with `data_it_v2`:** all checks are ok.

- Train:
  - same size;
  - 2,341 v2 documents removed, all among the 2,348 train exclusions;
  - v2 without them is exactly the start of v3, followed by 9,696 new documents from the same seeded stream.
- Dev: 4 of v2's 4,099 documents removed and 5 new ones added; tokens changed from 5,000,541 to 5,000,022.
- Test: 4,126 of the 4,128 documents were already in v2's test; tokens changed from 5,001,665 to 5,002,537.

The notebook does not break down the held-out movements. On 9 December they were checked on the Mac, using the `dev_it_docs.jsonl` and `test_it_docs.jsonl` of both versions, downloaded from the Kaggle outputs:
- the 7 held-out exclusions are 4 v2 dev documents and 3 v2 test documents;
- dev was refilled with the next source documents, and the 5 new dev documents were all v2 test documents;
- so test lost 8 v2 documents (3 excluded, 5 moved to dev) and gained 2 new ones, going from 4,134 to 4,128 documents.

## Decision

On 9 December 2026 the group adopted `data_it_v3` in place of `data_it_v2` ("sì, aggiorna la PROPOSAL e il diario"). Recorded in:
- `templates/PROPOSAL.md`:
  - the v3 hashes under "Data sources";
  - the results under "Decontamination";
  - "Our changes";
  - the risk on the pilot's corpus;
  - "Changes to the plan", 9 December;
  - the ledger row;
- the progress diary.

The pilot's LR choice is kept; the pilot ran on v2, and this is declared. Next, with a separate go: measure the 50B again on the new dev split (Kaggle T4).

## Files in this folder

| File | What it is |
|---|---|
| `RUN.md` | this card |
| `notebook_source.py` | the notebook code that ran |
| `CODE_VERSION.txt` | the code version the notebook found |
| `data_it_v3_report.json` | commands, counts and comparison with v2 |
| `metadata.json` | description of corpus v3 |
| `data.sha256` | hashes of the three `.bin` files |
| `excluded_benchmark_docs.jsonl` | manifest of the 2,355 excluded documents |
| `miniple-track-f-data-it-v3.log` | full notebook log |
| `machine.txt` | the Kaggle machine |
| `pip_freeze.txt` | the installed packages |

Not kept here:
- the `.bin` files (about 6 GB);
- `dev_it_docs.jsonl` and `test_it_docs.jsonl`, which hold the document text, as for v2;
- `tokenizer.json`, the same file as in the code.

They stay in the Kaggle notebook output, version 1, and later notebooks mount it through `kernel_sources`.
