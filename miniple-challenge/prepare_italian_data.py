"""Prepare the Track F Italian corpus from FineWeb2 (ita_Latn) at a pinned revision.

Output: one directory, same packed uint16 format as prepare_data.py (every
document starts with <|bos|>):

  train_it.bin        exactly --train-tokens + 1 tokens from the FineWeb2 *train* split
  dev_it.bin          >= --dev-tokens, whole documents from the official *test* split
  test_it.bin         >= --test-tokens, whole documents from the official *test* split,
                      disjoint from dev
  dev_it_docs.jsonl   per-document index (offset, tokens, UTF-8 bytes, source ids)
  test_it_docs.jsonl
  tokenizer.json, metadata.json, data.sha256

Ordering. A FineWeb2 train file is NOT shuffled: every 1000-document row group
holds one Common Crawl dump, and dumps appear in chronological runs. Train
therefore visits row groups in a seeded random permutation and shuffles the
documents inside windows of --shuffle-window row groups. Everything depends
only on --seed, so the preparation is reproducible.

Leakage protection. Every document of the official test split is protected,
whether or not it ends up in dev/test. A train document is dropped when it has
the same normalized text or URL as a protected document, or shares many word
n-grams with them. Test documents are checked the same way against dev. Exact
duplicates inside train are dropped as well.

Benchmark decontamination (optional, --benchmark-texts). The file comes from
scripts/collect_benchmark_texts.py: one benchmark item per line (input fields and
correct answer, normalized). A document of any split is excluded when it shares
one word --ngram-gram with an item of at least --ngram words, or contains the whole
word sequence of a shorter item. Train replaces excluded documents with the next
documents of the same seeded stream, so it keeps its exact size; dev and test take
the next documents of the official test split. Every excluded document is listed
in excluded_benchmark_docs.jsonl. Without the option the output is unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Iterable
from urllib.parse import urlsplit
import zlib

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from tqdm import tqdm

from tokenizer_utils import BOS_TOKEN, EXPECTED_VOCAB_SIZE, load_fixed_nanochat_tokenizer
from validation_reference import sha256_file, verify_tokenizer_reference

REPO_ID = "HuggingFaceFW/fineweb-2"
REVISION = "af9c13333eb981300149d5ca60a8e9d659b276b9"
CONFIG = "ita_Latn"
TEST_FILE = f"data/{CONFIG}/test/000_00000.parquet"
TRAIN_FILES = tuple(f"data/{CONFIG}/train/000_{i:05d}.parquet" for i in range(2))
COLUMNS = ["text", "id", "url", "dump", "date"]
FORMAT_VERSION = 1

TRAIN_BIN, DEV_BIN, TEST_BIN = "train_it.bin", "dev_it.bin", "test_it.bin"
DEV_INDEX, TEST_INDEX = "dev_it_docs.jsonl", "test_it_docs.jsonl"
EXCLUDED_FILE = "excluded_benchmark_docs.jsonl"


def parse_args(argv=None):
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Prepare the Track F Italian corpus from FineWeb2 ita_Latn.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, default=None,
                   help="Where source parquet files are downloaded (default: <out-dir>/../.fineweb2_ita_cache)")
    p.add_argument("--revision", default=REVISION, help="Pinned 40-character Hub commit")
    p.add_argument("--train-tokens", type=int, default=3_000_000_000,
                   help="Training tokens; the file holds one extra next-token label")
    p.add_argument("--dev-tokens", type=int, default=5_000_000, help="Minimum dev tokens (whole documents)")
    p.add_argument("--test-tokens", type=int, default=5_000_000, help="Minimum test tokens (whole documents)")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--max-train-files", type=int, default=len(TRAIN_FILES),
                   help=f"Use at most this many train parquet files, in order (max {len(TRAIN_FILES)})")
    p.add_argument("--shuffle-window", type=int, default=32,
                   help="Row groups (1000 docs each) whose documents are shuffled together")
    p.add_argument("--ngram", type=int, default=13, help="Word n-gram length for near-duplicate checks")
    p.add_argument("--near-dup-min-shared", type=int, default=50,
                   help="Near duplicate: shares at least this many distinct n-grams with protected docs")
    p.add_argument("--near-dup-min-fraction", type=float, default=0.5,
                   help="...or at least this fraction of its own n-grams (catches short documents)")
    p.add_argument("--tokenizer-json", type=Path, default=root / "baselines/validation/tokenizer.json")
    p.add_argument("--encode-batch-size", type=int, default=256)
    p.add_argument("--remote-read", action="store_true",
                   help="Read row groups over HTTP instead of downloading whole files (quick checks only)")
    p.add_argument("--benchmark-texts", type=Path, default=None,
                   help="JSON Lines from scripts/collect_benchmark_texts.py: exclude every document of any "
                        "split that contains a benchmark item (see the module docstring)")
    return p.parse_args(argv)


# --------------------------------------------------------------------------- #
# Normalization, duplicate keys and n-grams
# --------------------------------------------------------------------------- #
_WHITESPACE = re.compile(r"\s+")
_WORD = re.compile(r"\w+")
_HASH_MULTIPLIER = np.uint64(0x9E3779B97F4A7C15)


def normalize_text(text: str) -> str:
    """NFKC, lowercase, whitespace collapsed."""
    return _WHITESPACE.sub(" ", unicodedata.normalize("NFKC", text)).strip().lower()


def text_key(normalized: str) -> int:
    """Stable 64-bit key of an already normalized text."""
    return int.from_bytes(hashlib.blake2b(normalized.encode("utf-8"), digest_size=8).digest(), "little")


def url_key(url: str | None) -> str:
    """Scheme-, 'www.'-, case- and trailing-slash-insensitive URL; '' when absent."""
    url = (url or "").strip()
    if not url:
        return ""
    parts = urlsplit(url)
    host = parts.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    path = parts.path.rstrip("/")
    return f"{host}{path}?{parts.query}" if parts.query else f"{host}{path}"


def word_values(words: list[str]) -> np.ndarray:
    """Stable nonzero 64-bit value of each word (input of the n-gram hashes)."""
    return np.fromiter((zlib.crc32(w.encode("utf-8")) + 1 for w in words), dtype=np.uint64, count=len(words))


def ngram_hashes(normalized: str, n: int) -> np.ndarray:
    """Distinct stable 64-bit hashes of the word n-grams of an already normalized text."""
    words = _WORD.findall(normalized)
    if len(words) < n:
        return np.empty(0, dtype=np.uint64)
    values = word_values(words)
    count = len(words) - n + 1
    hashes = np.zeros(count, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n):
            hashes = hashes * _HASH_MULTIPLIER + values[j:j + count]
    return np.unique(hashes)


def is_near_duplicate(shared: int, total: int, min_shared: int, min_fraction: float) -> bool:
    return total > 0 and (shared >= min_shared or shared >= min_fraction * total)


class ProtectedSet:
    """Text keys, URL keys and n-gram hashes of documents that must not leak."""

    def __init__(self, ngram: int):
        self.ngram = ngram
        self.text_keys: set[int] = set()
        self.url_keys: set[str] = set()
        self._chunks: list[np.ndarray] = []
        self.ngrams = np.empty(0, dtype=np.uint64)
        self.documents = 0

    def add(self, doc: dict) -> None:
        normalized = normalize_text(doc["text"])
        self.documents += 1
        self.text_keys.add(text_key(normalized))
        if url_key(doc["url"]):
            self.url_keys.add(url_key(doc["url"]))
        self._chunks.append(ngram_hashes(normalized, self.ngram))

    def freeze(self) -> "ProtectedSet":
        if self._chunks:
            self.ngrams = np.unique(np.concatenate(self._chunks))
        self._chunks = []
        return self

    def shared_ngrams(self, hashes: np.ndarray) -> int:
        if hashes.size == 0 or self.ngrams.size == 0:
            return 0
        position = np.searchsorted(self.ngrams, hashes)
        position[position == self.ngrams.size] = 0
        return int(np.count_nonzero(self.ngrams[position] == hashes))

    def leak_reason(self, doc: dict, args) -> str | None:
        """Why ``doc`` would leak into this protected set, or None."""
        normalized = normalize_text(doc["text"])
        if text_key(normalized) in self.text_keys:
            return "exact_text"
        url = url_key(doc["url"])
        if url and url in self.url_keys:
            return "url"
        hashes = ngram_hashes(normalized, self.ngram)
        if is_near_duplicate(self.shared_ngrams(hashes), hashes.size,
                             args.near_dup_min_shared, args.near_dup_min_fraction):
            return "near_duplicate"
        return None


def _members(hashes: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Distinct values of ``hashes`` present in the sorted array ``keys``."""
    if hashes.size == 0 or keys.size == 0:
        return np.empty(0, dtype=np.uint64)
    position = np.searchsorted(keys, hashes)
    position[position == keys.size] = 0
    return np.unique(hashes[keys[position] == hashes])


class BenchmarkSet:
    """Benchmark items that no split may contain (docs/PROTOCOL.md, "Data and benchmark integrity").

    An item of at least ``ngram`` words matches a document sharing one of its word n-grams; a shorter
    item matches a document containing its whole word sequence. Hashes are those of ``ngram_hashes``.
    """

    def __init__(self, items: list[dict], ngram: int):
        self.ngram = ngram
        self.items = items
        self.per_benchmark: dict[str, int] = {}
        self.short_items = 0
        self.empty_items = 0
        self._owners: dict[int, dict[int, list[int]]] = {}   # length -> hash -> item indices
        for index, item in enumerate(items):
            self.per_benchmark[item["benchmark"]] = self.per_benchmark.get(item["benchmark"], 0) + 1
            normalized = normalize_text(item["text"])
            length = len(_WORD.findall(normalized))
            if length == 0:
                self.empty_items += 1
                continue
            if length < ngram:
                self.short_items += 1
            key_length = min(length, ngram)
            owners = self._owners.setdefault(key_length, {})
            for value in ngram_hashes(normalized, key_length):
                owners.setdefault(int(value), []).append(index)
        self._keys = {length: np.array(sorted(owners), dtype=np.uint64) for length, owners in self._owners.items()}

    def matches(self, normalized: str) -> list[int]:
        """Indices of the items contained in an already normalized document text."""
        values = word_values(_WORD.findall(normalized))
        found: set[int] = set()
        hashes = np.zeros(values.size, dtype=np.uint64)
        with np.errstate(over="ignore"):
            for length in range(1, min(self.ngram, values.size) + 1):
                # hashes[i] becomes the hash of words i .. i+length-1 (same polynomial as ngram_hashes).
                hashes = hashes[:values.size - length + 1] * _HASH_MULTIPLIER + values[length - 1:]
                keys = self._keys.get(length)
                if keys is None:
                    continue
                for value in _members(hashes, keys):
                    found.update(self._owners[length][int(value)])
        return sorted(found)

    def describe(self, indices: list[int]) -> list[dict]:
        return [{"benchmark": self.items[i]["benchmark"], "index": self.items[i]["index"]} for i in indices]


def load_benchmark_set(path: Path, ngram: int) -> BenchmarkSet:
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for item in items:
        if not {"benchmark", "index", "text"} <= item.keys():
            raise ValueError(f"{path}: every line needs benchmark, index and text")
    if not items:
        raise ValueError(f"{path} holds no benchmark items")
    return BenchmarkSet(items, ngram)


class Exclusions:
    """Documents excluded because they contain benchmark items; written as the filtering manifest."""

    def __init__(self, benchmarks: BenchmarkSet):
        self.benchmarks = benchmarks
        self.records: list[dict] = []

    def check(self, doc: dict, normalized: str, split: str) -> bool:
        found = self.benchmarks.matches(normalized)
        if found:
            self.records.append({"split": split, "id": doc.get("id"), "url": doc.get("url"),
                                 "dump": doc.get("dump"), "matches": self.benchmarks.describe(found)})
        return bool(found)

    def summary(self) -> dict:
        documents: dict[str, int] = {}
        per_benchmark_docs: dict[str, int] = {}
        items: dict[str, set] = {}
        for record in self.records:
            documents[record["split"]] = documents.get(record["split"], 0) + 1
            names = {m["benchmark"] for m in record["matches"]}
            for name in names:
                per_benchmark_docs[name] = per_benchmark_docs.get(name, 0) + 1
            for m in record["matches"]:
                items.setdefault(m["benchmark"], set()).add(m["index"])
        return {"excluded_documents": documents, "documents_per_benchmark": per_benchmark_docs,
                "matched_items_per_benchmark": {k: len(v) for k, v in items.items()}}


# --------------------------------------------------------------------------- #
# Source access
# --------------------------------------------------------------------------- #
class HubSource:
    """Pinned FineWeb2 parquet files: downloaded and SHA256-verified, or read remotely."""

    def __init__(self, revision: str, cache_dir: Path, remote: bool):
        self.revision, self.cache_dir, self.remote = revision, cache_dir, remote
        self._sha: dict[str, str] = {}

    def sha256(self, path: str) -> str:
        if path not in self._sha:
            from huggingface_hub import HfApi
            info = HfApi().get_paths_info(REPO_ID, [path], revision=self.revision, repo_type="dataset")
            lfs = info[0].lfs
            sha = getattr(lfs, "sha256", None) or (lfs.get("sha256") if isinstance(lfs, dict) else None)
            if not sha:
                raise RuntimeError(f"No LFS SHA256 published for {path}")
            self._sha[path] = sha
        return self._sha[path]

    def open(self, path: str) -> pq.ParquetFile:
        expected = self.sha256(path)
        if self.remote:
            from huggingface_hub import HfFileSystem
            handle = HfFileSystem().open(f"datasets/{REPO_ID}@{self.revision}/{path}", block_size=8 << 20)
            return pq.ParquetFile(handle)
        from huggingface_hub import hf_hub_download
        local = Path(hf_hub_download(REPO_ID, path, repo_type="dataset", revision=self.revision,
                                     local_dir=self.cache_dir))
        actual = sha256_file(local)
        if actual != expected:
            raise ValueError(f"SHA256 mismatch for {path}: expected {expected}, got {actual}")
        return pq.ParquetFile(local)


def row_group_documents(pf: pq.ParquetFile, index: int) -> list[dict]:
    rows = pf.read_row_group(index, columns=COLUMNS).to_pylist()
    return [r for r in rows if isinstance(r.get("text"), str) and r["text"].strip()]


# --------------------------------------------------------------------------- #
# Statistics and writers
# --------------------------------------------------------------------------- #
class SplitStats:
    """Tokenizer efficiency over whole documents (BOS excluded)."""

    def __init__(self):
        self.documents = self.tokens = self.bytes = self.characters = self.words = 0
        self.document_tokens: list[int] = []

    def add(self, text: str, tokens: int) -> None:
        self.documents += 1
        self.tokens += tokens
        self.bytes += len(text.encode("utf-8"))
        self.characters += len(text)
        self.words += len(text.split())
        self.document_tokens.append(tokens)

    def summary(self) -> dict:
        if not self.documents:
            return {"documents": 0}
        lengths = np.asarray(self.document_tokens)
        return {
            "documents": self.documents,
            "tokens_excluding_bos": self.tokens,
            "utf8_bytes": self.bytes,
            "characters": self.characters,
            "whitespace_words": self.words,
            "bytes_per_token": self.bytes / self.tokens,
            "characters_per_token": self.characters / self.tokens,
            "tokens_per_word": self.tokens / self.words,
            "document_tokens": {
                "mean": float(lengths.mean()), "median": float(np.median(lengths)),
                "p10": float(np.percentile(lengths, 10)), "p90": float(np.percentile(lengths, 90)),
                "max": int(lengths.max()), "fraction_over_2048": float((lengths > 2048).mean()),
            },
        }


def write_heldout(docs: Iterable[dict], tok: Tokenizer, bin_path: Path, index_path: Path,
                  min_tokens: int, stats: SplitStats) -> int:
    """Write whole documents until at least ``min_tokens`` tokens; returns tokens written."""
    bos = tok.token_to_id(BOS_TOKEN)
    written = 0
    with bin_path.open("xb") as out, index_path.open("x", encoding="utf-8") as index:
        for doc in docs:
            ids = tok.encode(doc["text"], add_special_tokens=False).ids
            np.asarray([bos] + ids, dtype=np.uint16).tofile(out)
            index.write(json.dumps({
                "offset": written, "tokens": len(ids) + 1,
                "utf8_bytes": len(doc["text"].encode("utf-8")),
                "id": doc.get("id"), "url": doc.get("url"), "dump": doc.get("dump"), "date": doc.get("date"),
            }, ensure_ascii=False) + "\n")
            written += len(ids) + 1
            stats.add(doc["text"], len(ids))
            if written >= min_tokens:
                return written
    raise RuntimeError(f"{bin_path.name}: source ran out at {written:,}/{min_tokens:,} tokens")


def build_heldout(docs: list[dict], tok: Tokenizer, out: Path, args, stats: dict,
                  exclusions: Exclusions | None = None) -> tuple[dict, ProtectedSet]:
    """Dev and test from the official test split; returns a report and the protected set."""
    order = np.random.default_rng(args.seed).permutation(len(docs))
    seen_text: set[int] = set()
    seen_url: set[str] = set()
    skipped = {"duplicate_within_split": 0, "test_leaks_into_dev": {}}

    def unique_docs():
        for i in order:
            doc = docs[int(i)]
            key, url = text_key(normalize_text(doc["text"])), url_key(doc["url"])
            if key in seen_text or (url and url in seen_url):
                skipped["duplicate_within_split"] += 1
                continue
            seen_text.add(key)
            if url:
                seen_url.add(url)
            # After the bookkeeping: copies of an excluded document stay out too, as without the option.
            if exclusions is not None and exclusions.check(doc, normalize_text(doc["text"]), "heldout_source"):
                skipped["benchmark_match"] = skipped.get("benchmark_match", 0) + 1
                continue
            yield doc

    stream = unique_docs()
    dev_docs: list[dict] = []

    def dev_stream():
        for doc in stream:
            dev_docs.append(doc)
            yield doc

    dev_tokens = write_heldout(dev_stream(), tok, out / DEV_BIN, out / DEV_INDEX, args.dev_tokens, stats["dev"])
    dev_set = ProtectedSet(args.ngram)
    for doc in dev_docs:
        dev_set.add(doc)
    dev_set.freeze()

    def test_stream():
        for doc in stream:
            reason = dev_set.leak_reason(doc, args)
            if reason:
                skipped["test_leaks_into_dev"][reason] = skipped["test_leaks_into_dev"].get(reason, 0) + 1
                continue
            yield doc

    test_tokens = write_heldout(test_stream(), tok, out / TEST_BIN, out / TEST_INDEX, args.test_tokens, stats["test"])

    protected = ProtectedSet(args.ngram)
    for doc in docs:
        protected.add(doc)
    protected.freeze()
    report = {
        "source_documents": len(docs),
        "order": f"numpy default_rng({args.seed}).permutation over source rows",
        "dev": {"file": DEV_BIN, "index": DEV_INDEX, "tokens": dev_tokens, "documents": stats["dev"].documents},
        "test": {"file": TEST_BIN, "index": TEST_INDEX, "tokens": test_tokens, "documents": stats["test"].documents},
        "skipped": skipped,
    }
    return report, protected


def write_train(source, tok: Tokenizer, path: Path, protected: ProtectedSet, args, stats: SplitStats,
                exclusions: Exclusions | None = None) -> dict:
    """Write exactly ``train_tokens + 1`` tokens from shuffled train row groups."""
    bos = tok.token_to_id(BOS_TOKEN)
    target = args.train_tokens + 1
    written = 0
    seen: set[int] = set()
    counts = {"documents_read": 0, "documents_written": 0, "dropped_exact_duplicate_in_train": 0,
              "dropped_exact_text_of_heldout": 0, "dropped_url_of_heldout": 0,
              "dropped_near_duplicate_of_heldout": 0}
    if exclusions is not None:
        counts["dropped_benchmark_match"] = 0
    files: list[dict] = []
    truncated = 0
    progress = tqdm(total=target, unit="tok", unit_scale=True, desc=path.name)

    with path.open("xb") as out:
        def flush(batch: list[dict]) -> bool:
            nonlocal written, truncated
            encodings = tok.encode_batch([d["text"] for d in batch], add_special_tokens=False)
            for doc, enc in zip(batch, encodings):
                ids = [bos] + enc.ids
                take = min(len(ids), target - written)
                np.asarray(ids[:take], dtype=np.uint16).tofile(out)
                written += take
                progress.update(take)
                counts["documents_written"] += 1
                stats.add(doc["text"], len(enc.ids))
                if written >= target:
                    truncated = len(ids) - take
                    return True
            return False

        done = False
        for file_index, name in enumerate(TRAIN_FILES[:args.max_train_files]):
            pf = source.open(name)
            n_groups = pf.metadata.num_row_groups
            order = np.random.default_rng([args.seed, file_index]).permutation(n_groups)
            record = {"file": name, "sha256": source.sha256(name), "row_groups": n_groups,
                      "row_group_order": f"numpy default_rng([{args.seed}, {file_index}]).permutation({n_groups})",
                      "row_groups_read": 0}
            files.append(record)
            for start in range(0, n_groups, args.shuffle_window):
                window = order[start:start + args.shuffle_window]
                docs = [d for g in window for d in row_group_documents(pf, int(g))]
                record["row_groups_read"] += len(window)
                shuffle = np.random.default_rng([args.seed, file_index, start]).permutation(len(docs))
                batch: list[dict] = []
                for i in shuffle:
                    doc = docs[int(i)]
                    counts["documents_read"] += 1
                    normalized = normalize_text(doc["text"])
                    key = text_key(normalized)
                    if key in protected.text_keys:
                        counts["dropped_exact_text_of_heldout"] += 1
                        continue
                    if key in seen:
                        counts["dropped_exact_duplicate_in_train"] += 1
                        continue
                    url = url_key(doc["url"])
                    if url and url in protected.url_keys:
                        counts["dropped_url_of_heldout"] += 1
                        continue
                    hashes = ngram_hashes(normalized, protected.ngram)
                    if is_near_duplicate(protected.shared_ngrams(hashes), hashes.size,
                                         args.near_dup_min_shared, args.near_dup_min_fraction):
                        counts["dropped_near_duplicate_of_heldout"] += 1
                        continue
                    if exclusions is not None and exclusions.check(doc, normalized, "train"):
                        counts["dropped_benchmark_match"] += 1
                        continue
                    seen.add(key)
                    batch.append(doc)
                    if len(batch) >= args.encode_batch_size:
                        done = flush(batch)
                        batch = []
                        if done:
                            break
                if not done and batch:
                    done = flush(batch)
                if done:
                    break
            if done:
                break
    progress.close()
    if written < target:
        raise RuntimeError(f"Ran out of train files at {written:,}/{target:,} tokens; raise --max-train-files")
    return {"file": TRAIN_BIN, "tokens": written, "last_document_truncated_tokens": truncated,
            "shuffle_window_row_groups": args.shuffle_window,
            "document_order": "numpy default_rng([seed, file_index, window_start]).permutation per window",
            "sources": files, "counts": counts}


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def package_versions() -> dict:
    versions = {"python": sys.version.split()[0]}
    for name in ("numpy", "pyarrow", "tokenizers", "huggingface_hub", "tqdm"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def prepare(args, tok: Tokenizer, tokenizer_path: Path, source) -> dict:
    out = args.out_dir
    stats = {"dev": SplitStats(), "test": SplitStats(), "train": SplitStats()}

    exclusions = None
    if args.benchmark_texts is not None:
        benchmarks = load_benchmark_set(args.benchmark_texts, args.ngram)
        exclusions = Exclusions(benchmarks)
        print(f"benchmark items: {len(benchmarks.items):,} ({benchmarks.short_items:,} shorter than "
              f"{args.ngram} words)", flush=True)

    test_pf = source.open(TEST_FILE)
    heldout_docs = [d for g in range(test_pf.metadata.num_row_groups) for d in row_group_documents(test_pf, g)]
    heldout, protected = build_heldout(heldout_docs, tok, out, args, stats, exclusions)
    del heldout_docs
    print(f"dev: {heldout['dev']['tokens']:,} tokens / {heldout['dev']['documents']:,} docs; "
          f"test: {heldout['test']['tokens']:,} tokens / {heldout['test']['documents']:,} docs; "
          f"protected docs: {protected.documents:,}", flush=True)

    train = write_train(source, tok, out / TRAIN_BIN, protected, args, stats["train"], exclusions)

    metadata = {
        "format_version": FORMAT_VERSION,
        "kind": "track_f_italian_corpus",
        "vocab_size": tok.get_vocab_size(),
        "dtype": "uint16",
        "bos_token_id": tok.token_to_id(BOS_TOKEN),
        "document_delimiter": BOS_TOKEN,
        "tokenizer": {"family": "nanochat", "vocab_size": EXPECTED_VOCAB_SIZE,
                      "local_file": tokenizer_path.name, "sha256": sha256_file(tokenizer_path)},
        "source": {
            "repo_id": REPO_ID, "repo_type": "dataset", "config": CONFIG, "revision": args.revision,
            "card": f"https://huggingface.co/datasets/{REPO_ID}/blob/{args.revision}/README.md",
            "license": "ODC-By 1.0; also subject to the Common Crawl terms of use",
            "heldout_file": TEST_FILE, "heldout_sha256": source.sha256(TEST_FILE),
            "upstream_processing": "FineWeb2 pipeline: trafilatura extraction, GlotLID language ID, "
                                   "global per-language MinHash dedup, FineWeb filters, PII anonymization, FTFY",
            "rehydration": "not applied: each kept document is used at most once",
        },
        "files": {TRAIN_BIN: train["tokens"], DEV_BIN: heldout["dev"]["tokens"], TEST_BIN: heldout["test"]["tokens"]},
        "train_tokens": args.train_tokens,
        "seed": args.seed,
        "splits": {"train": train, "dev": heldout["dev"], "test": heldout["test"],
                   "heldout_selection": {k: heldout[k] for k in ("source_documents", "order", "skipped")}},
        "leakage_protection": {
            "protected_documents": protected.documents,
            "protected_scope": f"every document of {TEST_FILE}, used or not",
            "normalization": "NFKC, lowercase, whitespace collapsed",
            "rules": ["same normalized text", "same normalized URL (scheme/www/case/trailing slash ignored)",
                      f"shares >= {args.near_dup_min_shared} distinct word {args.ngram}-grams, or >= "
                      f"{args.near_dup_min_fraction:.0%} of its own {args.ngram}-grams"],
            "test_vs_dev": "test excludes documents leaking into dev by the same rules",
            "train_internal": "exact normalized-text duplicates dropped",
        },
        "packing": {
            "document_delimiter": BOS_TOKEN,
            "train": "last document truncated so the file holds exactly train_tokens + 1",
            "heldout": "whole documents only; per-document offsets in *_docs.jsonl",
        },
        "tokenizer_stats": {name: s.summary() for name, s in stats.items()},
        "preparation": {"packages": package_versions(), "argv": sys.argv[1:],
                        "encode_batch_size": args.encode_batch_size, "remote_read": args.remote_read},
    }
    if exclusions is not None:
        with (out / EXCLUDED_FILE).open("x", encoding="utf-8") as handle:
            for record in exclusions.records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        benchmarks = exclusions.benchmarks
        metadata["benchmark_decontamination"] = {
            "benchmark_texts": {"file": args.benchmark_texts.name, "sha256": sha256_file(args.benchmark_texts),
                                "items": len(benchmarks.items), "items_per_benchmark": benchmarks.per_benchmark,
                                "items_shorter_than_ngram": benchmarks.short_items,
                                "empty_items": benchmarks.empty_items},
            "rule": f"a document of any split is excluded if it shares one word {args.ngram}-gram with an item of "
                    f">= {args.ngram} words, or contains the whole word sequence of a shorter item "
                    f"(normalization: NFKC, lowercase, words = \\w+)",
            "replacement": "train: next documents of the same seeded stream (exact size kept); "
                           "dev/test: next documents of the official test split",
            "manifest": {"file": EXCLUDED_FILE, "sha256": sha256_file(out / EXCLUDED_FILE)},
            **exclusions.summary(),
        }
    return metadata


def main(argv=None):
    args = parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise ValueError("--revision must be a full 40-character commit SHA, not a branch name")
    for name in ("train_tokens", "dev_tokens", "test_tokens", "encode_batch_size", "ngram",
                 "near_dup_min_shared", "max_train_files", "shuffle_window"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.max_train_files > len(TRAIN_FILES):
        raise ValueError(f"--max-train-files is at most {len(TRAIN_FILES)}")
    if args.benchmark_texts is not None and not args.benchmark_texts.is_file():
        raise FileNotFoundError(f"--benchmark-texts {args.benchmark_texts} does not exist")
    verify_tokenizer_reference(args.tokenizer_json)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    existing = [p.name for p in args.out_dir.iterdir() if p.name != "tokenizer.json"]
    if existing:
        raise FileExistsError(f"{args.out_dir} is not empty ({existing[:3]}); use a fresh output directory")
    cache = args.cache_dir or args.out_dir.parent / ".fineweb2_ita_cache"

    tok, tokenizer_path = load_fixed_nanochat_tokenizer(args.out_dir, local_json=args.tokenizer_json)
    print(f"Source: {REPO_ID} {CONFIG} @ {args.revision[:12]}; "
          f"{'remote read' if args.remote_read else f'cache: {cache}'}", flush=True)
    metadata = prepare(args, tok, tokenizer_path, HubSource(args.revision, cache, args.remote_read))

    with (args.out_dir / "data.sha256").open("w") as handle:
        for name in sorted(metadata["files"]):
            handle.write(f"{sha256_file(args.out_dir / name)}  {name}\n")
    temporary = args.out_dir / "metadata.json.tmp"
    temporary.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, args.out_dir / "metadata.json")
    summary = {"files": metadata["files"], "train_counts": metadata["splits"]["train"]["counts"],
               "heldout_skipped": metadata["splits"]["heldout_selection"]["skipped"],
               "tokenizer_stats": {k: {m: v.get(m) for m in ("documents", "bytes_per_token", "tokens_per_word")}
                                   for k, v in metadata["tokenizer_stats"].items()}}
    if "benchmark_decontamination" in metadata:
        summary["benchmark_decontamination"] = {
            k: metadata["benchmark_decontamination"][k]
            for k in ("excluded_documents", "documents_per_benchmark", "matched_items_per_benchmark")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
