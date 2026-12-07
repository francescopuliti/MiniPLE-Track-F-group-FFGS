"""Offline checks for prepare_italian_data.py: tiny parquet fixtures, real frozen tokenizer, no Hub access."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import prepare_italian_data as P
from tokenizer_utils import load_fixed_nanochat_tokenizer

TOKENIZER = ROOT / "baselines/validation/tokenizer.json"
WORDS = ("casa città perché è più già così però università caffè libertà qualità "
         "il la lo gli le un una di da in con su per tra fra che non sono era "
         "molto bene sempre oggi domani ieri strada mare monte fiume lago bosco "
         "pane vino olio sale tempo lavoro scuola amico madre padre figlio sole "
         "luna stella cielo terra fuoco acqua vento neve pioggia nuvola giorno notte").split()


class _SilentProgress:
    def __init__(self, *args, **kwargs):
        pass

    def update(self, n):
        pass

    def close(self):
        pass


class FixtureSource:
    """Stands in for HubSource: maps Hub paths to local parquet files."""

    def __init__(self, files):
        self.files = files

    def sha256(self, path):
        return hashlib.sha256(self.files[path].read_bytes()).hexdigest()

    def open(self, path):
        return pq.ParquetFile(self.files[path])


def make_text(rng, words=120):
    sentences = []
    while sum(len(s.split()) for s in sentences) < words:
        sentences.append(" ".join(rng.choice(WORDS, 12)).capitalize() + ".")
    return " ".join(sentences) + " Fine 🙂"


def doc(doc_id, text, url):
    return {"text": text, "id": doc_id, "url": url, "dump": "CC-MAIN-2024-10", "date": "2024-03-01T00:00:00Z"}


def write_parquet(path, rows, row_group_size):
    table = pa.Table.from_pylist(rows, schema=pa.schema([(c, pa.string()) for c in P.COLUMNS]))
    pq.write_table(table, path, row_group_size=row_group_size)
    return path


def split_documents(arr, bos):
    starts = np.flatnonzero(arr == bos)
    ends = list(starts[1:]) + [arr.size]
    return [arr[s + 1:e] for s, e in zip(starts, ends)]


class PrepareFixture(unittest.TestCase):
    """Tiny held-out and train sources with disguised leaks; no tests of its own."""

    def setUp(self):
        progress = patch.object(P, "tqdm", _SilentProgress)
        progress.start()
        self.addCleanup(progress.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        rng = np.random.default_rng(0)

        # Held-out source: 40 distinct documents.
        self.heldout = [doc(f"h{i}", make_text(rng), f"https://www.sito-{i}.it/pagina/") for i in range(40)]

        # Leaks of held-out documents, disguised the way the filters must still catch.
        self.leaks = {
            "exact": [doc(f"exact{i}", "  " + self.heldout[i]["text"].upper().replace(" ", "   ") + "\n", "")
                      for i in range(0, 5)],
            "url": [doc(f"url{i}", make_text(rng), f"http://sito-{i}.it/pagina") for i in range(5, 8)],
            "near": [doc(f"near{i}", self.heldout[i]["text"] + " Una frase aggiunta in fondo al testo.", "")
                     for i in range(8, 13)],
        }
        self.clean = [doc(f"t{i}", make_text(rng), f"https://altro-{i}.it/") for i in range(40)]
        train_rows = self.clean + [d for group in self.leaks.values() for d in group]
        order = rng.permutation(len(train_rows))
        train_rows = [train_rows[i] for i in order]

        self.files = {
            P.TEST_FILE: write_parquet(self.root / "test.parquet", self.heldout, 8),
            P.TRAIN_FILES[0]: write_parquet(self.root / "train0.parquet", train_rows, 4),
        }

    def tokenizer(self, out):
        return load_fixed_nanochat_tokenizer(out, local_json=TOKENIZER)

    def clean_tokens(self, tok):
        return sum(len(tok.encode(d["text"], add_special_tokens=False).ids) + 1 for d in self.clean)

    def run_prepare(self, name, **overrides):
        out = self.root / name
        out.mkdir()
        tok, tok_path = self.tokenizer(out)
        options = {"--dev-tokens": 2000, "--test-tokens": 2000, "--max-train-files": 1, "--shuffle-window": 2,
                   "--train-tokens": self.clean_tokens(tok) - 1}
        options.update(overrides)
        argv = ["--out-dir", str(out)] + [str(x) for kv in options.items() for x in kv]
        metadata = P.prepare(P.parse_args(argv), tok, tok_path, FixtureSource(self.files))
        return out, tok, metadata


class PrepareItalianDataTests(PrepareFixture):
    def test_heldout_round_trip_and_document_layout(self):
        out, tok, metadata = self.run_prepare("prep")
        bos = tok.token_to_id(P.BOS_TOKEN)
        source = {d["id"]: d["text"] for d in self.heldout}
        for split, bin_name, index_name in (("dev", P.DEV_BIN, P.DEV_INDEX), ("test", P.TEST_BIN, P.TEST_INDEX)):
            arr = np.fromfile(out / bin_name, dtype=np.uint16)
            entries = [__import__("json").loads(line) for line in (out / index_name).read_text().splitlines()]
            self.assertEqual(arr.size, metadata["files"][bin_name])
            self.assertEqual(entries[-1]["offset"] + entries[-1]["tokens"], arr.size)
            self.assertEqual(int((arr == bos).sum()), len(entries))
            for e in entries:
                chunk = arr[e["offset"]:e["offset"] + e["tokens"]]
                self.assertEqual(chunk[0], bos)
                self.assertEqual(tok.decode(chunk[1:].tolist(), skip_special_tokens=False), source[e["id"]],
                                 f"{split} document {e['id']} does not decode to its source text")
                self.assertEqual(e["utf8_bytes"], len(source[e["id"]].encode("utf-8")))
            self.assertGreaterEqual(arr.size, 2000)

    def test_train_has_exact_size_no_leaks_and_every_clean_document(self):
        out, tok, metadata = self.run_prepare("prep")
        arr = np.fromfile(out / P.TRAIN_BIN, dtype=np.uint16)
        self.assertEqual(arr.size, metadata["train_tokens"] + 1)
        texts = [tok.decode(d.tolist(), skip_special_tokens=False)
                 for d in split_documents(arr, tok.token_to_id(P.BOS_TOKEN))]
        self.assertEqual(sorted(texts), sorted(d["text"] for d in self.clean))
        leaked = {d["text"] for group in self.leaks.values() for d in group}
        self.assertFalse(leaked & set(texts))

        counts = metadata["splits"]["train"]["counts"]
        self.assertGreaterEqual(counts["dropped_exact_text_of_heldout"], 1)
        self.assertGreaterEqual(counts["dropped_url_of_heldout"], 1)
        self.assertGreaterEqual(counts["dropped_near_duplicate_of_heldout"], 1)
        # Leaks of held-out documents that ended up in neither dev nor test are protected too.
        used = {e for name in (P.DEV_INDEX, P.TEST_INDEX)
                for e in (__import__("json").loads(l)["id"] for l in (out / name).read_text().splitlines())}
        self.assertTrue({f"h{i}" for i in range(13)} - used, "fixture should leak some unused held-out docs")

    def test_dev_and_test_are_disjoint_and_not_near_duplicates(self):
        # Pair every held-out document with a near copy so pairs must straddle dev/test.
        self.heldout = self.heldout[:20] + [
            doc(f"copy{i}", d["text"] + " Una riga in più.", f"https://copia-{i}.it/") for i, d in enumerate(self.heldout[:20])]
        self.files[P.TEST_FILE] = write_parquet(self.root / "pairs.parquet", self.heldout, 8)
        out, tok, metadata = self.run_prepare("prep")
        load = lambda name: [__import__("json").loads(l)["id"] for l in (out / name).read_text().splitlines()]
        dev_ids, test_ids = set(load(P.DEV_INDEX)), set(load(P.TEST_INDEX))
        self.assertFalse(dev_ids & test_ids)
        base = lambda i: i.replace("copy", "h")
        self.assertFalse({base(i) for i in dev_ids} & {base(i) for i in test_ids},
                         "a document and its near copy were split between dev and test")
        self.assertGreaterEqual(metadata["splits"]["heldout_selection"]["skipped"]["test_leaks_into_dev"]
                                .get("near_duplicate", 0), 1)

    def test_same_seed_reproduces_bytes_and_other_seed_changes_order(self):
        first, _, _ = self.run_prepare("a")
        second, _, _ = self.run_prepare("b")
        other, _, _ = self.run_prepare("c", **{"--seed": 1338})
        for name in (P.TRAIN_BIN, P.DEV_BIN, P.TEST_BIN):
            self.assertEqual((first / name).read_bytes(), (second / name).read_bytes(), name)
        self.assertNotEqual((first / P.TRAIN_BIN).read_bytes(), (other / P.TRAIN_BIN).read_bytes())

    def test_train_order_is_shuffled_across_row_groups(self):
        out, tok, _ = self.run_prepare("prep")
        rows = pq.read_table(self.files[P.TRAIN_FILES[0]]).to_pylist()
        group_of = {r["text"]: i // 4 for i, r in enumerate(rows)}
        arr = np.fromfile(out / P.TRAIN_BIN, dtype=np.uint16)
        groups = [group_of[tok.decode(d.tolist(), skip_special_tokens=False)]
                  for d in split_documents(arr, tok.token_to_id(P.BOS_TOKEN))]
        self.assertNotEqual(groups, sorted(groups), "train documents follow the source row-group order")
        self.assertNotEqual(groups[0], 0)

    def test_duplicate_keys_and_near_duplicate_rule(self):
        self.assertEqual(P.url_key("HTTPS://www.Sito.it/a/"), P.url_key("http://sito.it/a"))
        self.assertNotEqual(P.url_key("https://sito.it/a?p=1"), P.url_key("https://sito.it/a?p=2"))
        self.assertEqual(P.url_key(None), "")
        self.assertEqual(P.text_key(P.normalize_text("Ciao  MONDO\n")), P.text_key(P.normalize_text("ciao mondo")))
        self.assertTrue(P.is_near_duplicate(50, 1000, 50, 0.5))
        self.assertTrue(P.is_near_duplicate(10, 20, 50, 0.5))
        self.assertFalse(P.is_near_duplicate(49, 1000, 50, 0.5))
        self.assertFalse(P.is_near_duplicate(0, 0, 50, 0.5))

    def test_cli_rejects_moving_revision_and_reused_directory_before_hub_access(self):
        out = self.root / "cli"
        with patch.object(P, "HubSource", side_effect=AssertionError("Hub must not be contacted")):
            with self.assertRaisesRegex(ValueError, "40-character"):
                P.main(["--out-dir", str(out), "--revision", "main"])
            out.mkdir()
            (out / "metadata.json").write_text("{}")
            with self.assertRaises(FileExistsError):
                P.main(["--out-dir", str(out)])


def write_items(path, items):
    """Benchmark items in the format of scripts/collect_benchmark_texts.py."""
    with path.open("w", encoding="utf-8") as handle:
        for i, (name, text) in enumerate(items):
            handle.write(__import__("json").dumps({"benchmark": name, "index": i, "text": text}) + "\n")
    return path


def contains(sequence, part):
    return any(sequence[i:i + len(part)] == part for i in range(len(sequence) - len(part) + 1))


class BenchmarkDecontaminationTests(PrepareFixture):
    """--benchmark-texts: documents containing a benchmark item leave every split (templates/PROPOSAL.md)."""

    def words(self, text):
        return P._WORD.findall(P.normalize_text(text))

    def test_match_rule_on_word_sequences(self):
        text = self.clean[0]["text"]
        w = self.words(text)
        items = [
            {"benchmark": "long", "index": 0, "text": " ".join(w[20:33])},                     # 13 shared words
            {"benchmark": "twelve", "index": 1, "text": "zebra " + " ".join(w[40:52]) + " zebra"},  # only 12
            {"benchmark": "short", "index": 2, "text": " ".join(w[60:63]).upper() + "!"},     # whole short item
            {"benchmark": "scattered", "index": 3, "text": f"{w[70]} {w[72]} {w[74]}"},      # not contiguous
            {"benchmark": "empty", "index": 4, "text": " ... "},
        ]
        found = P.BenchmarkSet(items, 13)
        hits = {items[i]["benchmark"] for i in found.matches(P.normalize_text(text))}
        self.assertIn("long", hits)
        self.assertIn("short", hits)
        self.assertNotIn("twelve", hits)
        self.assertNotIn("empty", hits)
        self.assertEqual(found.short_items, 2)
        self.assertEqual(found.empty_items, 1)
        if not contains(w, [w[70], w[72], w[74]]):
            self.assertNotIn("scattered", hits)
        # One item found in two documents: two excluded documents, one matched item.
        exclusions = P.Exclusions(found)
        for doc_id in ("a", "b"):
            self.assertTrue(exclusions.check({"id": doc_id}, P.normalize_text(text), "train"))
        self.assertFalse(exclusions.check({"id": "c"}, "testo pulito", "train"))
        summary = exclusions.summary()
        self.assertEqual(summary["excluded_documents"], {"train": 2})
        self.assertEqual(summary["documents_per_benchmark"], {"long": 2, "short": 2})
        self.assertEqual(summary["matched_items_per_benchmark"], {"long": 1, "short": 1})
        # Case, punctuation and either apostrophe are ignored: words are \w+ on both sides.
        apostrophe = P.BenchmarkSet([{"benchmark": "a", "index": 0, "text": "Dell'anno, PROSSIMO"}], 13)
        self.assertEqual(apostrophe.matches(P.normalize_text("Il bilancio dell’anno prossimo")), [0])
        self.assertEqual(apostrophe.matches(P.normalize_text("Il bilancio dell'anno prossimo.")), [0])
        self.assertEqual(apostrophe.matches(P.normalize_text("Il bilancio dell'anno scorso.")), [])

    def test_matches_agree_with_brute_force(self):
        rng = np.random.default_rng(3)
        vocabulary = WORDS[:12]          # small vocabulary: many accidental partial overlaps
        docs = [" ".join(rng.choice(vocabulary, int(rng.integers(0, 60)))) for _ in range(60)]
        items = []
        for i in range(80):
            if i % 2:
                source = self.words(docs[int(rng.integers(len(docs)))])
                start = int(rng.integers(0, max(1, len(source))))
                part = source[start:start + int(rng.integers(1, 20))]
            else:
                part = list(rng.choice(vocabulary, int(rng.integers(1, 20))))
            items.append({"benchmark": "x", "index": i, "text": " ".join(part)})
        for n in (13, 4):
            found = P.BenchmarkSet(items, n)
            for text in docs:
                w = self.words(text)
                expected = []
                for i, item in enumerate(items):
                    iw = self.words(item["text"])
                    if not iw:
                        continue
                    if len(iw) < n:
                        hit = contains(w, iw)
                    else:
                        hit = any(contains(w, iw[j:j + n]) for j in range(len(iw) - n + 1))
                    if hit:
                        expected.append(i)
                self.assertEqual(found.matches(P.normalize_text(text)), expected, (n, text))

    def test_contaminated_documents_leave_every_split_and_sizes_hold(self):
        tok = self.tokenizer(self.root)[0]
        first_dev = self.heldout[int(np.random.default_rng(1337).permutation(len(self.heldout))[0])]
        victim = self.clean[3]
        texts = write_items(self.root / "items.jsonl", [
            ("evalita_sa", " ".join(self.words(first_dev["text"])[30:50])),
            ("xcopa_it", " ".join(self.words(victim["text"])[5:25])),
            ("arc_challenge_it", "nessun documento contiene questa frase inventata"),
        ])
        victim_tokens = len(tok.encode(victim["text"], add_special_tokens=False).ids) + 1
        out, tok, metadata = self.run_prepare(
            "decon", **{"--benchmark-texts": texts, "--train-tokens": self.clean_tokens(tok) - victim_tokens - 1})

        load = lambda name: [__import__("json").loads(l)["id"] for l in (out / name).read_text().splitlines()]
        heldout_ids = set(load(P.DEV_INDEX)) | set(load(P.TEST_INDEX))
        self.assertNotIn(first_dev["id"], heldout_ids)
        for name in (P.DEV_BIN, P.TEST_BIN):
            self.assertGreaterEqual(np.fromfile(out / name, dtype=np.uint16).size, 2000)

        arr = np.fromfile(out / P.TRAIN_BIN, dtype=np.uint16)
        self.assertEqual(arr.size, metadata["train_tokens"] + 1)
        train_texts = [tok.decode(d.tolist(), skip_special_tokens=False)
                       for d in split_documents(arr, tok.token_to_id(P.BOS_TOKEN))]
        self.assertEqual(sorted(train_texts), sorted(d["text"] for d in self.clean if d is not victim))

        manifest = [__import__("json").loads(l) for l in (out / P.EXCLUDED_FILE).read_text().splitlines()]
        self.assertEqual({(r["split"], r["id"]) for r in manifest},
                         {("heldout_source", first_dev["id"]), ("train", victim["id"])})
        self.assertEqual(metadata["splits"]["train"]["counts"]["dropped_benchmark_match"], 1)
        self.assertEqual(metadata["splits"]["heldout_selection"]["skipped"]["benchmark_match"], 1)
        report = metadata["benchmark_decontamination"]
        self.assertEqual(report["excluded_documents"], {"heldout_source": 1, "train": 1})
        self.assertEqual(report["matched_items_per_benchmark"], {"evalita_sa": 1, "xcopa_it": 1})
        self.assertEqual(report["benchmark_texts"]["items"], 3)
        self.assertEqual(report["benchmark_texts"]["sha256"], hashlib.sha256(texts.read_bytes()).hexdigest())
        self.assertEqual(report["manifest"]["sha256"],
                         hashlib.sha256((out / P.EXCLUDED_FILE).read_bytes()).hexdigest())

        again, _, _ = self.run_prepare(
            "decon2", **{"--benchmark-texts": texts, "--train-tokens": self.clean_tokens(tok) - victim_tokens - 1})
        for name in (P.TRAIN_BIN, P.DEV_BIN, P.TEST_BIN, P.DEV_INDEX, P.TEST_INDEX, P.EXCLUDED_FILE):
            self.assertEqual((out / name).read_bytes(), (again / name).read_bytes(), name)

    def test_heldout_copies_of_an_excluded_document_stay_out(self):
        order = np.random.default_rng(1337).permutation(len(self.heldout))
        first, later = self.heldout[int(order[0])], self.heldout[int(order[1])]
        # A page with the URL of the first dev document: a duplicate without the option, so it must stay
        # out with it too, even if its text holds no benchmark item.
        self.heldout[int(order[1])] = {**later, "url": first["url"]}
        self.files[P.TEST_FILE] = write_parquet(self.root / "same_url.parquet", self.heldout, 8)
        texts = write_items(self.root / "items.jsonl", [("x", " ".join(self.words(first["text"])[10:30]))])
        plain, _, _ = self.run_prepare("plain")
        checked, _, meta = self.run_prepare("checked", **{"--benchmark-texts": texts})
        load = lambda out, name: [__import__("json").loads(l)["id"] for l in (out / name).read_text().splitlines()]
        plain_dev, checked_dev = load(plain, P.DEV_INDEX), load(checked, P.DEV_INDEX)
        self.assertNotIn(later["id"], plain_dev + load(plain, P.TEST_INDEX))
        self.assertNotIn(later["id"], checked_dev + load(checked, P.TEST_INDEX))
        kept = [i for i in plain_dev if i != first["id"]]
        self.assertEqual(checked_dev[:len(kept)], kept)
        self.assertEqual(meta["benchmark_decontamination"]["excluded_documents"], {"heldout_source": 1})

    def test_items_matching_nothing_leave_the_output_unchanged(self):
        plain, _, plain_meta = self.run_prepare("plain")
        texts = write_items(self.root / "none.jsonl", [("x", "frase inventata che non compare in nessun testo")])
        checked, _, checked_meta = self.run_prepare("checked", **{"--benchmark-texts": texts})
        for name in (P.TRAIN_BIN, P.DEV_BIN, P.TEST_BIN, P.DEV_INDEX, P.TEST_INDEX):
            self.assertEqual((plain / name).read_bytes(), (checked / name).read_bytes(), name)
        self.assertFalse((plain / P.EXCLUDED_FILE).exists())
        self.assertNotIn("benchmark_decontamination", plain_meta)
        self.assertNotIn("dropped_benchmark_match", plain_meta["splits"]["train"]["counts"])
        self.assertEqual((checked / P.EXCLUDED_FILE).read_bytes(), b"")
        self.assertEqual(checked_meta["benchmark_decontamination"]["excluded_documents"], {})

    def test_cli_rejects_missing_or_malformed_benchmark_texts(self):
        with patch.object(P, "HubSource", side_effect=AssertionError("Hub must not be contacted")):
            with self.assertRaises(FileNotFoundError):
                P.main(["--out-dir", str(self.root / "cli"), "--benchmark-texts", str(self.root / "missing.jsonl")])
        bad = self.root / "bad.jsonl"
        bad.write_text('{"benchmark": "x", "text": "manca index"}\n')
        with self.assertRaisesRegex(ValueError, "benchmark, index and text"):
            P.load_benchmark_set(bad, 13)
        (self.root / "empty.jsonl").write_text("\n")
        with self.assertRaisesRegex(ValueError, "no benchmark items"):
            P.load_benchmark_set(self.root / "empty.jsonl", 13)


if __name__ == "__main__":
    unittest.main()
