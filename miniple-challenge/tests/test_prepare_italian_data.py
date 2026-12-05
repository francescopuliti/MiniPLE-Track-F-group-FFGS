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


class PrepareItalianDataTests(unittest.TestCase):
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

    # ------------------------------------------------------------------ #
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


if __name__ == "__main__":
    unittest.main()
