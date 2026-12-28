"""Offline checks of the data_it_v3 notebook: pinned hashes and the comparison with data_it_v2.

Run from the Track F folder:  python -m unittest discover -s kaggle/data_it_v3 -p "test_*.py"
The comparison is tested on real outputs of prepare_italian_data.py (the course-repo test fixture),
prepared once without and once with --benchmark-texts, as data_it_v2 and data_it_v3 are.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
TRACK = HERE.parents[1]
REPO = TRACK / "miniple-challenge"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
import data_it_v3 as N  # noqa: E402

spec = importlib.util.spec_from_file_location("prepare_fixture", REPO / "tests/test_prepare_italian_data.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
P = T.P


RAN_WITH = "run/data_it_v3"   # git tag of the code the notebook ran with; later commits change comments


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_file(name):
    """A file of miniple-challenge/ as it was at RAN_WITH, so the notebook's sha256 pins still match."""
    return subprocess.run(["git", "show", f"{RAN_WITH}:miniple-challenge/{name}"], cwd=REPO,
                          check=True, capture_output=True).stdout


class PinnedHashesTests(unittest.TestCase):
    def test_code_hashes_match_the_committed_files(self):
        for name, digest in N.EXPECTED_SHA256.items():
            self.assertEqual(hashlib.sha256(code_file(name)).hexdigest(), digest, f"update EXPECTED_SHA256 for {name}")

    def test_inputs_are_the_recorded_ones(self):
        self.assertIn(N.TEXTS_SHA256, (TRACK / "kaggle/runs/decon_count_v1/RUN.md").read_text())
        self.assertEqual(sha256(TRACK / "kaggle/runs/data_it_v2/data.sha256"), N.V2_MANIFEST_SHA256)
        v2 = (TRACK / "kaggle/runs/data_it_v2/RUN.md").read_text()
        for option in N.PREPARE_ARGS.split()[::2]:
            self.assertIn(option, v2, "data_it_v3 must use the data_it_v2 settings")
        for value in ("3000000000", "5000000", "1337"):
            self.assertIn(value, N.PREPARE_ARGS)


class ComparisonTests(T.PrepareFixture):
    def ids(self, out, name):
        return N.read_ids(out / name)

    def test_document_hashes_across_chunk_boundaries(self):
        bos = 7
        docs = [[bos, 1, 2], [bos], [bos, 3, 4, 5, 6], [bos, 9]]
        path = self.root / "tiny.bin"
        np.asarray(sum(docs, []), dtype=np.uint16).tofile(path)
        expected = [hashlib.blake2b(np.asarray(d, dtype=np.uint16).tobytes(), digest_size=16).digest() for d in docs]
        for chunk in (1, 2, 3, 100):
            self.assertEqual(N.document_hashes(path, bos, chunk=chunk), expected)

    def test_real_v2_and_v3_outputs_pass_and_tampering_fails(self):
        tok = self.tokenizer(self.root)[0]
        first_dev = self.heldout[int(np.random.default_rng(1337).permutation(len(self.heldout))[0])]
        victim = self.clean[3]
        texts = T.write_items(self.root / "items.jsonl", [
            ("a", " ".join(P._WORD.findall(P.normalize_text(first_dev["text"])))[:200]),
            ("b", " ".join(P._WORD.findall(P.normalize_text(victim["text"]))[5:25]))])
        size = {"--train-tokens": self.clean_tokens(tok) - len(tok.encode(victim["text"]).ids) - 30}
        v2, _, _ = self.run_prepare("v2", **size)
        v3, tok, meta = self.run_prepare("v3", **size, **{"--benchmark-texts": texts})
        excluded = [json.loads(l) for l in (v3 / P.EXCLUDED_FILE).read_text().splitlines()]
        excluded_ids = {r["id"] for r in excluded}
        n_train = sum(r["split"] == "train" for r in excluded)
        self.assertEqual(n_train, 1)
        bos = tok.token_to_id(P.BOS_TOKEN)

        h2, h3 = N.document_hashes(v2 / P.TRAIN_BIN, bos), N.document_hashes(v3 / P.TRAIN_BIN, bos)
        train = N.compare_train(h2, h3, n_train)
        self.assertTrue(train["ok"], train)
        self.assertEqual((train["removed_from_v2"], train["new_documents"]), (1, 1))
        dev = N.compare_dev(self.ids(v2, P.DEV_INDEX), self.ids(v3, P.DEV_INDEX), excluded_ids)
        self.assertTrue(dev["ok"], dev)
        self.assertEqual(dev["removed_from_v2"], 1)

        # Tampering that the comparison must catch.
        swapped = h3[:]
        swapped[0], swapped[1] = swapped[1], swapped[0]
        self.assertFalse(N.compare_train(h2, swapped, n_train)["ok"])
        self.assertFalse(N.compare_train(h2, h3, 0)["ok"], "a removal not explained by exclusions")
        self.assertFalse(N.compare_train(h2, h3[:3] + h3[4:], n_train)["ok"])
        v3_dev = self.ids(v3, P.DEV_INDEX)
        self.assertFalse(N.compare_dev(self.ids(v2, P.DEV_INDEX), v3_dev + [first_dev["id"]], excluded_ids)["ok"])
        self.assertFalse(N.compare_dev(self.ids(v2, P.DEV_INDEX), v3_dev[1:], excluded_ids)["ok"])


class SimulatedNotebookTests(T.PrepareFixture):
    """The whole notebook on the fixture: Kaggle paths moved to a temporary folder, FineWeb2 replaced by the
    fixture parquet files, the collector replaced by a fixed item file; every other step runs as written."""

    def setUp(self):
        super().setUp()
        tok = self.tokenizer(self.root)[0]
        first_dev = self.heldout[int(np.random.default_rng(1337).permutation(len(self.heldout))[0])]
        victim = self.clean[3]
        self.items = T.write_items(self.root / "fixture_items.jsonl", [
            ("a", " ".join(P._WORD.findall(P.normalize_text(first_dev["text"]))[:30])),
            ("b", " ".join(P._WORD.findall(P.normalize_text(victim["text"]))[5:25]))])
        size = self.clean_tokens(tok) - len(tok.encode(victim["text"]).ids) - 30
        self.args = f"--train-tokens {size} --dev-tokens 2000 --test-tokens 2000 --seed 1337 " \
                    "--max-train-files 1 --shuffle-window 2"
        inp = self.root / "input"
        code = inp / "datasets/miniple-trackf-code/miniple-challenge"
        for name in ("scripts/collect_benchmark_texts.py", "tokenizer_utils.py"):
            (code / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / name, code / name)
        (code / "CODE_VERSION.txt").write_text("commit fixture\ntag kaggle-code-test\n")
        v2 = inp / "notebooks/data-it/fineweb2_ita_3b"
        self.prepare_main([str(x) for x in ["--out-dir", v2, *self.args.split()]])
        work = self.root / "working"
        work.mkdir()
        self.commands = []
        self.patches = {"INPUT": inp, "WORK": work, "REPO": self.root / "repo", "OUT": work / "fineweb2_ita_3b_v3",
                        "CACHE": self.root / "cache", "TEXTS": self.root / "texts/benchmark_texts_v1.jsonl",
                        "REPORT": work / "data_it_v3_report.json", "TEXTS_SHA256": sha256(self.items),
                        "V2_MANIFEST_SHA256": sha256(v2 / "data.sha256"), "PREPARE_ARGS": self.args,
                        "EXPECTED_SHA256": {n: sha256(code / n) for n in ("scripts/collect_benchmark_texts.py",
                                                                         "tokenizer_utils.py")},
                        "run": self.fake_run, "report": {"steps": []}}

    def prepare_main(self, argv):
        with patch.object(P, "HubSource", lambda *a, **k: T.FixtureSource(self.files)):
            P.main(argv)

    def fake_run(self, cmd, cwd=None, check=True):
        self.commands.append(cmd)
        if "scripts/collect_benchmark_texts.py --out" in cmd:
            N.TEXTS.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(self.items, N.TEXTS)
        elif " prepare_italian_data.py --out-dir" in cmd:
            self.prepare_main(shlex.split(cmd)[2:])
        elif cmd.startswith("sha256sum -c"):
            for line in (Path(cwd) / "data.sha256").read_text().splitlines():
                digest, name = line.split("  ")
                self.assertEqual(sha256(Path(cwd) / name), digest)

    def run_notebook(self, **extra):
        with patch.multiple(N, **{**self.patches, **extra}):
            N.main()
            return N.report

    def test_full_notebook_flow_passes_every_check(self):
        report = self.run_notebook()
        self.assertTrue(any("--benchmark-texts" in c and self.args in c for c in self.commands), self.commands)
        comparison = report["comparison_with_v2"]
        self.assertTrue(comparison["train_size_equal_v2"])
        self.assertTrue(comparison["dev"]["ok"] and comparison["test"]["ok"] and comparison["train"]["ok"])
        self.assertEqual(comparison["train"]["removed_from_v2"], 1)
        self.assertEqual(report["benchmark_decontamination"]["excluded_documents"], {"heldout_source": 1, "train": 1})
        saved = json.loads(self.patches["REPORT"].read_text())
        self.assertEqual(saved["comparison_with_v2"], comparison)
        self.assertTrue((self.patches["WORK"] / "CODE_VERSION.txt").exists())
        self.assertTrue((self.patches["OUT"] / P.EXCLUDED_FILE).exists())

    def test_stops_before_preparing_on_wrong_inputs(self):
        for extra, message in (({"TEXTS_SHA256": "0" * 64}, "Benchmark texts differ"),
                               ({"V2_MANIFEST_SHA256": "0" * 64}, "not the recorded one"),
                               ({"EXPECTED_SHA256": {"tokenizer_utils.py": "0" * 64}}, "Stale code")):
            shutil.rmtree(self.patches["REPO"], ignore_errors=True)
            with self.subTest(message), self.assertRaisesRegex(SystemExit, message):
                self.run_notebook(**extra)
            self.assertFalse(any(" prepare_italian_data.py --out-dir" in c for c in self.commands))


if __name__ == "__main__":
    unittest.main()
