"""CPU checks for scripts/evaluate_it_benchmarks.py (offline: tiny model, small local fake tasks).

1. the fixed list: benchmarks, revisions and question counts as in PROPOSAL.md and the decontamination
   collector; the 41 harness tasks exist and get the pinned revision; the main metrics decided on 9 December;
2. the pieces: gold answers, fingerprints, standard errors, chance levels, the dataset check;
3. the whole script on fake tasks: it stops before scoring on wrong datasets; records, recomputed metrics,
   Evalita-style mean and best prompt, MultiBLiMP fields, quick-check marking, no overwriting.
"""
from dataclasses import asdict
import gzip
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import MiniPLE, MiniPLEConfig

HAVE_LM_EVAL = importlib.util.find_spec("lm_eval") is not None
TOKENIZER_DIR = ROOT / "baselines/validation"
PROPOSAL = ROOT / "templates/PROPOSAL.md"   # kept off the Kaggle copy (kaggle/sync_code.sh): names and IDs


def load_script():
    spec = importlib.util.spec_from_file_location("evaluate_it_benchmarks", ROOT / "scripts/evaluate_it_benchmarks.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module          # needed by dataclasses while the module executes
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(HAVE_LM_EVAL, "lm_eval not installed (pip install -r requirements-eval.txt)")
class FixedListTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.M = load_script()

    def test_benchmarks_match_the_collector(self):
        spec = importlib.util.spec_from_file_location("collect_benchmark_texts",
                                                      ROOT / "scripts/collect_benchmark_texts.py")
        C = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = C
        spec.loader.exec_module(C)
        M = self.M
        self.assertEqual([(b.name, b.dataset, b.revision) for b in M.BENCHMARKS],
                         [(s.name, s.path, s.revision) for s in C.SPECS])
        counts = {"evalita_te": 400, "evalita_sa": 2000, "evalita_wic": 500, "evalita_hs": 1763, "evalita_at": 500,
                  "evalita_faq": 401, "multiblimp_ita": 2999, "global_piqa_ita": 100, "xcopa_it": 500,
                  "hellaswag_it": 9193, "arc_challenge_it": 1169}
        for bench in M.BENCHMARKS:
            self.assertEqual(bench.questions, counts[bench.name])
        self.assertEqual(sum(len(b.tasks) for b in M.BENCHMARKS), 41)
        self.assertEqual(list(M.FINGERPRINTS), [t for b in M.BENCHMARKS for t in b.tasks])
        for name, value in M.FINGERPRINTS.items():
            self.assertRegex(value or "", r"^[0-9a-f]{64}$", name)

    @unittest.skipUnless(PROPOSAL.exists(), "templates/PROPOSAL.md is not shipped to Kaggle (personal data)")
    def test_revisions_are_the_ones_in_the_proposal(self):
        proposal = PROPOSAL.read_text()
        for bench in self.M.BENCHMARKS:
            self.assertIn(f"`{bench.dataset}` @ `{bench.revision}`", proposal, bench.name)

    def test_main_metrics_and_kinds_are_the_ones_decided(self):
        main = {b.name: (b.main_metric, b.kind) for b in self.M.BENCHMARKS}
        self.assertEqual(main, {
            "evalita_te": ("acc", "native"), "evalita_sa": ("f1", "native"), "evalita_wic": ("f1", "native"),
            "evalita_hs": ("f1", "native"), "evalita_at": ("acc", "native"), "evalita_faq": ("acc", "native"),
            "multiblimp_ita": ("acc", "native"), "global_piqa_ita": ("acc", "native"),
            "xcopa_it": ("acc", "translated"), "hellaswag_it": ("acc_norm", "translated"),
            "arc_challenge_it": ("acc_norm", "translated")})

    def test_harness_tasks_exist_and_get_the_pinned_revision(self):
        from lm_eval.tasks import TaskManager
        M = self.M
        configs = M.task_configs(M.BENCHMARKS, TaskManager())
        by_name = {c["task"]: c for c in configs}
        self.assertEqual(list(by_name), [t for b in M.BENCHMARKS for t in b.tasks])
        for bench in M.BENCHMARKS:
            for name in bench.tasks:
                config = by_name[name]
                self.assertEqual(config["dataset_path"], bench.dataset, name)
                self.assertEqual(config["dataset_kwargs"]["revision"], bench.revision, name)
                self.assertEqual(config["output_type"], "multiple_choice", name)
                metrics = [m["metric"] for m in config["metric_list"]]
                self.assertIn(bench.main_metric, metrics, name)


@unittest.skipUnless(HAVE_LM_EVAL, "lm_eval not installed (pip install -r requirements-eval.txt)")
class PieceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.M = load_script()

    def test_gold_index(self):
        g = self.M.gold_index
        self.assertEqual(g(1, ["a", "b"]), 1)
        self.assertEqual(g(np.int64(0), ["a", "b"]), 0)
        self.assertEqual(g("b", ["a", "b", "c"]), 1)
        self.assertEqual(g("1", ["1", "0"]), 0)          # text is matched against the options, as in the harness
        for bad in (2, -1, "z", "2", True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                g(bad, ["a", "b"])

    def test_record_choices_use_characters_and_bytes_as_the_harness(self):
        # Option 0 has accented letters: per character it loses, per byte it wins.
        class Task:
            class config:
                task = "evalita-mp_xx_prompt-3"

            @staticmethod
            def doc_to_choice(doc):
                return ["è è è è", "ab"]

        sample = {"doc": {}, "doc_id": 4, "target": 1, "filtered_resps": [(-10.0, False), (-2.5, False)],
                  "acc": 1.0, "doc_hash": "d", "prompt_hash": "p"}
        bench = self.M.Benchmark("evalita_xx", ("evalita-mp_xx_prompt-3",), "x", "r", 1, "acc", "native")
        record = self.M.make_record(Task, bench, sample)
        self.assertEqual((record["length"], record["byte_length"]), ([7, 2], [11, 2]))
        self.assertEqual((record["pred"], record["pred_norm"], record["pred_byte"]), (1, 1, 0))
        self.assertEqual((record["gold"], record["prompt"], record["doc_id"]), (1, 3, 4))
        self.assertEqual(record["metrics"], {"acc": 1.0})
        self.assertNotIn("item", record)

    def test_fingerprint_sees_content_and_order(self):
        f = self.M.content_fingerprint
        docs = [{"q": "uno", "a": 1}, {"q": "due", "a": 0}]
        self.assertEqual(f(docs), f([{"a": 1, "q": "uno"}, {"a": 0, "q": "due"}]))   # key order is irrelevant
        self.assertNotEqual(f(docs), f(docs[::-1]))
        self.assertNotEqual(f(docs), f([{"q": "uno", "a": 1}, {"q": "due.", "a": 0}]))

    def test_fingerprint_ignores_last_digit_noise_only(self):
        f = self.M.content_fingerprint
        # the same decimal text read by pandas 3.1.2 and 2.3.3 (MultiBLiMP sample_weight, bench_it_check_v2)
        mac, kaggle = [{"w": 9.092501616849687e-08, "s": "x"}], [{"w": 9.092501616849688e-08, "s": "x"}]
        self.assertEqual(f(mac), f(kaggle))
        self.assertEqual(f([{"w": np.float32(0.5), "l": [0.1 + 0.2]}]), f([{"w": 0.5, "l": [0.3]}]))
        self.assertNotEqual(f(mac), f([{"w": 9.0925016168e-08, "s": "x"}]))       # a real change, 11th digit
        self.assertNotEqual(f(mac), f([{"w": 9.092501616849687e-08, "s": "y"}]))
        self.assertNotEqual(f([{"a": 1}]), f([{"a": 1.5}]))

    def test_standard_errors_and_chance(self):
        M = self.M
        self.assertAlmostEqual(M.mean_stderr([1.0] * 50 + [0.0] * 50), 0.0502519, places=6)
        from sklearn.metrics import f1_score
        items = [(i % 2, (i // 3) % 2) for i in range(60)]
        aggregate = lambda xs: f1_score(*zip(*xs))
        first = M.bootstrap_stderr(items, aggregate)
        self.assertEqual(first, M.bootstrap_stderr(items, aggregate))           # seeded
        self.assertTrue(0.02 < first < 0.2, first)
        records = [{"gold": i % 4, "loglik": [0.0] * 4} for i in range(400)]
        self.assertAlmostEqual(M.chance_level(records, "acc", None), 0.25, delta=0.01)
        two = [{"gold": i % 2, "loglik": [0.0] * 2} for i in range(400)]
        self.assertAlmostEqual(M.chance_level(two, "f1", aggregate), 0.5, delta=0.02)


# --------------------------------------------------------------------------- #
# The whole script on small local fake tasks
# --------------------------------------------------------------------------- #

EVALITA_DOCS = [{"text": t, "label": l} for t, l in [
    ("Che bella giornata oggi", 1), ("Il treno è in ritardo", 0), ("Ottima cena con gli amici", 1),
    ("Piove di nuovo", 0), ("Ho vinto la partita", 1), ("Il negozio è chiuso", 0), ("Bel film", 1)]]
BLIMP_DOCS = [{"sen": s, "wrong_sen": w, "phenomenon": p, "feature_vals": f, "distance": "1",
               "has_attractors": "False", "metadata": "{'sent_id': 'fake-%d', 'text': '%s'}" % (i, s)}
              for i, (s, w, p, f) in enumerate([
                  ("I ragazzi giocano.", "I ragazzi gioca.", "SV-#", "PL -> SG"),
                  ("La casa è grande.", "La casa sono grande.", "SV-#", "SG -> PL"),
                  ("Noi andiamo a casa.", "Noi vanno a casa.", "SV-P", "1 -> 3"),
                  ("Le ragazze sono arrivate.", "Le ragazze sono arrivati.", "SP-G", "Fem -> Masc")])]
FAQ_DOCS = [{"question": q, "A": a, "B": b, "C": c, "correct": k} for q, a, b, c, k in [
    ("Dove si paga?", "In banca", "Allo sportello del comune in piazza", "Online", "B"),
    ("Quando apre?", "Alle nove", "Mai", "Il lunedì mattina presto", "A"),
    ("Chi risponde?", "Il tecnico", "Nessuno", "Un operatore del servizio clienti", "C"),
    ("Quanto costa?", "Dieci euro", "Niente", "Dipende dal consumo", "A"),
    ("Serve un documento?", "Sì", "No", "Solo la carta d'identità valida", "C")]]


def write_jsonl(path, docs):
    path.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs))
    return path


@unittest.skipUnless(HAVE_LM_EVAL, "lm_eval not installed (pip install -r requirements-eval.txt)")
class ScriptFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.M = load_script()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, self.tmp)
        M = self.M

        def local(name, docs):
            return {"dataset_path": "json", "test_split": "train",
                    "dataset_kwargs": {"data_files": {"train": str(write_jsonl(self.tmp / f"{name}.jsonl", docs))},
                                       "cache_dir": str(self.tmp / "hf_cache")},
                    "output_type": "multiple_choice", "metadata": {"version": 1}}

        self.configs = {
            "evalita-mp_fake_prompt-1": {**local("evalita", EVALITA_DOCS), "task": "evalita-mp_fake_prompt-1",
                                         "doc_to_text": "Il sentiment di '{{text}}' è positivo?",
                                         "doc_to_choice": ["No", "Sì"], "doc_to_target": "label",
                                         "metric_list": [{"metric": "f1", "aggregation": "f1", "higher_is_better": True}]},
            "evalita-mp_fake_prompt-2": {**local("evalita", EVALITA_DOCS), "task": "evalita-mp_fake_prompt-2",
                                         "doc_to_text": "Tweet: '{{text}}'. A: positivo, B: negativo. Risposta:",
                                         "doc_to_choice": ["B", "A"], "doc_to_target": "label",
                                         "metric_list": [{"metric": "f1", "aggregation": "f1", "higher_is_better": True}]},
            "fake_multiblimp": {**local("blimp", BLIMP_DOCS), "task": "fake_multiblimp", "doc_to_text": "",
                                "doc_to_choice": "{{[sen,wrong_sen]}}", "doc_to_target": 0, "target_delimiter": "",
                                "metric_list": [{"metric": "acc"}, {"metric": "acc_norm"}]},
            "fake_faq": {**local("faq", FAQ_DOCS), "task": "fake_faq", "doc_to_text": "Domanda: {{question}}\nRisposta:",
                         "doc_to_choice": "{{[A,B,C]}}",
                         "doc_to_target": "{{A if correct == 'A' else B if correct == 'B' else C}}",
                         "metric_list": [{"metric": "acc"}, {"metric": "acc_norm"}, {"metric": "acc_bytes"}]},
        }
        self.benchmarks = (
            M.Benchmark("evalita_fake", ("evalita-mp_fake_prompt-1", "evalita-mp_fake_prompt-2"), "local", "r1",
                        len(EVALITA_DOCS), "f1", "native"),
            M.Benchmark("multiblimp_ita", ("fake_multiblimp",), "local", "r2", len(BLIMP_DOCS), "acc", "native"),
            M.Benchmark("fake_faq", ("fake_faq",), "local", "r3", len(FAQ_DOCS), "acc_norm", "translated"),
        )
        self.ckpt = self.tmp / "tiny.pt"
        torch.manual_seed(1337)
        cfg = MiniPLEConfig(vocab_size=32768, max_seq_len=64, n_layers=1, d_model=8, d_ff=16, n_heads=2,
                            n_kv_heads=1, head_dim=4, local_window=4, attention_pattern="G", ple_dim=4,
                            attn_backend="sdpa", loss_backend="chunked")
        torch.save({"model_config": asdict(cfg), "model": MiniPLE(cfg).eval().state_dict(), "step": 4}, self.ckpt)
        with self.patched():
            found = M.main(["--fingerprints-only"])
        self.fingerprints = {name: v["fingerprint"] for name, v in found.items()}
        self.assertEqual({v["questions"] for v in found.values()}, {len(EVALITA_DOCS), len(BLIMP_DOCS), len(FAQ_DOCS)})

    def patched(self, fingerprints=None):
        configs = self.configs
        stack = __import__("contextlib").ExitStack()
        stack.enter_context(patch.object(self.M, "BENCHMARKS", self.benchmarks))
        stack.enter_context(patch.object(self.M, "task_configs",
                                         lambda benchmarks, manager: [configs[t] for b in benchmarks for t in b.tasks]))
        stack.enter_context(patch.object(self.M, "FINGERPRINTS", fingerprints or {}))
        stack.enter_context(patch.object(torch.cuda, "is_available", return_value=False))
        stack.enter_context(patch("sys.stdout", new=__import__("io").StringIO()))
        return stack

    def run_script(self, out, *extra, fingerprints=None):
        with self.patched(fingerprints or self.fingerprints):
            return self.M.main(["--checkpoint", str(self.ckpt), "--data-dir", str(TOKENIZER_DIR),
                                "--out-dir", str(out), "--batch-size", "3", *extra])

    def records(self, out):
        with gzip.open(out / "records.jsonl.gz", "rt") as f:
            return [json.loads(line) for line in f]

    def test_full_run(self):
        out = self.tmp / "out"
        report = self.run_script(out)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["step"], 5)
        records = self.records(out)
        by_task = {}
        for r in records:
            by_task.setdefault(r["task"], []).append(r)
        self.assertEqual({t: len(v) for t, v in by_task.items()},
                         {"evalita-mp_fake_prompt-1": 7, "evalita-mp_fake_prompt-2": 7, "fake_multiblimp": 4,
                          "fake_faq": 5})
        for r in records:
            self.assertEqual(r["pred"], int(np.argmax(r["loglik"])))
            self.assertEqual(r["pred_norm"], int(np.argmax(np.array(r["loglik"]) / np.array(r["length"]))))
            self.assertEqual(r["pred_byte"], int(np.argmax(np.array(r["loglik"]) / np.array(r["byte_length"]))))
            self.assertEqual(("item" in r), r["benchmark"] == "multiblimp_ita")
        self.assertEqual([r["prompt"] for r in by_task["evalita-mp_fake_prompt-2"]], [2] * 7)
        self.assertEqual([r["gold"] for r in by_task["fake_faq"]], [1, 0, 2, 0, 2])        # gold given as text
        self.assertEqual([r["length"] for r in by_task["fake_faq"]][0], [8, 35, 6])
        blimp = by_task["fake_multiblimp"][2]["item"]
        self.assertEqual((blimp["sen"], blimp["wrong_sen"], blimp["phenomenon"], blimp["sent_id"]),
                         ("Noi andiamo a casa.", "Noi vanno a casa.", "SV-P", "fake-2"))
        # Same questions under both prompts, shown by the harness's hashes; different prompts.
        p1, p2 = by_task["evalita-mp_fake_prompt-1"], by_task["evalita-mp_fake_prompt-2"]
        self.assertEqual([r["doc_hash"] for r in p1], [r["doc_hash"] for r in p2])
        self.assertNotEqual(p1[0]["prompt_hash"], p2[0]["prompt_hash"])

        bench = report["benchmarks"]
        faq = bench["fake_faq"]["tasks"]["fake_faq"]
        self.assertEqual(set(faq), {"acc", "acc_norm", "acc_bytes"})
        self.assertAlmostEqual(faq["acc"]["value"], np.mean([r["pred"] == r["gold"] for r in by_task["fake_faq"]]))
        self.assertAlmostEqual(faq["acc_norm"]["value"],
                               np.mean([r["pred_norm"] == r["gold"] for r in by_task["fake_faq"]]))
        self.assertAlmostEqual(faq["acc"]["chance"], 1 / 3, delta=0.03)
        self.assertEqual(bench["fake_faq"]["main"]["metric"], "acc_norm")
        self.assertEqual(bench["fake_faq"]["main"]["value"], faq["acc_norm"]["value"])
        from sklearn.metrics import f1_score
        evalita = bench["evalita_fake"]["main"]
        values = {t: float(f1_score([r["gold"] for r in by_task[t]], [r["pred"] for r in by_task[t]]))
                  for t in ("evalita-mp_fake_prompt-1", "evalita-mp_fake_prompt-2")}
        self.assertEqual(evalita["per_prompt"], values)
        self.assertAlmostEqual(evalita["mean_over_prompts"], np.mean(list(values.values())))
        self.assertEqual(evalita["best_prompt"], max(values, key=values.get))
        self.assertTrue(evalita["questions_aligned_across_prompts"])
        self.assertIsNotNone(evalita["mean_stderr"])
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["benchmarks"], json.loads(json.dumps(bench)))
        self.assertEqual(summary["records_sha256"], self.M.sha256_file(out / "records.jsonl.gz"))

        # Never overwritten.
        with self.patched(self.fingerprints), self.assertRaises(SystemExit):
            self.M.main(["--checkpoint", str(self.ckpt), "--out-dir", str(out)])

    def test_quick_check_is_marked(self):
        report = self.run_script(self.tmp / "quick", "--limit", "2")
        self.assertEqual(report["limit"], 2)
        self.assertIn("never reported", report["status"])
        self.assertEqual(len(self.records(self.tmp / "quick")), 2 * 4)

    def test_wrong_datasets_stop_before_scoring(self):
        bad_fingerprint = {**self.fingerprints, "fake_faq": "0" * 64}
        unpinned = {k: v for k, v in self.fingerprints.items() if k != "fake_multiblimp"}
        for name, prints in (("content", bad_fingerprint), ("unpinned", unpinned)):
            out = self.tmp / f"bad_{name}"
            with self.subTest(name), patch.object(self.M, "load_evaluate", wraps=self.M.load_evaluate), \
                    self.assertRaisesRegex(ValueError, "Dataset check failed"):
                with self.patched(prints), patch("lm_eval.simple_evaluate") as scored:
                    self.M.main(["--checkpoint", str(self.ckpt), "--out-dir", str(out)])
            scored.assert_not_called()
            self.assertFalse(out.exists())
        wrong_count = tuple(b if b.name != "fake_faq" else self.M.Benchmark(**{**b.__dict__, "questions": 6})
                            for b in self.benchmarks)
        with self.patched(self.fingerprints), patch.object(self.M, "BENCHMARKS", wrong_count), \
                self.assertRaisesRegex(ValueError, "fake_faq: 5 questions, expected 6"):
            self.M.main(["--checkpoint", str(self.ckpt), "--out-dir", str(self.tmp / "bad_count")])

    def test_a_record_that_disagrees_with_the_harness_stops_the_run(self):
        original = self.M.make_record

        def tampered(task, bench, sample):
            record = original(task, bench, sample)
            if record["task"] == "fake_faq" and record["doc_id"] == 0:   # flip right <-> wrong
                record["pred"] = (record["gold"] + 1) % 3 if record["pred"] == record["gold"] else record["gold"]
            return record

        with patch.object(self.M, "make_record", tampered), \
                self.assertRaisesRegex(ValueError, "per-question acc differs"):
            self.run_script(self.tmp / "tampered")
        self.assertFalse((self.tmp / "tampered").exists())

        def consistent(task, bench, sample):     # choice and logged value changed together: only the total differs
            record = tampered(task, bench, sample)
            if record["task"] == "fake_faq" and record["doc_id"] == 0:
                record["metrics"]["acc"] = float(record["pred"] == record["gold"])
            return record

        with patch.object(self.M, "make_record", consistent), \
                self.assertRaisesRegex(ValueError, "acc .* differs from the harness value"):
            self.run_script(self.tmp / "tampered_total")
        self.assertFalse((self.tmp / "tampered_total").exists())


if __name__ == "__main__":
    unittest.main()
