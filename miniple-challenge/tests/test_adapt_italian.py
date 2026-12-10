"""CPU checks for adapt_italian.py: tiny model, fake corpora with the real frozen tokenizer, no downloads.

Every fake file uses its own range of token ids, so each training sequence can be traced back to the
file it came from (and held-out files can be shown never to reach training).
"""
import contextlib
from dataclasses import asdict
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import adapt_italian as A
import evaluate_loss_it as E
from model import MiniPLE, MiniPLEConfig
from tokenizers import Tokenizer
from validation_reference import TOKENIZER_SHA256

TOKENIZER = ROOT / "baselines/validation/tokenizer.json"
SEQ = 8
TOKENS_PER_UPDATE = A.SEQUENCES_PER_UPDATE * SEQ  # 640
RANGES = {"train_it.bin": (0, 8), "dev_it.bin": (8, 12), "decay_l2.bin": (12, 16),
          "decay_l3_qa.bin": (16, 20), "decay_l3_style.bin": (20, 24), "val_l2.bin": (24, 28),
          "test_it.bin": (28, 32)}
SOURCE = {"train_it.bin": "it", "decay_l2.bin": "l2", "decay_l3_qa.bin": "qa", "decay_l3_style.bin": "style"}
SIZES = {"train_it.bin": 12_000, "dev_it.bin": 400, "test_it.bin": 400, "decay_l2.bin": 2_500,
         "decay_l3_qa.bin": 2_500, "decay_l3_style.bin": 2_500, "val_l2.bin": 400}


def tiny_config():
    return MiniPLEConfig(vocab_size=32, max_seq_len=SEQ, n_layers=2, d_model=16, d_ff=32, n_heads=2,
                         n_kv_heads=1, head_dim=8, local_window=4, attention_pattern="GL", ple_dim=4,
                         attn_backend="sdpa", loss_backend="chunked")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_of(row):
    """Name of the fake file whose token range contains the whole row."""
    for name, (lo, hi) in RANGES.items():
        if lo <= int(row.min()) and int(row.max()) < hi:
            return name
    raise AssertionError(f"row mixes files: {row.tolist()}")


class AdaptItalianTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        rng = np.random.default_rng(0)
        cls.tokens = {name: rng.integers(lo, hi, size=SIZES[name]).astype(np.uint16)
                      for name, (lo, hi) in RANGES.items()}
        cls.it_dir, cls.en_dir = root / "it", root / "en"
        cls.it_dir.mkdir()
        cls.en_dir.mkdir()
        for d in (cls.it_dir, cls.en_dir):
            shutil.copy(TOKENIZER, d / "tokenizer.json")
        for name in ("train_it.bin", "dev_it.bin", "test_it.bin"):
            cls.tokens[name].tofile(cls.it_dir / name)
        cls.write_italian_meta(cls.it_dir)
        manifest = {"tokenizer.json": {"bytes": TOKENIZER.stat().st_size, "sha256": TOKENIZER_SHA256}}
        for name in ("decay_l2.bin", "decay_l3_qa.bin", "decay_l3_style.bin", "val_l2.bin"):
            cls.tokens[name].tofile(cls.en_dir / name)
            manifest[name] = {"bytes": SIZES[name] * 2, "sha256": sha(cls.en_dir / name)}
        cls.manifest = root / "manifest.json"
        cls.manifest.write_text(json.dumps(manifest))
        torch.manual_seed(1337)
        cls.init_model = MiniPLE(tiny_config())
        cls.init = root / "init.pt"
        torch.save({"model": cls.init_model.state_dict(), "model_config": asdict(cls.init_model.cfg),
                    "optimizer": {"from": "the 50B run"}, "step": 99}, cls.init)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @staticmethod
    def write_italian_meta(d):
        files = {n: (d / n).stat().st_size // 2 for n in ("train_it.bin", "dev_it.bin", "test_it.bin")}
        (d / "metadata.json").write_text(json.dumps({
            "kind": "track_f_italian_corpus", "vocab_size": 32768,
            "tokenizer": {"sha256": TOKENIZER_SHA256}, "files": files}))
        (d / "data.sha256").write_text("".join(f"{sha(d / n)}  {n}\n" for n in files))

    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name)

    def argv(self, out, updates, start=None, **options):
        start = start or ["--init-checkpoint", str(self.init)]
        settings = {"--italian-dir": self.it_dir, "--english-dir": self.en_dir,
                    "--english-manifest": self.manifest, "--out-dir": out, "--seq-len": SEQ,
                    "--micro-batch": 20, "--end-tokens": updates * TOKENS_PER_UPDATE,
                    "--warmup-tokens": 2 * TOKENS_PER_UPDATE, "--eval-interval": 5,
                    "--eval-it-sequences": 4, "--eval-en-sequences": 4, "--eval-batch": 2,
                    "--log-interval": 1, "--device": "cpu", "--dtype": "fp32", "--attn": "sdpa",
                    "--loss-backend": "chunked"}
        settings.update({f"--{k.replace('_', '-')}": v for k, v in options.items()})
        argv = list(start)
        for key, value in settings.items():
            argv += [key] + ([str(v) for v in value] if isinstance(value, list) else [str(value)])
        return argv

    def run_script(self, argv):
        """Run quietly; return (result, list of training input batches)."""
        batches = []
        forward = MiniPLE.forward

        def spy(model, x, *args, **kwargs):
            if torch.is_grad_enabled():  # evaluations run without gradients
                batches.append(x.detach().clone())
            return forward(model, x, *args, **kwargs)

        with patch.object(MiniPLE, "forward", spy), contextlib.redirect_stdout(io.StringIO()):
            result = A.main(argv)
        return result, batches

    @staticmethod
    def events(out, kind):
        lines = (Path(out) / "metrics.jsonl").read_text().splitlines()
        return [r for r in map(json.loads, lines) if r["event"] == kind]

    @staticmethod
    def weights(path):
        return torch.load(path, map_location="cpu", weights_only=False)["model"]

    def assertSameWeights(self, a, b, exact=True):
        self.assertEqual(a.keys(), b.keys())
        for key in a:
            if exact:
                self.assertTrue(torch.equal(a[key], b[key]), key)
            else:
                torch.testing.assert_close(a[key], b[key], rtol=1e-4, atol=1e-5, msg=key)

    # ------------------------------------------------------------------ #
    def test_replay_shares_are_exact(self):
        expected = {(0.0, "l2_qa_style"): {"it": 80}, (0.1, "l2_qa_style"): {"it": 72, "l2": 4, "qa": 2, "style": 2},
                    (0.2, "l2_qa_style"): {"it": 64, "l2": 8, "qa": 4, "style": 4},
                    (0.4, "l2_qa_style"): {"it": 48, "l2": 16, "qa": 8, "style": 8}, (0.2, "l2"): {"it": 64, "l2": 16}}
        for (share, mix), rows in expected.items():
            with self.subTest(share=share, mix=mix):
                self.assertEqual(A.rows_per_source(share, mix), rows)
                pattern = A.update_pattern(rows)
                self.assertEqual({s: pattern.count(s) for s in rows}, rows)
        pattern = A.update_pattern(expected[(0.2, "l2_qa_style")])
        for start in range(0, 80, 20):  # RTX 3090 micro-batches of 20 are each 16/2/1/1
            part = pattern[start:start + 20]
            self.assertEqual([part.count(s) for s in ("it", "l2", "qa", "style")], [16, 2, 1, 1])
        for share in (0.125, 0.33, 1.0, -0.1):  # 10 English rows cannot be 50/25/25
            with self.subTest(share=share), self.assertRaises(ValueError):
                A.rows_per_source(share, "l2_qa_style")

    def test_schedule_with_the_real_numbers(self):
        tpu = 163_840
        warmup = math.ceil(10_000_000 / tpu)
        self.assertEqual(warmup, 62)
        ends = {tokens: tokens // tpu for tokens in (30_000_000, 500_000_000, 10**9, 2 * 10**9, 3 * 10**9)}
        self.assertEqual(ends[3 * 10**9], 18_310)
        starts = {t: A.decay_start(e, 0.2, warmup) for t, e in ends.items()}
        self.assertEqual(starts, {30_000_000: 146, 500_000_000: 2441, 10**9: 4882,
                                  2 * 10**9: 9766, 3 * 10**9: 14_648})
        end, start = ends[3 * 10**9], starts[3 * 10**9]
        f = lambda step: A.lr_factor(step, end, start, warmup)  # noqa: E731
        self.assertAlmostEqual(f(0), 1 / 62)
        self.assertEqual((f(61), f(62), f(start - 1), f(start)), (1.0, 1.0, 1.0, 1.0))
        self.assertAlmostEqual(f(start + (end - start - 1) // 2), 0.5, delta=0.001)
        self.assertEqual(f(end - 1), 0.0)
        with self.assertRaises(ValueError):
            A.decay_start(60, 0.2, 62)  # endpoint shorter than the warmup
        self.assertEqual([A.parse_tokens(t) for t in ("30M", "3B", "1e9", "2_500")],
                         [30_000_000, 3 * 10**9, 10**9, 2500])

    def test_fresh_start_uses_the_weights_only_and_a_new_optimizer(self):
        seen = {}
        make = A.make_optimizer

        def spy(model, settings, device):
            opt = make(model, settings, device)
            seen["weights"] = {k: v.clone() for k, v in model.state_dict().items()}
            seen["state"] = len(opt.state) + len(opt.adamw.state)
            seen["peaks"] = [g["initial_lr"] for g in opt.param_groups]
            return opt

        with patch.object(A, "make_optimizer", spy):
            self.run_script(self.argv(self.root / "run", 6, lr_scale=0.5))
        self.assertSameWeights(seen["weights"], self.init_model.state_dict())
        self.assertEqual(seen["state"], 0)
        self.assertEqual(seen["peaks"], [4e-4, 3e-4])
        # The quick evaluation at update 0 measures the starting model itself.
        start = self.events(self.root / "run", "evaluation")[0]
        byte_lengths = E.token_byte_lengths(Tokenizer.from_file(str(TOKENIZER)))
        direct = E.score_stream(self.init_model, self.it_dir / "dev_it.bin", SIZES["dev_it.bin"], byte_lengths,
                                torch.device("cpu"), torch.float32, 2, max_windows=4, seq_len=SEQ)
        self.assertEqual(start["step"], 0)
        self.assertAlmostEqual(start["italian_bpb"], direct["bits_per_byte"], places=6)

    def test_mixture_exact_traceable_and_independent_of_micro_batch(self):
        updates = 6
        rows_by_geometry = {}
        for micro in (20, 5):
            out = self.root / f"mb{micro}"
            result, batches = self.run_script(self.argv(out, updates, micro_batch=micro))
            rows = [row for batch in batches for row in batch.numpy()]
            self.assertEqual(len(rows), updates * 80)
            per_update = [rows[u * 80:(u + 1) * 80] for u in range(updates)]
            for update in per_update:
                counts = {}
                for row in update:
                    name = file_of(row)
                    self.assertIn(name, SOURCE, "a held-out file reached training")
                    counts[SOURCE[name]] = counts.get(SOURCE[name], 0) + 1
                self.assertEqual(counts, {"it": 64, "l2": 8, "qa": 4, "style": 4})
            # Every source is read in order from its start, without gaps or repeats.
            for name, source in SOURCE.items():
                read = [r for r in rows if file_of(r) == name]
                expected = [self.tokens[name][k * SEQ:(k + 1) * SEQ] for k in range(len(read))]
                self.assertTrue(all(np.array_equal(a, b) for a, b in zip(read, expected)), name)
            rows_by_geometry[micro] = [sorted(tuple(r) for r in u) for u in per_update]
            want = {s: n * updates * SEQ for s, n in {"it": 64, "l2": 8, "qa": 4, "style": 4}.items()}
            self.assertEqual(result["tokens_by_source"], want)
            self.assertEqual(self.events(out, "complete")[0]["tokens_by_source"], want)
        self.assertEqual(rows_by_geometry[20], rows_by_geometry[5])

    def test_with_replay_the_italian_is_a_prefix_of_the_no_replay_run(self):
        italian = {}
        for share in (0.0, 0.2):
            _, batches = self.run_script(self.argv(self.root / f"s{share}", 6, replay_share=share))
            italian[share] = [tuple(r) for b in batches for r in b.numpy() if file_of(r) == "train_it.bin"]
        self.assertEqual(len(italian[0.0]), 480)
        self.assertEqual(italian[0.2], italian[0.0][:384])

    def test_problems_are_caught_before_training(self):
        def refused(argv, message):
            with self.assertRaisesRegex(ValueError, message):
                _, batches = self.run_script(argv)
            self.assertFalse(any(self.root.glob("*/metrics.jsonl")))

        # Not enough Italian for 20 updates at 0% replay (12,801 tokens needed, 12,000 available).
        refused(self.argv(self.root / "long", 20, replay_share=0.0), "needs 12,801 tokens")
        # The Italian dev file disguised as training data.
        fake = self.root / "it_fake"
        shutil.copytree(self.it_dir, fake)
        shutil.copy(fake / "dev_it.bin", fake / "train_it.bin")
        self.write_italian_meta(fake)
        refused(self.argv(self.root / "leak", 2, italian_dir=fake), "held-out")
        # A training file changed after its hash was recorded.
        changed = self.root / "it_changed"
        shutil.copytree(self.it_dir, changed)
        data = np.fromfile(changed / "train_it.bin", dtype=np.uint16)
        data[0] = (data[0] + 1) % 8
        data.tofile(changed / "train_it.bin")
        refused(self.argv(self.root / "changed", 2, italian_dir=changed), "does not match data.sha256")
        # English file that differs from the course manifest.
        manifest = json.loads(self.manifest.read_text())
        manifest["decay_l3_qa.bin"]["sha256"] = "0" * 64
        wrong = self.root / "wrong_manifest.json"
        wrong.write_text(json.dumps(manifest))
        refused(self.argv(self.root / "manifest", 2, english_manifest=wrong), "differs from")
        # An endpoint too short for warmup and decay.
        refused(self.argv(self.root / "short", 2), "no room")

    def test_resume_gives_the_same_result_as_an_uninterrupted_run(self):
        full = self.root / "full"
        self.run_script(self.argv(full, 10, save_interval=4))
        for micro, exact in ((20, True), (10, False)):
            with self.subTest(micro_batch=micro):
                again = self.root / f"resumed{micro}"
                again.mkdir()
                shutil.copy(full / "latest.pt", again / "latest.pt")  # saved after update 8
                _, batches = self.run_script(self.argv(
                    again, 10, start=["--resume", str(again / "latest.pt")], micro_batch=micro))
                self.assertEqual(sum(len(b) for b in batches), 2 * 80)  # only updates 9 and 10
                self.assertSameWeights(self.weights(again / "final.pt"), self.weights(full / "final.pt"), exact)
        with self.assertRaisesRegex(ValueError, "lr_scale"):
            self.run_script(self.argv(self.root / "x", 10, start=["--resume", str(full / "latest.pt")],
                                      lr_scale=0.5))
        with self.assertRaisesRegex(ValueError, "keep --end-tokens"):
            self.run_script(self.argv(self.root / "y", 15, start=["--resume", str(full / "latest.pt")]))

    def test_branch_equals_a_run_planned_with_that_endpoint(self):
        main_run = self.root / "main"  # 15 updates: decay from 12; branch at 10 updates: decay from 8
        self.run_script(self.argv(main_run, 15, branch_tokens=[10 * TOKENS_PER_UPDATE]))
        self.assertTrue((main_run / "stable_000008.pt").exists() and (main_run / "stable_000012.pt").exists())
        branch = self.root / "branch"
        self.run_script(self.argv(branch, 10, start=["--branch-from", str(main_run / "stable_000008.pt")]))
        short = self.root / "short"
        self.run_script(self.argv(short, 10))
        self.assertSameWeights(self.weights(branch / "final.pt"), self.weights(short / "final.pt"))
        self.assertEqual([e["lr_factor"] for e in self.events(branch, "train")], [1.0, 0.0])
        with self.assertRaisesRegex(ValueError, "starts its decay at update 8"):
            self.run_script(self.argv(self.root / "b2", 10,
                                      start=["--branch-from", str(main_run / "stable_000012.pt")]))
        with self.assertRaisesRegex(ValueError, "constant-LR phase"):
            self.run_script(self.argv(self.root / "b3", 10, start=["--branch-from", str(main_run / "final.pt")]))

    def test_checkpoints_open_with_any_python_version(self):
        # A pickled pathlib object names a module that depends on the Python version (3.13: pathlib._local,
        # absent in 3.12), so the saved settings must hold paths as text (kaggle/runs/env_3090_mac_check_v1).
        out = self.root / "paths"
        self.run_script(self.argv(out, 4, save_interval=2))
        for name in ("latest.pt", "final.pt"):
            with self.subTest(checkpoint=name), zipfile.ZipFile(out / name) as archive:
                pickled = b"".join(archive.read(n) for n in archive.namelist() if n.endswith("data.pkl"))
                self.assertFalse(b"pathlib" in pickled, "a pathlib object is pickled in the checkpoint")
                saved = torch.load(out / name, map_location="cpu", weights_only=False)["args"]
                self.assertEqual(saved["out_dir"], str(out))
                self.assertEqual(saved["init_checkpoint"], str(self.init))
                self.assertEqual(saved["save_interval"], 2)  # other settings keep their type
                self.assertIsNone(saved["resume"])

    def test_stopping_conditions(self):
        out = self.root / "english"
        with self.assertRaises(SystemExit) as stop, contextlib.redirect_stderr(io.StringIO()):
            _, batches = self.run_script(self.argv(out, 6, max_english_loss=0.0))
        self.assertEqual(stop.exception.code, 3)
        self.assertEqual(self.events(out, "stopped")[0]["reason"], "english_loss")
        self.assertFalse((out / "final.pt").exists())

        out = self.root / "nan"
        forward = MiniPLE.forward

        def broken(model, x, *args, **kwargs):
            loss = forward(model, x, *args, **kwargs)
            return loss * float("nan") if torch.is_grad_enabled() else loss

        with patch.object(MiniPLE, "forward", broken), self.assertRaises(SystemExit), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            A.main(self.argv(out, 6))
        self.assertEqual(self.events(out, "stopped")[0]["reason"], "non-finite training loss")
        self.assertFalse((out / "final.pt").exists())

    def test_peak_memory_reports_allocated_and_reserved(self):
        # No GPU needed: the CUDA memory counters are simulated.
        gib = 2**30
        with patch.object(torch.cuda, "max_memory_allocated", return_value=13 * gib), \
                patch.object(torch.cuda, "max_memory_reserved", return_value=14 * gib), \
                patch.object(torch.cuda, "reset_peak_memory_stats") as reset:
            stats = A.peak_memory(torch.device("cuda"))
        self.assertEqual(stats, {"peak_memory_gib": 13.0, "peak_reserved_gib": 14.0})
        reset.assert_called_once()  # each logged window has its own peak
        self.assertEqual(A.peak_memory(torch.device("cpu")), {})


if __name__ == "__main__":
    unittest.main()
