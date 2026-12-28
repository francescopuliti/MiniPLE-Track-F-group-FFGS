"""Checks of the bench_it_check notebook without a GPU.

Run from the Track F folder: python -m unittest discover -s kaggle/bench_it_check -p "test_*.py"
(the folder name "kaggle" clashes with the installed kaggle package, so discover by path).

1. the pinned values match the committed code and the pilot run record;
2. the whole notebook flow with simulated commands: order of steps, quick run first, the four full runs with
   the decided settings, a failed model recorded without stopping the others;
3. the stops: stale code, wrong pilot model, failed quick run.
"""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import bench_it_check as N

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "miniple-challenge"
RAN_WITH = "run/bench_it_check_v3"   # git tag of the code the notebook ran with; later commits change comments


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_file(name):
    """A file of miniple-challenge/ as it was at RAN_WITH, so the notebook's sha256 pins still match."""
    return subprocess.run(["git", "show", f"{RAN_WITH}:miniple-challenge/{name}"], cwd=REPO,
                          check=True, capture_output=True).stdout


def fake_summary(limit):
    evalita = {"metric": "f1", "mean_over_prompts": 0.41, "mean_stderr": 0.02, "chance": 0.44,
               "best_prompt": "evalita-mp_sa_prompt-1", "best_prompt_value": 0.5}
    single = {"metric": "acc", "value": 0.7, "stderr": 0.01, "chance": 0.5}
    return {"status": "quick check only (--limit): never reported" if limit else "complete",
            "checkpoint_sha256": "c" * 64, "seconds": 12.0, "truncated_requests": 0,
            "benchmarks": {"evalita_sa": {"main": evalita}, "multiblimp_ita": {"main": single}}}


class PinnedValuesTests(unittest.TestCase):
    def test_code_hashes_match_the_committed_files(self):
        for name, digest in N.EXPECTED_SHA256.items():
            self.assertEqual(hashlib.sha256(code_file(name)).hexdigest(), digest, name)

    def test_model_hashes_match_the_records(self):
        recorded = dict(line.split("  ")[::-1] for line in
                        (ROOT / "kaggle/runs/pilot_lr_v1/models.sha256").read_text().splitlines())
        for name, (file, digest) in N.PILOTS.items():
            self.assertEqual(recorded[f"models/{file}"], digest, name)
        manifest = (REPO / "baselines/50b").glob("*.json")
        self.assertTrue(any(N.CKPT_50B[1] in p.read_text() for p in manifest), "50B sha256 not in its manifest")

    def test_settings_are_the_decided_ones(self):
        self.assertEqual(N.EVAL_ARGS, "--dtype fp16 --attn sdpa --batch-size 16")
        self.assertEqual(N.QUICK_LIMIT, 20)
        self.assertEqual(list(N.PILOTS), ["pilot_lr_1", "pilot_lr_0.5", "pilot_lr_0.25"])


class SimulatedNotebookTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        inp = self.tmp / "input"
        code = inp / "datasets/francescopuliti/miniple-trackf-code"
        for name in N.EXPECTED_SHA256:                       # the real files, so the sha256 check passes
            (code / name).parent.mkdir(parents=True, exist_ok=True)
            (code / name).write_bytes(code_file(name))
        (code / "CODE_VERSION.txt").write_text("commit abc\ntag kaggle-code-v8\n")
        self.models = inp / "notebooks/francescopuliti/miniple-track-f-pilot-lr/models"
        self.models.mkdir(parents=True)
        pilots = {}
        for name, (file, _) in N.PILOTS.items():
            (self.models / file).write_bytes(f"weights of {name}".encode())
            pilots[name] = (file, sha256(self.models / file))
        self.work = self.tmp / "working"
        self.work.mkdir()
        self.commands = []
        self.fail_for = set()
        self.crash_after_writing = set()
        self.patches = {"INPUT": inp, "WORK": self.work, "REPO": self.tmp / "repo", "OUT": self.work / "bench_it",
                        "PILOTS": pilots, "run": self.fake_run, "report": {"steps": [], "models": {}}}

    def fake_run(self, cmd, check=True):
        self.commands.append(cmd)
        if "download_checkpoints.py" in cmd:
            ckpt = self.patches["REPO"] / N.CKPT_50B[0]
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            ckpt.write_bytes(b"50B")
        if "scripts/evaluate_it_benchmarks.py --checkpoint" in cmd:
            out = Path(re.search(r"--out-dir (\S+)", cmd).group(1))
            if any(f"/{name} " in f"{out} " for name in self.fail_for):
                return 1
            out.mkdir(parents=True)
            limit = re.search(r"--limit (\d+)", cmd)
            (out / "summary.json").write_text(json.dumps(fake_summary(limit)))
            if out.name in self.crash_after_writing:      # a summary exists, but the command failed
                return 1
        return 0

    def run_notebook(self, **extra):
        ckpt = (N.CKPT_50B[0], hashlib.sha256(b"50B").hexdigest())
        with patch.multiple(N, **{**self.patches, "CKPT_50B": ckpt, **extra}):
            N.main()
            return N.report

    def evaluations(self):
        return [c for c in self.commands if "scripts/evaluate_it_benchmarks.py --checkpoint" in c]

    def test_full_flow(self):
        self.fail_for = {"pilot_lr_0.5"}
        self.crash_after_writing = {"pilot_lr_0.25"}
        report = self.run_notebook()
        evals = self.evaluations()
        self.assertEqual(len(evals), 5)
        self.assertIn("--limit 20", evals[0])
        self.assertIn("quick_50b", evals[0])
        for cmd, name in zip(evals[1:], ["50b", "pilot_lr_1", "pilot_lr_0.5", "pilot_lr_0.25"]):
            self.assertNotIn("--limit", cmd)
            self.assertIn(f"--out-dir {self.work / 'bench_it' / name} ", cmd)
            self.assertTrue(cmd.endswith(N.EVAL_ARGS), cmd)
        self.assertIn(str(self.models / "pilot_lr_0.25_final_weights.pt"), evals[4])
        tests = [i for i, c in enumerate(self.commands) if "unittest discover" in c]
        self.assertEqual(len(tests), 2)
        self.assertLess(max(tests), self.commands.index(evals[0]))
        self.assertTrue(any("requirements-eval.txt" in c for c in self.commands[:tests[0]]))
        self.assertEqual({n: e["status"] for n, e in report["models"].items()},
                         {"50b": "complete", "pilot_lr_1": "complete", "pilot_lr_0.5": "failed",
                          "pilot_lr_0.25": "failed"})
        self.assertEqual(report["models"]["50b"]["main"]["evalita_sa"],
                         {"metric": "f1", "value": 0.41, "stderr": 0.02, "chance": 0.44})
        self.assertEqual(report["models"]["50b"]["main"]["multiblimp_ita"]["value"], 0.7)
        self.assertIn("never reported", report["quick_50b"]["status"])
        saved = json.loads((self.work / N.REPORT_NAME).read_text())
        self.assertEqual(saved["models"], report["models"])
        self.assertTrue((self.work / "CODE_VERSION.txt").exists())

    def test_stops(self):
        cases = (
            ({"EXPECTED_SHA256": {"model.py": "0" * 64}}, "Stale code", set()),
            ({"PILOTS": {**self.patches["PILOTS"], "pilot_lr_0.5": ("pilot_lr_0.5_final_weights.pt", "0" * 64)}},
             "not the recorded one", set()),
            ({"CKPT_50B": (N.CKPT_50B[0], "0" * 64)}, "50B checkpoint is not the recorded one", set()),
            ({}, "quick run on the 50B failed", {"quick_50b"}),
        )
        for extra, message, fail_for in cases + (({}, "CODE_VERSION.txt missing", set()),):
            version = self.patches["INPUT"] / "datasets/francescopuliti/miniple-trackf-code/CODE_VERSION.txt"
            if message.startswith("CODE_VERSION"):
                version.unlink()
            shutil.rmtree(self.patches["REPO"], ignore_errors=True)
            shutil.rmtree(self.work / "bench_it", ignore_errors=True)
            self.commands, self.fail_for = [], fail_for
            with self.subTest(message), self.assertRaisesRegex(SystemExit, message):
                self.run_notebook(**extra)
            self.assertEqual(len(self.evaluations()), 1 if fail_for else 0)


if __name__ == "__main__":
    unittest.main()
