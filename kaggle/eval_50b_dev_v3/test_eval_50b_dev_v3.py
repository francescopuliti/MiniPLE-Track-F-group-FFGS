"""Checks of the eval_50b_dev_v3 notebook without a GPU.

Run from the Track F folder: python -m unittest discover -s kaggle/eval_50b_dev_v3 -p "test_*.py"
(the folder name "kaggle" clashes with the installed kaggle package, so discover by path).

1. the pinned values match the committed code and the run records;
2. the control and comparison logic;
3. the whole notebook flow with simulated commands, and its stops on wrong inputs.
"""
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import eval_50b_dev_v3 as N

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "miniple-challenge"
RUNS = ROOT / "kaggle/runs"
V1 = json.loads((RUNS / "eval_before_v1/eval_50b_dev_fp16.json").read_text())
RAN_WITH = "run/eval_50b_dev_v3"   # git tag of the code the notebook ran with; later commits change comments


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_file(name):
    """A file of miniple-challenge/ as it was at RAN_WITH, so the notebook's sha256 pins still match."""
    return subprocess.run(["git", "show", f"{RAN_WITH}:miniple-challenge/{name}"], cwd=REPO,
                          check=True, capture_output=True).stdout


def fake_result(loss, bpb, english, dtype="torch.float16", sha="x"):
    result = copy.deepcopy(V1)
    dev = result["italian"]["dev"]
    dev.update(loss=loss, bits_per_byte=bpb, file_sha256=sha)
    result["english"]["loss"] = english
    result["environment"]["dtype"] = dtype
    return result


class PinnedValuesTests(unittest.TestCase):
    def test_code_hashes_match_the_committed_files(self):
        for name, digest in N.EXPECTED_SHA256.items():
            self.assertEqual(hashlib.sha256(code_file(name)).hexdigest(), digest, name)

    def test_corpus_manifests_and_reference_match_the_run_records(self):
        self.assertEqual(sha256(RUNS / "data_it_v3/data.sha256"), N.CORPUS_MANIFEST_SHA256["v3"])
        self.assertEqual(sha256(RUNS / "data_it_v2/data.sha256"), N.CORPUS_MANIFEST_SHA256["v2"])
        self.assertEqual(N.EVAL_BEFORE_V1_FP16, {"italian_loss": V1["italian"]["dev"]["loss"],
                                                 "italian_bpb": V1["italian"]["dev"]["bits_per_byte"],
                                                 "english_loss": V1["english"]["loss"]})


class ComparisonTests(unittest.TestCase):
    def results(self, control_loss):
        ref = N.EVAL_BEFORE_V1_FP16
        return {"v2_fp16": N.summary(fake_result(control_loss, ref["italian_bpb"], ref["english_loss"])),
                "v3_fp16": N.summary(fake_result(4.25, 2.23, ref["english_loss"])),
                "v3_fp32": N.summary(fake_result(4.24995, 2.22998, ref["english_loss"] - 7e-5, "torch.float32"))}

    def test_control_within_tolerance_and_differences(self):
        c = N.compare(self.results(N.EVAL_BEFORE_V1_FP16["italian_loss"] + 5e-5))
        self.assertTrue(c["control_reproduces_eval_before_v1"])
        self.assertAlmostEqual(c["v3_minus_v2_fp16"]["italian_bpb"], 2.23 - N.EVAL_BEFORE_V1_FP16["italian_bpb"])
        self.assertAlmostEqual(c["v3_fp32_minus_fp16"]["english_loss"], -7e-5)

    def test_control_outside_tolerance_is_flagged(self):
        c = N.compare(self.results(N.EVAL_BEFORE_V1_FP16["italian_loss"] + 2e-4))
        self.assertFalse(c["control_reproduces_eval_before_v1"])


class SimulatedNotebookTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        inp = self.tmp / "input"
        code = inp / "datasets/francescopuliti/miniple-trackf-code"
        for name in N.EXPECTED_SHA256:                       # the real files, so the sha256 check passes
            (code / name).parent.mkdir(parents=True, exist_ok=True)
            (code / name).write_bytes(code_file(name))
        (code / "CODE_VERSION.txt").write_text("commit abc\ntag kaggle-code-v7\n")
        self.corpora = {}
        for name, record in (("v3", "data_it_v3"), ("v2", "data_it_v2")):
            folder = inp / f"notebooks/francescopuliti/{record}" / N.CORPUS_DIR[name]
            folder.mkdir(parents=True)
            shutil.copy(RUNS / record / "data.sha256", folder / "data.sha256")
            self.corpora[name] = folder
        self.work = self.tmp / "working"
        self.work.mkdir()
        self.commands = []
        self.patches = {"INPUT": inp, "WORK": self.work, "REPO": self.tmp / "repo", "run": self.fake_run,
                        "report": {"steps": [], "results": {}}}

    def fake_run(self, cmd, cwd=None, check=True):
        self.commands.append(cmd)
        if "scripts/evaluate_loss_it.py" in cmd and "unittest" not in cmd:
            data_dir = Path(re.search(r"--data-dir (\S+)", cmd).group(1))
            dtype = re.search(r"--dtype (\S+)", cmd).group(1)
            ref = N.EVAL_BEFORE_V1_FP16
            if data_dir == self.corpora["v2"]:
                result = fake_result(ref["italian_loss"] + 1e-5, ref["italian_bpb"] + 5e-6, ref["english_loss"])
            else:
                shift = 0.0 if dtype == "fp16" else -2e-5
                result = fake_result(4.23 + shift, 2.22 + shift, ref["english_loss"] + shift,
                                     "torch.float16" if dtype == "fp16" else "torch.float32")
            Path(re.search(r"--out (\S+)", cmd).group(1)).write_text(json.dumps(result))

    def run_notebook(self, **extra):
        with patch.multiple(N, **{**self.patches, **extra}):
            N.main()
            return N.report

    def test_full_flow(self):
        report = self.run_notebook()
        evals = [c for c in self.commands if "scripts/evaluate_loss_it.py --checkpoint" in c]
        self.assertEqual(len(evals), 3)
        for cmd, (corpus, dtype) in zip(evals, N.MEASUREMENTS):
            self.assertIn(f"--data-dir {self.corpora[corpus]} ", cmd)
            self.assertIn(f"{N.EVAL_ARGS} --dtype {dtype} ", cmd)
            self.assertIn(f"--checkpoint {N.CKPT} ", cmd)
            for flag in ("--english", "--attn sdpa", "--batch-size 4"):   # the settings of eval_before_v1
                self.assertIn(f" {flag} ", cmd)
        tests = [c for c in self.commands if "unittest discover" in c]
        self.assertTrue(tests and self.commands.index(tests[0]) < self.commands.index(evals[0]))
        self.assertEqual(set(report["results"]), {"v3_fp16", "v3_fp32", "v2_fp16"})
        self.assertTrue(report["comparison"]["control_reproduces_eval_before_v1"])
        self.assertAlmostEqual(report["comparison"]["v3_minus_v2_fp16"]["italian_loss"],
                               4.23 - N.EVAL_BEFORE_V1_FP16["italian_loss"] - 1e-5)
        self.assertAlmostEqual(report["comparison"]["v3_fp32_minus_fp16"]["italian_loss"], -2e-5)
        saved = json.loads((self.work / N.REPORT_NAME).read_text())
        self.assertEqual(saved["comparison"], report["comparison"])
        self.assertEqual((self.work / "CODE_VERSION.txt").read_text(), "commit abc\ntag kaggle-code-v7\n")

    def test_stops_before_any_command_on_wrong_inputs(self):
        for extra, message in (({"CORPUS_MANIFEST_SHA256": {"v3": "0" * 64, "v2": "0" * 64}}, "not the recorded"),
                               ({"EXPECTED_SHA256": {"train.py": "0" * 64}}, "Stale code"),
                               ({"CORPUS_DIR": {"v3": "missing", "v2": "fineweb2_ita_3b"}}, "not found")):
            shutil.rmtree(self.patches["REPO"], ignore_errors=True)
            with self.subTest(message), self.assertRaisesRegex(SystemExit, message):
                self.run_notebook(**extra)
            self.assertEqual(self.commands, [])


if __name__ == "__main__":
    unittest.main()
