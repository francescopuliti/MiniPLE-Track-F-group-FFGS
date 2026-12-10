"""Checks of the pilot notebook without a GPU (on the Mac: python -m unittest test_pilot_lr).

1. the pre-declared selection rule;
2. the whole notebook flow with simulated commands: one complete run per LR except one stopped by the
   English threshold; checks the report, the kept models, the selection and the clean-up.
"""
import contextlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch

import pilot_lr as P

REPO = Path(__file__).resolve().parents[2] / "miniple-challenge"
RAN_WITH = "run/pilot_lr_v1"   # git tag of the code the pilot ran with; later commits change adapt_italian.py


def code_file(name):
    """A file of miniple-challenge/ as it was at RAN_WITH, so the notebook's sha256 pins still match."""
    return subprocess.run(["git", "show", f"{RAN_WITH}:miniple-challenge/{name}"], cwd=REPO,
                          check=True, capture_output=True).stdout


def run(scale, bpb, english=3.0, status="complete"):
    entry = {"lr_scale": scale, "status": status}
    if status == "complete":
        entry["full_final"] = {"italian_bpb": bpb, "english_loss": english}
    return f"lr_{scale:g}", entry


def select(*runs):
    return P.select_lr(dict(runs))


class SelectionRuleTests(unittest.TestCase):
    def test_lowest_italian_bpb_wins(self):
        self.assertEqual(select(run(1.0, 1.50), run(0.5, 1.52), run(0.25, 1.56))["chosen_lr_scale"], 1.0)

    def test_a_tie_below_001_goes_to_the_lower_lr(self):
        result = select(run(1.0, 1.500), run(0.5, 1.505), run(0.25, 1.56))
        self.assertEqual(result["chosen_lr_scale"], 0.5)
        self.assertEqual(result["tied_within_0.01"], ["lr_1", "lr_0.5"])

    def test_a_difference_of_001_or_more_is_not_a_tie(self):
        self.assertEqual(select(run(1.0, 1.50), run(0.5, 1.51), run(0.25, 1.60))["chosen_lr_scale"], 1.0)

    def test_english_above_35_or_an_incomplete_run_is_excluded(self):
        result = select(run(1.0, 1.40, english=3.6), run(0.5, 1.52), run(0.25, 0.0, status="stopped"))
        self.assertEqual(result["chosen_lr_scale"], 0.5)
        self.assertEqual(result["excluded"], ["lr_1", "lr_0.25"])

    def test_no_eligible_run_chooses_nothing(self):
        result = select(run(1.0, 1.4, english=3.7), run(0.5, 0.0, status="failed"))
        self.assertIsNone(result["chosen_lr_scale"])


FINAL_BPB = {1.0: 1.500, 0.5: 1.505, 0.25: None}   # 0.25 is stopped by the English threshold


def arg(cmd, flag):
    return re.search(rf"{flag} (\S+)", cmd).group(1)


class NotebookFlowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        code = self.tmp / "input/code"
        for name in P.EXPECTED_SHA256:                       # the real files, so the sha256 check passes
            (code / name).parent.mkdir(parents=True, exist_ok=True)
            (code / name).write_bytes(code_file(name))
        (code / "CODE_VERSION.txt").write_text("commit abc\ntag kaggle-code-v6\n")
        corpus = self.tmp / "input/data/fineweb2_ita_3b"
        corpus.mkdir(parents=True)
        (corpus / "metadata.json").write_text("{}")
        self.globs = {"adapt_italian.py": [str(code / "adapt_italian.py")],
                      "metadata.json": [str(corpus / "metadata.json")]}
        self.work = self.tmp / "working"
        self.work.mkdir()
        self.commands = []

    def fake_glob(self, pattern, recursive=False):
        return next(v for k, v in self.globs.items() if pattern.endswith(k))

    def fake_run(self, cmd, check=True, log=None):
        self.commands.append(cmd)
        code = 0
        if " adapt_italian.py --" in cmd:
            out, scale = Path(arg(cmd, "--out-dir")), float(arg(cmd, "--lr-scale"))
            out.mkdir(parents=True)
            rows = [{"event": "train", "step": s, "loss": 3.0, "lr_factor": 1.0, "tokens_per_second": 6700.0,
                     "skipped_updates": 0, "peak_memory_gib": 13.0, "peak_reserved_gib": 13.8} for s in (1, 2, 3)]
            rows.append({"event": "evaluation", "step": 0, "italian_loss": 4.2, "italian_bpb": 2.2,
                         "english_loss": 2.8})
            state = {"model": {"w": torch.ones(2)}, "model_config": {}, "step": 182, "schedule": {},
                     "args": {}, "optimizer": {"big": torch.ones(3)}}
            torch.save(state, out / "stable_000146.pt")
            if FINAL_BPB[scale] is None:
                rows.append({"event": "stopped", "step": 150, "reason": "english_loss"})
                code = 3
            else:
                torch.save(state, out / "final.pt")
                rows.append({"event": "complete", "tokens_by_source": {"it": 1}, "checkpoint_sha256": "x"})
            (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        elif "scripts/evaluate_loss_it.py" in cmd:
            ckpt = Path(arg(cmd, "--checkpoint"))
            scale = ckpt_scale(str(ckpt))
            bpb = FINAL_BPB[scale] if ckpt.name == "final.pt" else 1.6
            Path(arg(cmd, "--out")).write_text(json.dumps(
                {"italian": {"dev": {"loss": 3.0, "bits_per_byte": bpb}}, "english": {"loss": 3.0},
                 "step": 183, "checkpoint_sha256": "y"}))
        elif "scripts/evaluate.py" in cmd:
            Path(arg(cmd, "--out")).write_text(json.dumps({"results": {"piqa": {
                "acc,none": 0.6, "acc_stderr,none": 0.01, "acc_norm,none": 0.59, "alias": "piqa"}}}))
        step = {"cmd": cmd, "returncode": code, "seconds": 0.0}
        P.report["steps"].append(step)
        if log is not None:
            log.append(step)
        return code

    def test_full_flow_report_models_selection_and_cleanup(self):
        with patch.object(P, "run", self.fake_run), patch.object(P.glob, "glob", self.fake_glob), \
                patch.multiple(P, WORK=self.work, REPO=self.tmp / "repo", RUNS=self.tmp / "runs",
                               MODELS=self.work / "models", REPORT=self.work / "pilot_report.json",
                               ENGLISH=self.tmp / "en"), \
                patch.dict(P.report, {"steps": [], "runs": {}}), contextlib.redirect_stdout(io.StringIO()):
            P.main()
        report = json.loads((self.work / "pilot_report.json").read_text())
        runs = report["runs"]
        self.assertEqual([runs[n]["status"] for n in ("lr_1", "lr_0.5", "lr_0.25")],
                         ["complete", "complete", "stopped"])
        self.assertEqual(runs["lr_0.25"]["stop_reason"], "english_loss")
        self.assertEqual(runs["lr_1"]["full_before_decay"]["italian_bpb"], 1.6)
        self.assertEqual(runs["lr_0.5"]["full_final"]["italian_bpb"], 1.505)
        self.assertEqual(runs["lr_1"]["benchmarks"]["piqa"],
                         {"acc,none": 0.6, "acc_stderr,none": 0.01, "acc_norm,none": 0.59})
        self.assertEqual(runs["lr_1"]["train"]["peak_reserved_gib_max"], 13.8)
        self.assertNotIn("full_final", runs["lr_0.25"])      # no final checkpoint, no final evaluation
        # 1.500 vs 1.505 is a tie: the lower LR wins; the stopped run is excluded
        self.assertEqual(report["selection"]["chosen_lr_scale"], 0.5)
        self.assertEqual(report["selection"]["excluded"], ["lr_0.25"])
        self.assertEqual(report["code_version"], "commit abc\ntag kaggle-code-v6\n")
        kept = torch.load(self.work / "models/pilot_lr_0.5_final_weights.pt", weights_only=False)
        self.assertEqual(set(kept), {"model", "model_config", "step", "schedule", "args"})  # no optimizer
        self.assertFalse((self.work / "models/pilot_lr_0.25_final_weights.pt").exists())
        self.assertFalse((self.tmp / "runs/lr_1").exists())   # full checkpoints removed after each run
        self.assertTrue((self.work / "lr_1_metrics.jsonl").exists())
        trained = [c for c in self.commands if " adapt_italian.py --" in c]
        self.assertEqual(len(trained), 3)
        for c in trained:                                      # the settings fixed in the proposal
            for flag in ("--replay-share 0.2", "--end-tokens 30M", "--micro-batch 5", "--eval-interval 25",
                         "--max-english-loss 3.5", "--dtype fp16", "--attn sdpa", "--seed 1337",
                         f"--init-sha256 {P.CKPT_SHA}"):
                self.assertIn(flag, c)


def ckpt_scale(path):
    return float(re.search(r"lr_([0-9.]+)/", path).group(1))


if __name__ == "__main__":
    unittest.main()
