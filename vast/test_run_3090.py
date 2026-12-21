"""Checks of vast/run_3090.py without a GPU: the plan values, the course order, and real tiny training runs.

Run from the Track F folder:  python -m unittest discover -s vast -p "test_*.py"
The training runs use adapt_italian.py unchanged, with the tiny model and fake corpora of
miniple-challenge/tests/test_adapt_italian.py, on the CPU. nvidia-smi is replaced by stand-ins.
"""
import contextlib
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

HERE = Path(os.path.abspath(__file__)).parent
REPO = HERE.parent / "miniple-challenge"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
import run_3090 as R          # noqa: E402

try:
    import torch               # noqa: E402
    import adapt_italian       # noqa: E402
    import test_adapt_italian as T   # noqa: E402
except ImportError:            # the plan checks below still run without torch
    torch = None

TPU = 640                      # tokens per update of the tiny setup (80 sequences x 8 tokens)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class PlanTests(unittest.TestCase):
    """The launcher's fixed values are the PROPOSAL's and the course launcher's."""

    def test_arms_match_the_proposal(self):
        tpu = R.TOKENS_PER_UPDATE
        self.assertEqual(tpu, 163_840)
        # Reduced plan of 11 December 2026: A and B to 1B, branches at 0.25B and 0.5B, no D.
        # Ablation of 21 December 2026: C1 and C2 as B, only the replay share changes, no branches.
        self.assertEqual(set(R.ARMS), {"A", "B", "C1", "C2", "smoke"})
        for arm in ("A", "B", "C1", "C2"):
            self.assertEqual(R.ARMS[arm]["end_tokens"] // tpu, 6_103)
            self.assertEqual(R.ARMS[arm]["end_tokens"] // tpu * tpu, 999_915_520)
            self.assertEqual(R.ARMS[arm]["replay_mix"], "l2_qa_style")
        for arm in ("A", "B"):
            self.assertEqual(R.ARMS[arm]["branches"], {"0.25B": 25 * 10**7, "0.5B": 5 * 10**8})
        for arm in ("C1", "C2"):
            self.assertEqual(R.ARMS[arm]["branches"], {})
            self.assertEqual({k: v for k, v in R.ARMS[arm].items() if k != "replay_share"},
                             {k: v for k, v in R.ARMS["B"].items() if k not in ("replay_share", "branches")}
                             | {"branches": {}})
        self.assertEqual([R.ARMS[arm]["replay_share"] for arm in ("A", "C1", "B", "C2")], [0.0, 0.1, 0.2, 0.4])
        # English sequences per 80-sequence update, split 50/25/25 exactly: C1 8 (4/2/2), C2 32 (16/8/8).
        self.assertEqual([round(R.ARMS[arm]["replay_share"] * R.SEQUENCES_PER_UPDATE) for arm in ("C1", "C2")],
                         [8, 32])
        self.assertEqual({label: R.ARMS["A"]["branches"][label] // tpu for label in ("0.25B", "0.5B")},
                         {"0.25B": 1_525, "0.5B": 3_051})
        # Stable-phase checkpoints at 0.2 / 0.4 / 0.8B (within one update): updates 1,220 / 2,441 / 4,882.
        starts = [R.stable_step("A", p) for p in ("0.25B", "0.5B")] + [R.decay_start(6_103)]
        self.assertEqual(starts, [1_220, 2_441, 4_882])
        for step, tokens in zip(starts, (0.2e9, 0.4e9, 0.8e9)):
            self.assertLess(abs(step * tpu - tokens), tpu)
        self.assertEqual(R.known_models(), ["50B", "A", "A_0.25B", "A_0.5B", "B", "B_0.25B", "B_0.5B",
                                            "C1", "C2", "smoke", "smoke_90u"])
        self.assertEqual(R.COMMON_TRAIN["--warmup-tokens"], "10000000")
        self.assertEqual(R.CKPT_50B_SHA256, "957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898")

    @unittest.skipIf(torch is None, "needs torch")
    def test_decay_rule_and_mixes_are_those_of_adapt_italian(self):
        warmup = -(-R.WARMUP_TOKENS // R.TOKENS_PER_UPDATE)
        for tokens in (25 * 10**7, 5 * 10**8, 10**9, 3 * 10**9, R.ARMS["smoke"]["end_tokens"], 90 * R.TOKENS_PER_UPDATE):
            steps = tokens // R.TOKENS_PER_UPDATE
            self.assertEqual(R.decay_start(steps), adapt_italian.decay_start(steps, R.DECAY_FRACTION, warmup))
        for spec in R.ARMS.values():
            self.assertIn(spec["replay_mix"], adapt_italian.REPLAY_MIXES)
        rows = {arm: adapt_italian.rows_per_source(R.ARMS[arm]["replay_share"], R.ARMS[arm]["replay_mix"])
                for arm in ("A", "C1", "B", "C2")}
        self.assertEqual(rows, {"A": {"it": 80}, "C1": {"it": 72, "l2": 4, "qa": 2, "style": 2},
                                "B": {"it": 64, "l2": 8, "qa": 4, "style": 4},
                                "C2": {"it": 48, "l2": 16, "qa": 8, "style": 8}})
        self.assertEqual(adapt_italian.SEQUENCES_PER_UPDATE, R.SEQUENCES_PER_UPDATE)

    def test_proposal_text_states_the_same_plan(self):
        proposal = REPO / "templates/PROPOSAL.md"
        if not proposal.exists():   # not uploaded to the instance (personal data)
            self.skipTest("PROPOSAL.md is only on the Mac")
        text = proposal.read_text()
        for phrase in ("6,103 updates × 163,840 tokens = 999,915,520", "0.2 / 0.4 / 0.8B", "branch endpoint (0.25 / 0.5 / 1B)",
                       "the ablations C1, C2 and D were dropped",
                       "C1 and C2 were brought back on 21 December 2026",
                       "10% (8 English sequences per update: 4 L2, 2 QA, 2 style) and 40% (32: 16 / 8 / 8)",
                       "the test split stays with the 50B, A and B",
                       "Warmup: 10M tokens", "linear to 0 over the last 20%", "Muon 8e-4 / AdamW 6e-4",
                       "`957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`",
                       "a recovery checkpoint every 1,000 updates", "every 250 updates (40,960,000 tokens)"):
            self.assertIn(phrase, text)
        for name, digest in R.ITALIAN_SHA256.items():
            self.assertIn(digest, text)
        self.assertIn("on the final checkpoints of A and B and on the unmodified 50B", text)

    def test_common_settings_are_the_course_launcher_settings(self):
        script = (REPO / "scripts/train.sh").read_text()
        for flag in ("--micro-batch", "--seq-len", "--attn", "--loss-backend", "--dtype", "--compile-mode",
                     "--log-interval", "--eval-interval", "--save-interval", "--seed"):
            value = re.search(rf"{flag} (\S+)", script).group(1)
            self.assertEqual(R.COMMON_TRAIN[flag], value, flag)
        self.assertEqual(R.COMMON_TRAIN["--eval-en-sequences"], re.search(r"--eval-sequences (\d+)", script).group(1))
        self.assertTrue(R.COMPILE_DEFAULT and "--compile " in script)
        for key in ("OMP_NUM_THREADS", "TORCHINDUCTOR_COMPILE_THREADS"):
            self.assertEqual(R.THREAD_ENV[key], re.search(rf'{key}="\$\{{{key}:-(\d+)\}}"', script).group(1))
        # Peak LR 1x = scripts/train.sh's --lr 6e-4 --muon-lr 8e-4 (the 50B's).
        self.assertIn("--lr 6e-4 --muon-lr 8e-4", script)
        self.assertEqual(R.COMMON_TRAIN["--lr-scale"], "1.0")

    def test_preflight_follows_the_setup_order(self):
        names = [step[0] for step in R.preflight_steps()]
        self.assertEqual(names, ["pip_freeze", "nvidia_smi", "check_starter", "verify_artifacts_none",
                                 "course_and_trackf_tests", "launcher_tests", "download_data", "validate_data",
                                 "english_sha256", "download_50b", "verify_artifacts_50b", "italian_sha256",
                                 "plan_constants", "debug"])
        steps = {step[0]: step for step in R.preflight_steps()}
        self.assertIn("--validate-data-only", steps["validate_data"][1])
        self.assertEqual(steps["validate_data"][3], {"CUDA_VISIBLE_DEVICES": ""})
        self.assertEqual(steps["english_sha256"][1], "sha256:../../baselines/3b/data.sha256")
        self.assertEqual(steps["download_50b"][1][-2:], ["--checkpoint", "50b"])
        self.assertEqual(steps["verify_artifacts_50b"][1][-2:], ["--checkpoints", "50b"])

    def test_evaluation_settings(self):
        self.assertEqual(R.EVAL_SETTINGS["en_val"][R.EVAL_SETTINGS["en_val"].index("--batch-size") + 1], "20")
        self.assertIn("--english", R.EVAL_SETTINGS["it_dev"])
        for kind in R.EVAL_SETTINGS:
            self.assertNotIn("--limit", R.EVAL_SETTINGS[kind])
            self.assertNotIn("--allow-test", R.EVAL_SETTINGS[kind])
        self.assertEqual(R.IT_BENCH_MODELS, ("50B", "A", "B", "C1", "C2"))
        self.assertEqual(R.TEST_MODELS, ("50B", "A", "B"))   # the ablation uses dev only (21 December)


class InstallTests(unittest.TestCase):
    """vast/constraints_3090.txt holds the tested versions, and `install` uses it and checks the result."""
    CONSTRAINTS = HERE / "constraints_3090.txt"

    def test_constraints_are_the_versions_tested_on_10_december(self):
        freeze = HERE.parent / "kaggle/runs/env_3090_mac_check_v1/pip_freeze.txt"
        if not freeze.exists():     # run records are not copied to the instance
            self.skipTest("run records are only on the Mac")
        tested = R.read_pins(freeze)
        pins = R.read_pins(self.CONSTRAINTS)
        self.assertEqual(pins, {**tested, "pip": "26.3.1"})
        self.assertIn(sha(freeze), self.CONSTRAINTS.read_text())
        self.assertIn("lm_eval @ git+", freeze.read_text())    # left out: pip refuses links as constraints

    def test_constraints_agree_with_the_course_pins(self):
        text = self.CONSTRAINTS.read_text()
        self.assertFalse([l for l in text.splitlines() if l.strip() and not l.startswith("#") and "==" not in l])
        pins = R.read_pins(self.CONSTRAINTS)
        install = (REPO / "scripts/install.sh").read_text()
        found = re.findall(r"\b(torch|einops|liger-kernel)==([\w.]+)", install)
        self.assertEqual(len(found), 3)
        for name, version in found:
            self.assertEqual(pins[R.package_key(name)], version, name)
        self.assertEqual(pins["datasets"], re.search(r"datasets==([\w.]+)", (REPO / "requirements.txt").read_text()).group(1))

    def test_version_check(self):
        pins = {"torch": "2.8.0", "numpy": "2.5.5", "liger-kernel": "0.8.4"}
        good = "torch==2.8.0+cu128\nnumpy==2.5.5\nliger_kernel==0.8.4\ntriton==3.4.0\nlm_eval @ git+https://x@d6de\n"
        self.assertEqual(R.version_mismatches(good, pins), [])
        self.assertEqual(R.version_mismatches(good.replace("numpy==2.5.5", "numpy==2.6.0"), pins),
                         ["numpy 2.6.0 (tested 2.5.5)"])
        self.assertEqual(R.version_mismatches("torch==2.9.0+cu128\n", pins), ["torch 2.9.0+cu128 (tested 2.8.0)"])

    def run_install(self, freeze, *argv):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "vast").mkdir()
        shutil.copy(self.CONSTRAINTS, root / "vast/constraints_3090.txt")
        calls = []

        def fake_run_logged(cmd, log, cwd, env=None, name="", **kw):
            calls.append((name, dict(env or {})))
            return {"name": name, "exit": 0}
        out = io.StringIO()
        with patch.object(R, "L", R.Layout(root)), patch.object(R.shutil, "which", lambda name: "/usr/bin/" + name), \
                patch.object(R, "run_logged", fake_run_logged), patch.object(R, "capture", lambda cmd, **kw: (0, freeze)), \
                contextlib.redirect_stdout(out):
            code = R.main(["--root", str(root), "install", *argv])
        log = R.read_jsonl(root / "install_logs/install_log.jsonl")
        return root, code, calls, log, out.getvalue()

    def test_install_uses_the_tested_versions_and_checks_them(self):
        tested = "\n".join(f"{n}=={v}" for n, v in R.read_pins(self.CONSTRAINTS).items()).replace(
            "torch==2.8.0", "torch==2.8.0+cu128")
        root, code, calls, log, out = self.run_install(tested)
        self.assertEqual(code, 0, out)
        self.assertEqual([name for name, _ in calls], ["install_sh", "requirements_eval", "pip_freeze"])
        for _, env in calls:
            self.assertEqual(env["PIP_CONSTRAINT"], str((root / "vast/constraints_3090.txt").resolve()))
            self.assertEqual(env["PIP_EXTRA_INDEX_URL"], "https://pypi.org/simple")
        self.assertEqual(log[-1]["mismatches"], [])
        # a version that is not the tested one stops the install
        _, code, _, log, out = self.run_install(tested.replace("pandas==3.1.2", "pandas==2.3.3"))
        self.assertEqual(code, 1)
        self.assertIn("pandas 2.3.3 (tested 3.1.2)", out)
        self.assertEqual(log[-1]["mismatches"], ["pandas 2.3.3 (tested 3.1.2)"])

    def test_install_without_constraints_is_the_plain_course_installer(self):
        _, code, calls, log, _ = self.run_install("pandas==2.3.3\n", "--no-constraints")
        self.assertEqual(code, 0)
        self.assertTrue(all(env == {} for _, env in calls))
        self.assertEqual(log[-1]["pinned"], 0)


@unittest.skipIf(torch is None, "needs torch")
class LauncherRunTests(unittest.TestCase):
    """Real tiny runs through the launcher; GPU queries and the environment record are stand-ins."""

    @classmethod
    def setUpClass(cls):
        class Data(T.AdaptItalianTests):
            pass
        Data.setUpClass()
        cls.data = Data
        cls.addClassCleanup(Data.tearDownClass)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "trackf"
        self.root.mkdir()
        (self.root / "miniple-challenge").symlink_to(REPO, target_is_directory=True)
        (self.root / "vast").symlink_to(HERE, target_is_directory=True)
        layout = R.Layout(self.root)
        layout.python = Path(sys.executable)
        layout.italian, layout.english = self.data.it_dir, self.data.en_dir
        tiny = {"--lr-scale": "1.0", "--warmup-tokens": str(2 * TPU), "--decay-fraction": "0.2", "--seq-len": "8",
                "--micro-batch": "20", "--dtype": "fp32", "--attn": "sdpa", "--loss-backend": "chunked",
                "--eval-interval": "5", "--eval-it-sequences": "4", "--eval-en-sequences": "4", "--eval-batch": "2",
                "--save-interval": "4", "--log-interval": "1", "--seed": "1337", "--device": "cpu",
                "--english-manifest": str(self.data.manifest)}
        arms = {"A": {"replay_share": 0.2, "replay_mix": "l2_qa_style", "end_tokens": 20 * TPU,
                      "branches": {"15u": 15 * TPU}},
                "X": {"replay_share": 0.2, "replay_mix": "l2_qa_style", "end_tokens": 15 * TPU, "branches": {}},
                "B": {"replay_share": 0.0, "replay_mix": "l2_qa_style", "end_tokens": 10 * TPU, "branches": {}}}
        self.gpu = {"available": True, "name": "Fake 3090", "uuid": "GPU-0000-test", "driver_version": "0"}
        for target, value in [("L", layout), ("ARMS", arms), ("COMMON_TRAIN", tiny), ("TOKENS_PER_UPDATE", TPU),
                              ("CKPT_50B", str(self.data.init)), ("CKPT_50B_SHA256", sha(self.data.init)),
                              ("gpu_info", lambda: dict(self.gpu)), ("gpu_compute_pids", lambda uuid=None: []),
                              ("gpu_report", lambda: (0, "Power Limit : 350.00 W (fake -q report)")),
                              ("software_info", lambda: {"python": sys.version.split()[0], "torch": torch.__version__})]:
            p = patch.object(R, target, value)
            p.start()
            self.addCleanup(p.stop)

    def main(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = R.main(list(argv))
        return code, out.getvalue()

    def make_session(self, hashes=None):
        session = R.L.sessions / f"20260101T00000{len(list(R.L.sessions.glob('*'))) if R.L.sessions.exists() else 0}Z_test"
        session.mkdir(parents=True)
        (session / "preflight.json").write_text(json.dumps(
            {"status": "passed", "gpu_uuid": self.gpu["uuid"], "code_sha256": hashes or R.code_hashes()}))
        return session

    def segments(self, run):
        return R.read_jsonl(R.L.runs / run / "segments.jsonl")

    def weights(self, path):
        return torch.load(path, map_location="cpu", weights_only=False)["model"]

    def assertSameWeights(self, a, b):
        wa, wb = self.weights(a), self.weights(b)
        self.assertEqual(wa.keys(), wb.keys())
        for key in wa:
            self.assertTrue(torch.equal(wa[key], wb[key]), key)

    # ---------------------------------------------------------------- preflight
    def test_preflight_records_every_step_and_stops_at_the_first_failure(self):
        steps = [("one", ["true"], self.root, {}), ("two", ["false"], self.root, {}), ("three", ["true"], self.root, {})]
        with patch.object(R, "preflight_steps", lambda: steps):
            code, _ = self.main("preflight")
            self.assertEqual(code, 1)
            session = sorted(R.L.sessions.glob("*"))[-1]
            result = json.loads((session / "preflight.json").read_text())
            self.assertEqual((result["status"], result["failed_step"]), ("failed", "two"))
            self.assertEqual([s["name"] for s in result["steps"]], ["one", "two"])
            self.assertEqual(len(R.read_jsonl(session / "session_log.jsonl")), 2)
            self.assertTrue((session / "environment.json").exists())
            self.assertIn("Power Limit", (session / "nvidia_smi_q.txt").read_text())   # power/clock policy
            env_record = json.loads((session / "environment.json").read_text())
            self.assertEqual((env_record["nvidia_smi_q"]["file"], env_record["nvidia_smi_q"]["exit"]),
                             ("nvidia_smi_q.txt", 0))
            # train refuses after a failed preflight
            code, out = self.main("train", "A", "--no-compile")
            self.assertEqual(code, 2)
            self.assertIn("did not pass", out)
            # a new preflight is a new session; nothing is overwritten
            steps[1] = ("two", ["true"], self.root, {})
            code, _ = self.main("preflight")
            self.assertEqual(code, 0)
            self.assertEqual(len(list(R.L.sessions.glob("*/preflight.json"))), 2)

    def test_train_needs_a_preflight_on_this_gpu_with_this_code(self):
        code, out = self.main("train", "A", "--no-compile")
        self.assertEqual(code, 2)
        self.assertIn("run `preflight` first", out)
        changed = dict(R.code_hashes(), **{"miniple-challenge/train.py": "0" * 64})
        self.make_session(changed)
        code, out = self.main("train", "A", "--no-compile")
        self.assertIn("code changed since the preflight", out)
        self.make_session()
        self.gpu["uuid"] = "GPU-another"
        code, out = self.main("train", "A", "--no-compile")
        self.assertIn("this is GPU-another", out)

    # ---------------------------------------------------------------- training
    def test_fresh_run_is_recorded_and_not_repeated(self):
        self.make_session()
        code, out = self.main("train", "A", "--no-compile")
        self.assertEqual(code, 0, out)
        run = R.L.runs / "A"
        self.assertEqual((run / "status").read_text().strip(), "complete")
        start, end = self.segments("A")
        self.assertEqual((start["mode"], start["from_update"], start["segment"]), ("fresh", 0, 1))
        self.assertEqual(start["from_checkpoint_sha256"], sha(self.data.init))
        self.assertIn("--init-sha256", start["command"])
        self.assertNotIn("--compile", start["command"])
        self.assertEqual(start["gpu"]["uuid"], "GPU-0000-test")
        self.assertEqual(start["env"]["CUDA_VISIBLE_DEVICES"], "GPU-0000-test")
        self.assertEqual(start["env"]["OMP_NUM_THREADS"], "4")
        self.assertEqual((end["outcome"], end["last_logged_update"], end["exit"]), ("complete", 20, 0))
        hashes = json.loads((run / "hashes.json").read_text())
        self.assertEqual(set(hashes), {"final.pt", "stable_000012.pt", "stable_000016.pt"})
        self.assertEqual(hashes["final.pt"], sha(run / "final.pt"))
        lineage = json.loads((run / "lineage.json").read_text())
        self.assertEqual(lineage["final.pt"]["started_from_sha256"], sha(self.data.init))
        self.assertIn("update     20/20", (run / "train.log").read_text())
        session_log = R.read_jsonl(sorted(R.L.sessions.glob("*"))[-1] / "session_log.jsonl")
        self.assertEqual(session_log[-1]["exit"], 0)
        segment_dir = sorted(R.L.sessions.glob("*"))[-1] / "segments" / "A_01"
        self.assertIn("Power Limit", (segment_dir / "nvidia_smi_q.txt").read_text())
        # running it again does nothing
        code, out = self.main("train", "A", "--no-compile")
        self.assertEqual(code, 0)
        self.assertIn("already complete", out)
        self.assertEqual(len(self.segments("A")), 2)

    def write_crashing_entry(self, crash_at):
        marker = Path(self.tmp.name) / "crashed_once"
        wrapper = Path(self.tmp.name) / "crash_once.py"
        wrapper.write_text(textwrap.dedent(f"""
            import os, sys
            sys.path.insert(0, {str(REPO)!r})
            import adapt_italian
            original = adapt_italian.log_metrics
            def log_metrics(out_dir, event, **values):
                original(out_dir, event, **values)
                if event == "train" and values.get("step") == {crash_at} and not os.path.exists({str(marker)!r}):
                    open({str(marker)!r}, "w").close()
                    os._exit(137)   # as if the process were killed (out of memory, lost machine)
            adapt_italian.log_metrics = log_metrics
            adapt_italian.main()
        """))
        return wrapper

    def test_interrupted_run_resumes_to_the_same_weights(self):
        self.make_session()
        self.main("train", "A", "--no-compile")
        reference = Path(self.tmp.name) / "reference_final.pt"
        shutil.copy(R.L.runs / "A" / "final.pt", reference)
        shutil.move(str(R.L.runs / "A"), str(Path(self.tmp.name) / "A_reference"))

        with patch.object(R, "TRAIN_ENTRY", str(self.write_crashing_entry(10))):
            code, out = self.main("train", "A", "--no-compile")
            self.assertNotEqual(code, 0)
            self.assertEqual((R.L.runs / "A" / "status").read_text().strip(), "interrupted")
            code, out = self.main("train", "A", "--no-compile")
            self.assertEqual(code, 0, out)
        records = self.segments("A")
        self.assertEqual([r["event"] for r in records], ["segment_start", "segment_end"] * 2)
        first_end, second = records[1], records[2]
        self.assertEqual((first_end["outcome"], first_end["last_logged_update"]), ("interrupted", 10))
        self.assertEqual((second["mode"], second["from_update"]), ("resume", 8))
        self.assertTrue(second["from_checkpoint"].endswith("latest.pt"))
        self.assertEqual((second["replayed_updates"], second["duplicate_log_updates"]), (2, [9, 10]))
        self.assertIsNotNone(second["downtime_seconds"])
        self.assertTrue(second["previous_segment_end_recorded"])
        self.assertSameWeights(R.L.runs / "A" / "final.pt", reference)

    def test_resume_uses_the_most_advanced_checkpoint(self):
        self.make_session()
        with patch.object(R, "TRAIN_ENTRY", str(self.write_crashing_entry(18))):
            self.main("train", "A", "--no-compile")     # leaves stable_000012, stable_000016 and latest (16)
            self.assertEqual(self.main("train", "A", "--no-compile")[0], 0)
        second = self.segments("A")[2]
        self.assertEqual((second["from_update"], second["replayed_updates"]), (16, 2))

    def test_resume_after_the_launcher_itself_was_lost(self):
        self.make_session()
        with patch.object(R, "TRAIN_ENTRY", str(self.write_crashing_entry(10))):
            self.main("train", "A", "--no-compile")
        path = R.L.runs / "A" / "segments.jsonl"
        path.write_text(path.read_text().splitlines()[0] + "\n")    # no end record, as after a lost machine
        code, out = self.main("train", "A", "--no-compile")
        self.assertEqual(code, 0, out)
        second = self.segments("A")[1]
        self.assertFalse(second["previous_segment_end_recorded"])
        self.assertIsNotNone(second["downtime_seconds"])

    def test_training_code_may_not_change_between_segments(self):
        self.make_session()
        with patch.object(R, "TRAIN_ENTRY", str(self.write_crashing_entry(10))):
            self.main("train", "A", "--no-compile")
        changed = dict(R.code_hashes(), **{"miniple-challenge/adapt_italian.py": "1" * 64})
        with patch.object(R, "code_hashes", lambda: changed):
            self.make_session(changed)          # even after a new preflight
            code, out = self.main("train", "A", "--no-compile")
        self.assertEqual(code, 2)
        self.assertIn("training code changed since the first segment", out)

    def test_branch_equals_a_direct_shorter_run_and_records_lineage(self):
        self.make_session()
        code, out = self.main("branch", "A", "15u", "--no-compile")
        self.assertEqual(code, 2)
        self.assertIn("does not exist yet", out)
        self.assertEqual(self.main("train", "A", "--no-compile")[0], 0)
        code, out = self.main("branch", "A", "15u", "--no-compile")
        self.assertEqual(code, 0, out)
        start = self.segments("A_15u")[0]
        self.assertEqual((start["mode"], start["from_update"]), ("branch", 12))
        self.assertTrue(start["from_checkpoint"].endswith("stable_000012.pt"))
        self.assertNotIn("--branch-tokens", start["command"])
        lineage = json.loads((R.L.runs / "A_15u" / "lineage.json").read_text())
        self.assertEqual(lineage["final.pt"]["started_from_sha256"], sha(R.L.runs / "A" / "stable_000012.pt"))
        self.assertEqual(self.main("train", "X", "--no-compile")[0], 0)
        self.assertSameWeights(R.L.runs / "A_15u" / "final.pt", R.L.runs / "X" / "final.pt")

    def test_refusals(self):
        self.make_session()
        run = R.L.runs / "B"
        run.mkdir(parents=True)
        (run / "metrics.jsonl").write_text(json.dumps({"event": "start", "step": 0}) + "\n")
        code, out = self.main("train", "B", "--no-compile")
        self.assertIn("no checkpoint to resume from", out)
        code, out = self.main("train", "B", "--no-compile", "--restart-fresh")
        self.assertEqual(code, 0, out)
        self.assertEqual(len(list(R.L.runs.glob("B.set_aside_*"))), 1)
        self.assertIn("moved to B.set_aside_", self.segments("B")[0]["note"])
        # a run ended by a stopping condition is not resumed by the launcher
        with open(run / "metrics.jsonl", "a") as log:
            log.write(json.dumps({"event": "stopped", "reason": "english_loss"}) + "\n")
        (run / "final.pt").rename(run / "final_moved.pt")
        code, out = self.main("train", "B", "--no-compile")
        self.assertIn("stopped by a stopping condition", out)
        # a second launcher on the same run
        (R.L.runs / "X").mkdir()
        with open(R.L.runs / "X" / "job.lock", "w") as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            code, out = self.main("train", "X", "--no-compile")
        self.assertIn("another launcher", out)
        self.assertEqual(self.main("train", "nope")[0], 2)
        self.assertEqual(self.main("branch", "A", "7B")[0], 2)

    def test_waits_while_another_process_uses_the_gpu(self):
        self.make_session()
        answers = [["4242"], ["4242"], []]
        with patch.object(R, "gpu_compute_pids", lambda uuid=None: answers.pop(0) if answers else []), \
                patch.object(R.time, "sleep", lambda s: None):
            code, out = self.main("train", "B", "--no-compile")
        self.assertEqual(code, 0, out)
        waits = R.read_jsonl(R.L.runs / "B" / "job.log.jsonl")
        self.assertEqual([w["waiting_for_gpu"] for w in waits], [["4242"], ["4242"]])

    # ---------------------------------------------------------------- evaluation
    def fake_evaluators(self):
        fake = Path(self.tmp.name) / "fake_eval.py"
        calls = Path(self.tmp.name) / "calls.jsonl"
        fake.write_text(textwrap.dedent(f"""
            import json, sys
            from pathlib import Path
            argv = sys.argv[1:]
            with open({str(calls)!r}, "a") as f:
                f.write(json.dumps(argv) + "\\n")
            if "--out-dir" in argv:
                out = Path(argv[argv.index("--out-dir") + 1]); out.mkdir(parents=True)
                (out / "summary.json").write_text("{{}}")
            else:
                out = Path(argv[argv.index("--out") + 1]); out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text("{{}}")
        """))
        settings = {k: [str(fake), *v[1:], "--script", v[0]] for k, v in R.EVAL_SETTINGS.items()}
        return settings, calls

    def test_evaluations_follow_the_plan_and_never_overwrite(self):
        self.make_session()
        self.assertEqual(self.main("train", "A", "--no-compile")[0], 0)
        self.assertEqual(self.main("branch", "A", "15u", "--no-compile")[0], 0)
        settings, calls = self.fake_evaluators()
        with patch.object(R, "EVAL_SETTINGS", settings):
            self.assertEqual(self.main("evaluate", "A")[0], 0)
            self.assertEqual(self.main("evaluate", "A_15u")[0], 0)
            self.assertEqual(self.main("evaluate", "50B")[0], 0)
            done = [json.loads(l) for l in calls.read_text().splitlines()]
            scripts = [c[c.index("--script") + 1] for c in done]
            self.assertEqual(scripts, ["scripts/evaluate_loss_it.py", "scripts/evaluate_loss.py", "scripts/evaluate.py",
                                       "scripts/evaluate_it_benchmarks.py",                     # A: final of a main arm
                                       "scripts/evaluate_loss_it.py", "scripts/evaluate_loss.py", "scripts/evaluate.py",
                                       "scripts/evaluate_loss_it.py", "scripts/evaluate_loss.py", "scripts/evaluate.py",
                                       "scripts/evaluate_it_benchmarks.py"])                    # 50B
            self.assertEqual(done[0][done[0].index("--checkpoint") + 1], str(R.L.runs / "A" / "final.pt"))
            self.assertEqual(done[0][done[0].index("--data-dir") + 1], str(self.data.it_dir))
            self.assertEqual(done[8][done[8].index("--checkpoint") + 1], str(self.data.init))
            self.assertFalse(any("--limit" in c or "--allow-test" in c for c in done))
            # again: everything is already there, nothing runs
            self.assertEqual(self.main("evaluate", "A")[0], 0)
            self.assertEqual(len(calls.read_text().splitlines()), 11)
            # an interrupted benchmark folder is kept aside, then the benchmarks run again
            (R.L.evals / "A" / "it_bench" / "summary.json").unlink()
            self.assertEqual(self.main("evaluate", "A")[0], 0)
            self.assertEqual(len(list((R.L.evals / "A").glob("it_bench.incomplete_*"))), 1)
            # quick check: limits, separate folder
            self.assertEqual(self.main("evaluate", "A_15u", "--quick")[0], 0)
            quick = [json.loads(l) for l in calls.read_text().splitlines()][-4:]
            self.assertIn("--max-windows", quick[0])
            self.assertIn("--limit", quick[2])
            self.assertTrue((R.L.evals / "A_15u_quick" / "it_bench" / "summary.json").exists())
            self.assertEqual(self.main("evaluate", "C9")[0], 2)
            self.assertEqual(self.main("evaluate", "B")[0], 2)    # B has no final.pt yet

    def test_final_test_runs_once_after_the_dev_evaluations(self):
        self.make_session()
        for name in ("A", "B"):
            run = R.L.runs / name
            run.mkdir(parents=True)
            shutil.copy(self.data.init, run / "final.pt")
            (run / "metrics.jsonl").write_text(json.dumps({"event": "complete", "tokens": 1}) + "\n")
        settings, calls = self.fake_evaluators()
        code, out = self.main("final-test")
        self.assertIn("first finish the dev evaluations", out)
        for name in ("50B", "A", "B"):
            (R.L.evals / name).mkdir(parents=True)
            (R.L.evals / name / "it_dev.json").write_text("{}")
        with patch.object(R, "EVAL_SETTINGS", settings):
            code, out = self.main("final-test")
        self.assertEqual(code, 0, out)
        done = [json.loads(l) for l in calls.read_text().splitlines()]
        self.assertEqual(len(done), 3)
        for argv in done:
            self.assertIn("--allow-test", argv)
            self.assertEqual(argv[argv.index("--splits") + 1], "test")
        code, out = self.main("final-test")
        self.assertIn("scored once", out)

    # ---------------------------------------------------------------- status and hashes
    def test_status_and_hashes(self):
        self.make_session()
        self.assertEqual(self.main("train", "B", "--no-compile")[0], 0)
        code, out = self.main("status")
        self.assertEqual(code, 0)
        self.assertIn("B ", out)
        self.assertIn("complete", out)
        code, out = self.main("hashes")
        manifest = (self.root / "MANIFEST.sha256").read_text().splitlines()
        listed = dict(reversed(line.split(maxsplit=1)) for line in manifest)
        self.assertEqual(listed["runs/B/final.pt"], sha(R.L.runs / "B" / "final.pt"))
        self.assertNotIn("runs/B/job.lock", listed)
        self.assertEqual(self.main("--root", str(self.root), "hashes")[0], 0)


if __name__ == "__main__":
    unittest.main()
