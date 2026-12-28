"""Checks of vast/mac_sync.py with a local folder standing in for the instance (no network, no ssh).

Run from the Track F folder:  python -m unittest discover -s vast -p "test_*.py"
On the instance there is no git repository: the tests that need one are skipped there.
"""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import mac_sync as M          # noqa: E402


def in_git_repo() -> bool:
    return shutil.which("git") is not None and subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"], cwd=HERE, capture_output=True).returncode == 0


def head_has_launcher() -> bool:
    return in_git_repo() and subprocess.run(["git", "cat-file", "-e", "HEAD:vast/run_3090.py"], cwd=HERE,
                                            capture_output=True).returncode == 0


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class MacSyncTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.remote = M.LocalRemote(str(self.base / "instance"))
        p = patch.object(M, "UNSAFE_BACKUP_PREFIXES", ("/nonexistent-prefix",))   # temp folders are fine here
        p.start()
        self.addCleanup(p.stop)

    def run_main(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = M.main(list(argv), remote=self.remote)
        return code, out.getvalue()

    # ---------------------------------------------------------------- guards
    def test_forbidden_words_are_stored_only_as_hashes(self):
        self.assertEqual(len(M.FORBIDDEN_SHA256), 2)
        folder = self.base / "upload"
        (folder / "sub").mkdir(parents=True)
        (folder / "ok.py").write_text("print('hello')\n")
        with patch.object(M, "FORBIDDEN_SHA256", {sha(b"zzsecretzz")}):
            self.assertEqual(M.personal_data_hits(folder), [])
            (folder / "sub" / "notes.md").write_text("Author: ZZSecretZZ, 2026\n")
            self.assertEqual(M.personal_data_hits(folder), ["sub/notes.md"])

    def test_backup_folder_must_be_stable_and_outside_the_repo(self):
        with patch.object(M, "UNSAFE_BACKUP_PREFIXES", ("/tmp", "/private/tmp", "/var/folders", "/private/var/folders")):
            for path in ("/tmp/x", "/private/tmp/x", "/var/folders/ab/x"):
                with self.assertRaises(M.SyncError):
                    M.check_backup_dir(path)
        with self.assertRaises(M.SyncError):
            M.check_backup_dir(str(M.REPO_ROOT / "backup"))
        self.assertTrue(M.check_backup_dir(str(self.base / "backup")).is_dir())

    def test_uncommitted_code_is_refused(self):
        with patch.object(M, "git", lambda *a: " M miniple-challenge/adapt_italian.py\n M miniple-challenge/templates/PROPOSAL.md"):
            with self.assertRaises(M.SyncError):
                M.check_clean_tree()
        with patch.object(M, "git", lambda *a: " M miniple-challenge/templates/PROPOSAL.md"):
            M.check_clean_tree()     # the PROPOSAL is never uploaded

    def italian_copy(self):
        folder = self.base / "italian"
        folder.mkdir()
        listing = {}
        for name in ("train_it.bin", "dev_it.bin", "test_it.bin"):
            data = name.encode() * 100
            (folder / name).write_bytes(data)
            listing[name] = sha(data)
        (folder / "metadata.json").write_text("{}")
        (folder / "data.sha256").write_text("".join(f"{d}  {n}\n" for n, d in listing.items()))
        return folder, listing

    def test_italian_corpus_must_be_data_it_v3(self):
        folder, listing = self.italian_copy()
        with self.assertRaises(M.SyncError):         # the real hashes of data_it_v3
            M.check_italian_local(folder)
        with patch.object(M, "ITALIAN_SHA256", listing):
            M.check_italian_local(folder)
            (folder / "dev_it.bin").write_bytes(b"changed")
            with self.assertRaises(M.SyncError):
                M.check_italian_local(folder)

    # ---------------------------------------------------------------- push
    @unittest.skipUnless(head_has_launcher(), "needs the git repository with vast/ committed")
    def test_staged_code_is_the_commit_without_the_proposal_and_without_personal_data(self):
        stage = self.base / "stage"
        stage.mkdir()
        commit = M.git("rev-parse", "HEAD")
        version = M.stage_code(stage, commit)     # raises if personal data were found
        self.assertTrue((stage / "miniple-challenge/adapt_italian.py").exists())
        self.assertTrue((stage / "vast/run_3090.py").exists())
        self.assertFalse((stage / "miniple-challenge/templates/PROPOSAL.md").exists())
        self.assertFalse((stage / "miniple-challenge/templates/REPORT.md").exists())   # names (28 Dec 2026)
        self.assertFalse((stage / "vast/records").exists())          # Mac-side record cards (21 Dec 2026)
        self.assertIn(f"commit {commit}", (stage / "CODE_VERSION.txt").read_text())
        self.assertEqual(version["commit"], commit)
        self.assertFalse(any(p.suffix in {".pt", ".bin"} and p.stat().st_size > 50_000_000 for p in stage.rglob("*")))

    @unittest.skipUnless(head_has_launcher(), "needs the git repository with vast/ committed")
    def test_push_sends_code_and_corpus_and_restores_runs_and_evals_without_overwriting(self):
        folder, listing = self.italian_copy()
        backup = self.base / "backup"
        (backup / "runs/A").mkdir(parents=True)
        (backup / "runs/A/latest.pt").write_bytes(b"mac copy")
        (backup / "runs/A/metrics.jsonl").write_text("{}\n")
        (backup / "runs/B").mkdir(parents=True)
        (backup / "runs/B/final.pt").write_bytes(b"B weights")
        (backup / "evals/50B").mkdir(parents=True)
        (backup / "evals/50B/it_dev.json").write_text('{"bpb": 2.2}')
        instance = Path(self.remote.root)
        (instance / "runs/A").mkdir(parents=True)
        (instance / "runs/A/metrics.jsonl").write_text("newer on the instance\n")
        with patch.object(M, "ITALIAN_SHA256", listing), patch.object(M, "check_clean_tree", lambda: None), \
                patch.object(M, "next_vast_tag", lambda commit: None):    # no tag from the tests
            code, out = self.run_main("push", "--italian-dir", str(folder), "--restore-run", "A", "--restore-run", "B",
                                      "--restore-eval", "50B", "--backup-dir", str(backup))
        self.assertEqual(code, 0, out)
        self.assertTrue((instance / "miniple-challenge/train.py").exists())
        self.assertTrue((instance / "vast/mac_sync.py").exists())
        self.assertFalse((instance / "miniple-challenge/templates/PROPOSAL.md").exists())
        self.assertFalse((instance / "miniple-challenge/templates/REPORT.md").exists())
        self.assertFalse((instance / "vast/records").exists())
        self.assertTrue((instance / "CODE_VERSION.txt").exists())
        for name, digest in listing.items():
            self.assertEqual(sha((instance / M.ITALIAN_DIR / name).read_bytes()), digest)
        self.assertEqual((instance / "runs/A/latest.pt").read_bytes(), b"mac copy")
        self.assertEqual((instance / "runs/A/metrics.jsonl").read_text(), "newer on the instance\n")
        self.assertIn("runs/A: the instance already had different versions of ['runs/A/metrics.jsonl']", out)
        self.assertEqual((instance / "runs/B/final.pt").read_bytes(), b"B weights")
        self.assertEqual((instance / "evals/50B/it_dev.json").read_text(), '{"bpb": 2.2}')
        self.assertIn("RESTORED evals/50B: 1 files identical", out)
        # names that are not a run or model, and runs that were never saved, are refused
        for bad in ("../A", "missing"):
            with self.assertRaises(M.SyncError):
                M.restore(self.remote, backup, "runs", bad)

    # ---------------------------------------------------------------- pull
    def fake_instance(self):
        instance = Path(self.remote.root)
        (instance / "vast").mkdir(parents=True)
        for name in ("run_3090.py",):
            shutil.copy(HERE / name, instance / "vast" / name)
        files = {"runs/A/final.pt": b"weights", "runs/A/metrics.jsonl": b'{"event": "train"}\n',
                 "runs/A/job.lock": b"", "runs/A/latest.pt.tmp": b"partial", "evals/A/it_dev.json": b"{}",
                 "sessions/s1/preflight.json": b"{}", "miniple-challenge/data/ultrafineweb_3b/decay_l2.bin": b"english"}
        for rel, data in files.items():
            (instance / rel).parent.mkdir(parents=True, exist_ok=True)
            (instance / rel).write_bytes(data)
        return instance

    def test_pull_copies_results_only_and_checks_them(self):
        instance = self.fake_instance()
        backup = self.base / "backup"
        code, out = self.run_main("pull", "--backup-dir", str(backup))
        self.assertEqual(code, 0, out)
        self.assertEqual((backup / "runs/A/final.pt").read_bytes(), b"weights")
        self.assertTrue((backup / "evals/A/it_dev.json").exists())
        self.assertTrue((backup / "sessions/s1/preflight.json").exists())
        self.assertFalse((backup / "runs/A/job.lock").exists())
        self.assertFalse((backup / "runs/A/latest.pt.tmp").exists())
        self.assertFalse(any("ultrafineweb" in str(p) for p in backup.rglob("*")))   # no English corpus
        log = [json.loads(l) for l in (backup / "pull_log.jsonl").read_text().splitlines()]
        self.assertEqual((log[-1]["differs"], log[-1]["missing"]), ([], []))
        self.assertGreaterEqual(log[-1]["verified"], 4)
        # a copy that does not match the instance's hash is reported
        (backup / "runs/A/final.pt").write_bytes(b"corrupted")
        result = M.verify_against_manifest(backup)
        self.assertEqual(result["differs"], ["runs/A/final.pt"])
        # the next pull copies it again; nothing is deleted on the Mac
        (backup / "runs/A/note_only_on_mac.txt").write_text("kept")
        (instance / "runs/A/metrics.jsonl").write_bytes(b'{"event": "train"}\n{"event": "train"}\n')
        code, out = self.run_main("pull", "--backup-dir", str(backup))
        self.assertEqual(code, 0, out)
        self.assertEqual((backup / "runs/A/final.pt").read_bytes(), b"weights")
        self.assertTrue((backup / "runs/A/note_only_on_mac.txt").exists())
        self.assertEqual(len((backup / "runs/A/metrics.jsonl").read_text().splitlines()), 2)
        self.assertEqual(json.loads((backup / "pull_log.jsonl").read_text().splitlines()[-1])["differs"], [])

    def test_a_change_that_keeps_size_and_time_is_copied_by_content(self):
        instance = self.fake_instance()
        backup = self.base / "backup"
        self.assertEqual(self.run_main("pull", "--backup-dir", str(backup))[0], 0)
        target = instance / "runs/A/final.pt"
        stat = target.stat()
        target.write_bytes(b"WEIGHTS")                       # same size
        same_second = stat.st_mtime_ns // 10**9 * 10**9 + (123 if stat.st_mtime_ns % 10**9 != 123 else 456)
        os.utime(target, ns=(stat.st_atime_ns, same_second))   # rewritten in the same second: rsync's quick check skips it
        code, out = self.run_main("pull", "--backup-dir", str(backup))
        self.assertEqual(code, 0, out)
        self.assertEqual((backup / "runs/A/final.pt").read_bytes(), b"WEIGHTS")
        last = json.loads((backup / "pull_log.jsonl").read_text().splitlines()[-1])
        self.assertTrue(last["recopied_by_content"])
        self.assertEqual(last["differs"], [])

    def test_remote_commands_use_batch_mode_ssh(self):
        remote = M.Remote("root@203.0.113.5", 41099)
        self.assertEqual(remote.ssh[:3], ["ssh", "-p", "41099"])
        self.assertIn("BatchMode=yes", remote.ssh)
        self.assertEqual(remote.path("runs/"), "root@203.0.113.5:/workspace/trackf/runs/")


if __name__ == "__main__":
    unittest.main()
