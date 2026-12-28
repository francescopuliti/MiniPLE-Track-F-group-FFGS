#!/usr/bin/env python3
"""Track F: send code and data from the Mac to the Vast.ai instance, and copy the results back to the Mac.

The Mac always starts the transfer (ssh, with the key kept in the macOS keychain), so the rented
machine never holds any password or key of ours. Nothing is ever deleted, on either side.

  push  --host root@IP --port N --italian-dir DIR [--restore-run NAME ...] [--restore-eval NAME ...] [--backup-dir DIR]
        Sends the code exactly as committed in git (an archive of miniple-challenge/ and vast/,
        without templates/PROPOSAL.md and templates/REPORT.md, checked for personal data) plus
        CODE_VERSION.txt, and the
        Italian corpus data_it_v3, whose hashes are checked against the PROPOSAL on both sides.
        It can also send runs and evaluations saved on the Mac, to continue a run on a new instance
        or to score the final test there. These never replace files already on the instance, and
        each one is compared with the Mac's copy by sha256. After the first successful push of a
        commit, the commit gets the tag vast-code-vN.
  pull  --host root@IP --port N --backup-dir DIR [--every MINUTES]
        Copies runs/, evals/, sessions/ and MANIFEST.sha256 into DIR, then checks every copied file
        against the hashes made on the instance. The English corpus is never copied (the course's
        L3 licence notice does not allow us to share it again).

It runs with the Mac's own python3 (3.9 or later) and needs only the standard library.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent                       # the Track F git repository
sys.path.insert(0, str(HERE))
from run_3090 import ITALIAN_DIR, ITALIAN_SHA256   # noqa: E402  (the plan values live in one place only)

REMOTE_ROOT = "/workspace/trackf"
PULL_DIRS = ("runs", "evals", "sessions")
PULL_EXCLUDE = ("job.lock", "*.tmp", "__pycache__")
# sha256 of lower-case words that must never leave the Mac (surnames; the student-ID and e-mail entries are
# left out of the public copy, because the hash of a short number can be reversed by trying them all).
# We store only their hashes, not the words, so this file itself can be uploaded safely.
FORBIDDEN_SHA256 = {
    "ea105fc5936e8d2ecaebedcd4c9f47f39b20e4ce09e4e5eef646f75bbea39ecc",
    "f53de502d7bfd396ea871e085a734f1abeac894f0aa9d9037dc63e11b1d523b3",
}
# macOS empties these folders by itself, so a backup there could disappear.
UNSAFE_BACKUP_PREFIXES = ("/tmp", "/private/tmp", "/var/folders", "/private/var/folders")


class SyncError(RuntimeError):
    """A transfer or a check failed; main() prints the message and exits with code 2."""
    pass


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


class Remote:
    """The instance, reached with ssh.

    BatchMode means ssh never asks for a password: the key must already be loaded in the ssh agent.
    The keep-alive options make a dead connection fail after about three minutes instead of hanging.
    """

    def __init__(self, host: str, port: int, root: str = REMOTE_ROOT):
        self.host, self.port, self.root = host, port, root
        self.ssh = ["ssh", "-p", str(port), "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
                    "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6"]

    def run(self, command: str, check: bool = True) -> str:
        """Run a shell command on the instance, inside the remote root folder; return its output."""
        root = shlex.quote(self.root)
        done = subprocess.run(self.ssh + [self.host, f"mkdir -p {root} && cd {root} && {command}"],
                              capture_output=True, text=True)
        if check and done.returncode != 0:
            raise SyncError(f"remote command failed ({done.returncode}): {command}\n{done.stdout}{done.stderr}")
        return done.stdout

    def rsync(self, sources: list[str], dest: str, options: list[str]) -> None:
        """Copy with rsync over the same ssh settings. --partial keeps half-copied big files, so a retry can continue."""
        cmd = ["rsync", "-a", "--partial", "-e", " ".join(shlex.quote(x) for x in self.ssh)] + options + sources + [dest]
        print("$ " + " ".join(cmd), flush=True)
        if subprocess.run(cmd).returncode != 0:
            raise SyncError(f"rsync failed: {' '.join(cmd)}")

    def path(self, rel: str) -> str:
        return f"{self.host}:{self.root}/{rel}"


class LocalRemote(Remote):
    """A folder on this computer standing in for the instance (tests only)."""

    def __init__(self, root: str):
        super().__init__("local", 0, root)

    def run(self, command: str, check: bool = True) -> str:
        Path(self.root).mkdir(parents=True, exist_ok=True)
        done = subprocess.run(["bash", "-c", command], cwd=self.root, capture_output=True, text=True)
        if check and done.returncode != 0:
            raise SyncError(f"command failed ({done.returncode}): {command}\n{done.stdout}{done.stderr}")
        return done.stdout

    def rsync(self, sources: list[str], dest: str, options: list[str]) -> None:
        cmd = ["rsync", "-a", "--partial"] + options + sources + [dest]
        if subprocess.run(cmd, capture_output=True).returncode != 0:
            raise SyncError(f"rsync failed: {' '.join(cmd)}")

    def path(self, rel: str) -> str:
        return f"{self.root}/{rel}"


# --------------------------------------------------------------------------- #
# push
# --------------------------------------------------------------------------- #
def git(*args: str) -> str:
    """Run a git command in the Track F repository and return its output."""
    return subprocess.run(["git", *args], cwd=REPO_ROOT, check=True, capture_output=True, text=True).stdout.strip()


def check_clean_tree() -> None:
    """Refuse to push code with uncommitted changes, so every run can be traced to a git commit.

    PROPOSAL.md is the one exception: it is never sent, so its edits do not matter here.
    """
    dirty = [line for line in git("status", "--porcelain", "--", "miniple-challenge", "vast").splitlines()
             if not line.endswith("miniple-challenge/templates/PROPOSAL.md")]
    if dirty:
        raise SyncError("uncommitted changes (commit first, so the instance runs a recorded version):\n"
                        + "\n".join(dirty))


def personal_data_hits(folder: Path) -> list[str]:
    """Files in `folder` that contain one of the forbidden words (compared through their sha256)."""
    hits = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        text = path.read_bytes().decode("utf-8", "ignore").lower()
        for word in set(re.findall(r"[0-9a-z]+", text)):
            if hashlib.sha256(word.encode()).hexdigest() in FORBIDDEN_SHA256:
                hits.append(str(path.relative_to(folder)))
                break
    return hits


def stage_code(stage: Path, commit: str) -> dict:
    """Unpack the committed code into `stage`, ready to send, and check it holds no personal data."""
    # Three things are never sent. The PROPOSAL, because it has our names and student IDs. The REPORT,
    # because it has our names (added 28 Dec 2026, after both RTX 3090 sessions). And the
    # record cards of past sessions (vast/records): that history stays on the Mac, the instance does
    # not need it, and the cards name who authorised each step.
    archive = subprocess.run(["git", "archive", commit, "miniple-challenge", "vast",
                              ":(exclude)miniple-challenge/templates/PROPOSAL.md",
                              ":(exclude)miniple-challenge/templates/REPORT.md", ":(exclude)vast/records"],
                             cwd=REPO_ROOT, check=True, capture_output=True).stdout
    with tempfile.TemporaryFile() as tmp:
        tmp.write(archive)
        tmp.seek(0)
        with tarfile.open(fileobj=tmp) as tar:
            tar.extractall(stage)
    tags = git("tag", "--points-at", commit).split()
    version = {"commit": commit, "tags": tags, "pushed_utc": utc_now(),
               "excluded": "miniple-challenge/templates/PROPOSAL.md and REPORT.md (personal data); "
                           "vast/records (Mac-side records)"}
    (stage / "CODE_VERSION.txt").write_text("".join(f"{k} {v}\n" for k, v in version.items()))
    # Check again after unpacking, in case the exclusion above ever stops working.
    if (stage / "miniple-challenge/templates/PROPOSAL.md").exists():
        raise SyncError("PROPOSAL.md is in the upload")
    if (stage / "miniple-challenge/templates/REPORT.md").exists():
        raise SyncError("REPORT.md is in the upload")
    if (stage / "vast/records").exists():
        raise SyncError("vast/records is in the upload")
    hits = personal_data_hits(stage)
    if hits:
        raise SyncError(f"personal data found in the upload: {hits}")
    return version


def check_italian_local(italian_dir: Path) -> None:
    """Before sending: the Italian folder on the Mac must be exactly data_it_v3 (listed and real sha256)."""
    listed = {}
    for line in (italian_dir / "data.sha256").read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            listed[name.lstrip("*")] = digest
    for name, expected in ITALIAN_SHA256.items():
        if listed.get(name) != expected:
            raise SyncError(f"{italian_dir} is not data_it_v3: {name} listed as {listed.get(name)}")
        if sha256_file(italian_dir / name) != expected:
            raise SyncError(f"{italian_dir / name} does not match its sha256")


def next_vast_tag(commit: str) -> str | None:
    """The next free tag vast-code-vN for this commit, or None if the commit already has one."""
    if any(t.startswith("vast-code-v") for t in git("tag", "--points-at", commit).split()):
        return None
    return f"vast-code-v{len(git('tag', '-l', 'vast-code-v*').split()) + 1}"


def restore(remote: Remote, backup: Path, kind: str, name: str) -> None:
    """Send backup/kind/name to the instance without replacing anything there, then compare hashes.

    If the instance already had a different version of a file, that version is kept and we print a warning.
    """
    # Only plain names like "B" or "A_0.25B": a name with "/" or ".." could point outside the folder.
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.]*", name):
        raise SyncError(f"not a run or model name: {name!r}")
    source = backup / kind / name
    if not source.is_dir():
        raise SyncError(f"nothing saved at {source}")
    remote.run(f"mkdir -p {kind}/{name}")
    remote.rsync([f"{source}/"], remote.path(f"{kind}/{name}/"), ["--ignore-existing"])
    local = {str(p.relative_to(backup)): sha256_file(p) for p in sorted(source.rglob("*"))
             if p.is_file() and p.name != "job.lock" and p.suffix != ".tmp"}
    # sha256sum on Linux; shasum is the macOS fallback, used by the tests.
    listing = remote.run("(sha256sum -- {0} 2>/dev/null || shasum -a 256 -- {0})".format(
        " ".join(shlex.quote(rel) for rel in local)), check=False)
    there = {}
    for line in listing.splitlines():
        digest, _, rel = line.partition("  ")
        there[rel.strip()] = digest
    missing = [rel for rel in local if rel not in there]
    if missing:
        raise SyncError(f"restore of {kind}/{name}: not on the instance after copying: {missing}")
    kept = [rel for rel in local if there[rel] != local[rel]]
    if kept:
        print(f"WARNING: {kind}/{name}: the instance already had different versions of {kept}; kept them", flush=True)
    print(f"RESTORED {kind}/{name}: {len(local) - len(kept)} files identical to the Mac's copies", flush=True)


def cmd_push(args, remote: Remote) -> int:
    """`push`: code, then the Italian corpus (checked again on the instance), then any restored runs, then the tag."""
    check_clean_tree()
    commit = git("rev-parse", "HEAD")
    italian = Path(args.italian_dir).resolve()
    check_italian_local(italian)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        version = stage_code(stage, commit)
        remote.run("true")   # just tests the connection (and creates the remote root) before copying
        # -c: compare files by content, not by size and time, so every changed code file is really sent.
        remote.rsync([f"{stage}/"], remote.path(""), ["-c"])
        staged = {str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file()}
    # Files on the instance that are not in this commit (code removed since an earlier push).
    # We never delete them; we only print a warning.
    listing = remote.run("find miniple-challenge vast -type f -not -path '*/.venv/*' -not -path '*/data/*' "
                         "-not -path '*/__pycache__/*' -not -name '*.pt' 2>/dev/null || true")
    stale = sorted(set(listing.split()) - staged)
    if stale:
        print(f"WARNING: files on the instance not in commit {commit[:10]}: {stale}", flush=True)
    remote.run(f"mkdir -p {shlex.quote(ITALIAN_DIR)}")
    remote.rsync([f"{italian}/"], remote.path(ITALIAN_DIR + "/"), [])
    remote.run(f"cd {shlex.quote(ITALIAN_DIR)} && (sha256sum --check data.sha256 || shasum -a 256 -c data.sha256)")
    for kind, names in (("runs", args.restore_run or []), ("evals", args.restore_eval or [])):
        for name in names:
            restore(remote, Path(args.backup_dir).resolve(), kind, name)
    tag = next_vast_tag(commit)
    if tag:
        git("tag", "-a", tag, commit, "-m", f"code pushed to a Vast.ai instance ({utc_now()})")
    print(f"PUSHED commit {commit[:10]} {version['tags']} {('tagged ' + tag) if tag else ''}", flush=True)
    return 0


# --------------------------------------------------------------------------- #
# pull
# --------------------------------------------------------------------------- #
def check_backup_dir(path: str) -> Path:
    """The backup folder must be a stable place: not a folder macOS cleans, and not inside the git repo."""
    backup = Path(path).expanduser().resolve()
    if str(backup).startswith(UNSAFE_BACKUP_PREFIXES):
        raise SyncError(f"{backup} is a temporary folder that macOS cleans: choose a stable folder")
    if backup == REPO_ROOT or REPO_ROOT in backup.parents:
        raise SyncError(f"{backup} is inside the git repository: choose a folder outside it")
    backup.mkdir(parents=True, exist_ok=True)
    return backup


def verify_against_manifest(backup: Path) -> dict:
    """Compare every file in the backup with the sha256 in the instance's MANIFEST.sha256.

    As on the instance, a file whose size, times and inode did not change keeps its cached hash,
    so big checkpoints are not hashed again at every pull.
    """
    manifest = backup / "MANIFEST.sha256"
    cache_path = backup / ".pull_hash_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    ok, changed, missing = 0, [], []
    for line in manifest.read_text().splitlines() if manifest.exists() else []:
        if not line.strip():
            continue
        digest, rel = line.split(maxsplit=1)
        path = backup / rel
        if not path.exists():
            missing.append(rel)
            continue
        stat = path.stat()
        # ctime is in the key because no copy or tool can set it back to an old value.
        key = f"{stat.st_size}:{stat.st_mtime_ns}:{stat.st_ctime_ns}:{stat.st_ino}"
        local = cache.get(rel, {}).get("sha256") if cache.get(rel, {}).get("key") == key else None
        local = local or sha256_file(path)
        cache[rel] = {"key": key, "sha256": local}
        if local == digest:
            ok += 1
        else:
            changed.append(rel)
    cache_path.write_text(json.dumps(cache))
    return {"verified": ok, "differs": changed, "missing": missing}


def pull_once(remote: Remote, backup: Path) -> dict:
    """One pull: hash on the instance, copy, verify; if something differs, copy by content and verify again."""
    start = time.monotonic()
    remote.run("python3 vast/run_3090.py --root . hashes > /dev/null")   # fresh MANIFEST.sha256 on the instance
    excludes = [f"--exclude={pattern}" for pattern in PULL_EXCLUDE]
    present = remote.run("ls -d " + " ".join(PULL_DIRS) + " 2>/dev/null || true").split()
    def copy(extra: list[str]) -> None:
        for name in present:
            (backup / name).mkdir(exist_ok=True)
            remote.rsync([remote.path(name + "/")], f"{backup / name}/", excludes + extra)
        # rsync normally skips a file whose size and time (to the second) look unchanged. The manifest
        # is what everything is checked against, so we always compare it by content (-c) to be sure.
        remote.rsync([remote.path("MANIFEST.sha256")], f"{backup}/", ["-c"])

    copy([])
    check = verify_against_manifest(backup)
    recopied = bool(check["differs"])
    if recopied:   # copy again comparing contents, not just size and time, then check again
        copy(["-c"])
        check = verify_against_manifest(backup)
    result = {"utc": utc_now(), "host": remote.host, "seconds": round(time.monotonic() - start, 1),
              "recopied_by_content": recopied, **check}
    # Files that still differ were changed on the instance after the hashing (a growing log, a new
    # latest.pt). That is expected while training runs; the next pull copies them again.
    result["checkpoints_differ"] = [rel for rel in result["differs"] if rel.endswith(".pt")]
    with open(backup / "pull_log.jsonl", "a") as log:
        log.write(json.dumps(result) + "\n")
    print(f"PULL {result['utc']}: {result['verified']} files verified, {len(result['differs'])} changed since "
          f"hashing, {len(result['missing'])} missing", flush=True)
    return result


def cmd_pull(args, remote: Remote) -> int:
    """`pull`: once, or every --every minutes. In the repeated mode a failed pull is retried, not fatal."""
    backup = check_backup_dir(args.backup_dir)
    while True:
        try:
            pull_once(remote, backup)
        except SyncError as error:
            if not args.every:
                raise
            print(f"{utc_now()} pull failed, retrying at the next interval: {error}", flush=True)
        if not args.every:
            return 0
        time.sleep(args.every * 60)


def main(argv=None, remote: Remote | None = None) -> int:
    """Read the command line and run push or pull. The tests pass a LocalRemote as `remote`."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("push", "pull"):
        p = sub.add_parser(name)
        p.add_argument("--host", help="user@address from the Vast.ai SSH Connect dialog")
        p.add_argument("--port", type=int)
        p.add_argument("--remote-root", default=REMOTE_ROOT)
    push = sub.choices["push"]
    push.add_argument("--italian-dir", required=True, help="data_it_v3 on the Mac (fineweb2_ita_3b_v3)")
    push.add_argument("--restore-run", action="append", help="also send runs/NAME from --backup-dir (repeatable)")
    push.add_argument("--restore-eval", action="append",
                      help="also send evals/NAME from --backup-dir (repeatable), e.g. before final-test")
    push.add_argument("--backup-dir")
    pull = sub.choices["pull"]
    pull.add_argument("--backup-dir", required=True, help="stable folder on the Mac (not /tmp, not in the repo)")
    pull.add_argument("--every", type=float, default=0, help="repeat every N minutes until stopped")
    args = parser.parse_args(argv)
    if remote is None:
        if not args.host or not args.port:
            parser.error("--host and --port are required")
        remote = Remote(args.host, args.port, args.remote_root)
    if args.command == "push" and (args.restore_run or args.restore_eval) and not args.backup_dir:
        parser.error("--restore-run and --restore-eval need --backup-dir")
    try:
        return cmd_push(args, remote) if args.command == "push" else cmd_pull(args, remote)
    except SyncError as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
