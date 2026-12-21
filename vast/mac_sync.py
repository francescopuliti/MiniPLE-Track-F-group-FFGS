#!/usr/bin/env python3
"""Track F: move code and data from the Mac to the Vast.ai instance, and copy results back to the Mac.

The Mac always starts the transfer (ssh with the key in the macOS keychain), so the instance holds no
credentials of ours. Nothing is ever deleted on either side.

  push  --host root@IP --port N --italian-dir DIR [--restore-run NAME ...] [--restore-eval NAME ...] [--backup-dir DIR]
        code exactly as committed (git archive of miniple-challenge/ and vast/, without
        templates/PROPOSAL.md, checked for personal data) plus CODE_VERSION.txt; the Italian corpus
        data_it_v3, checked against the PROPOSAL hashes on both sides; optionally runs and evaluations
        saved on the Mac, to resume a run on a new instance or to score the final test there. Restored files
        never replace files already on the instance, and are checked against the Mac's copies by sha256.
        Tags the commit vast-code-vN after the first successful push.
  pull  --host root@IP --port N --backup-dir DIR [--every MINUTES]
        runs/, evals/, sessions/ and MANIFEST.sha256 into DIR, then checks every copied file against the
        instance's hashes. The English corpus is never copied (course L3 notice: no rehosting).

Runs with the Mac's own python3 (3.9 or later), standard library only.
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
from run_3090 import ITALIAN_DIR, ITALIAN_SHA256   # noqa: E402  (one source for the plan values)

REMOTE_ROOT = "/workspace/trackf"
PULL_DIRS = ("runs", "evals", "sessions")
PULL_EXCLUDE = ("job.lock", "*.tmp", "__pycache__")
# sha256 of lower-case words that must never leave the Mac (surnames, student ids, e-mail name); the
# words themselves are not written here, so this file can be uploaded.
FORBIDDEN_SHA256 = {
    "ea105fc5936e8d2ecaebedcd4c9f47f39b20e4ce09e4e5eef646f75bbea39ecc",
    "f53de502d7bfd396ea871e085a734f1abeac894f0aa9d9037dc63e11b1d523b3",
}
UNSAFE_BACKUP_PREFIXES = ("/tmp", "/private/tmp", "/var/folders", "/private/var/folders")


class SyncError(RuntimeError):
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
    """The instance, reached with ssh (BatchMode: the key must already be in the agent)."""

    def __init__(self, host: str, port: int, root: str = REMOTE_ROOT):
        self.host, self.port, self.root = host, port, root
        self.ssh = ["ssh", "-p", str(port), "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
                    "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6"]

    def run(self, command: str, check: bool = True) -> str:
        root = shlex.quote(self.root)
        done = subprocess.run(self.ssh + [self.host, f"mkdir -p {root} && cd {root} && {command}"],
                              capture_output=True, text=True)
        if check and done.returncode != 0:
            raise SyncError(f"remote command failed ({done.returncode}): {command}\n{done.stdout}{done.stderr}")
        return done.stdout

    def rsync(self, sources: list[str], dest: str, options: list[str]) -> None:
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
    return subprocess.run(["git", *args], cwd=REPO_ROOT, check=True, capture_output=True, text=True).stdout.strip()


def check_clean_tree() -> None:
    dirty = [line for line in git("status", "--porcelain", "--", "miniple-challenge", "vast").splitlines()
             if not line.endswith("miniple-challenge/templates/PROPOSAL.md")]
    if dirty:
        raise SyncError("uncommitted changes (commit first, so the instance runs a recorded version):\n"
                        + "\n".join(dirty))


def personal_data_hits(folder: Path) -> list[str]:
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
    # Not sent: the PROPOSAL (team names and student IDs) and the record cards of past sessions (vast/records:
    # history kept on the Mac, not needed on the instance, and they name who authorised each step).
    archive = subprocess.run(["git", "archive", commit, "miniple-challenge", "vast",
                              ":(exclude)miniple-challenge/templates/PROPOSAL.md", ":(exclude)vast/records"],
                             cwd=REPO_ROOT, check=True, capture_output=True).stdout
    with tempfile.TemporaryFile() as tmp:
        tmp.write(archive)
        tmp.seek(0)
        with tarfile.open(fileobj=tmp) as tar:
            tar.extractall(stage)
    tags = git("tag", "--points-at", commit).split()
    version = {"commit": commit, "tags": tags, "pushed_utc": utc_now(),
               "excluded": "miniple-challenge/templates/PROPOSAL.md (personal data); vast/records (Mac-side records)"}
    (stage / "CODE_VERSION.txt").write_text("".join(f"{k} {v}\n" for k, v in version.items()))
    if (stage / "miniple-challenge/templates/PROPOSAL.md").exists():
        raise SyncError("PROPOSAL.md is in the upload")
    if (stage / "vast/records").exists():
        raise SyncError("vast/records is in the upload")
    hits = personal_data_hits(stage)
    if hits:
        raise SyncError(f"personal data found in the upload: {hits}")
    return version


def check_italian_local(italian_dir: Path) -> None:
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
    if any(t.startswith("vast-code-v") for t in git("tag", "--points-at", commit).split()):
        return None
    return f"vast-code-v{len(git('tag', '-l', 'vast-code-v*').split()) + 1}"


def restore(remote: Remote, backup: Path, kind: str, name: str) -> None:
    """Send backup/kind/name to the instance without replacing anything there, then compare hashes."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.]*", name):
        raise SyncError(f"not a run or model name: {name!r}")
    source = backup / kind / name
    if not source.is_dir():
        raise SyncError(f"nothing saved at {source}")
    remote.run(f"mkdir -p {kind}/{name}")
    remote.rsync([f"{source}/"], remote.path(f"{kind}/{name}/"), ["--ignore-existing"])
    local = {str(p.relative_to(backup)): sha256_file(p) for p in sorted(source.rglob("*"))
             if p.is_file() and p.name != "job.lock" and p.suffix != ".tmp"}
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
    check_clean_tree()
    commit = git("rev-parse", "HEAD")
    italian = Path(args.italian_dir).resolve()
    check_italian_local(italian)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        version = stage_code(stage, commit)
        remote.run("true")
        remote.rsync([f"{stage}/"], remote.path(""), ["-c"])
        staged = {str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file()}
    # Files on the instance that are not in this version (code removed since an earlier push): reported.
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
    backup = Path(path).expanduser().resolve()
    if str(backup).startswith(UNSAFE_BACKUP_PREFIXES):
        raise SyncError(f"{backup} is a temporary folder that macOS cleans: choose a stable folder")
    if backup == REPO_ROOT or REPO_ROOT in backup.parents:
        raise SyncError(f"{backup} is inside the git repository: choose a folder outside it")
    backup.mkdir(parents=True, exist_ok=True)
    return backup


def verify_against_manifest(backup: Path) -> dict:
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
        key = f"{stat.st_size}:{stat.st_mtime_ns}:{stat.st_ctime_ns}:{stat.st_ino}"   # ctime: no copy can set it back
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
    start = time.monotonic()
    remote.run("python3 vast/run_3090.py --root . hashes > /dev/null")
    excludes = [f"--exclude={pattern}" for pattern in PULL_EXCLUDE]
    present = remote.run("ls -d " + " ".join(PULL_DIRS) + " 2>/dev/null || true").split()
    def copy(extra: list[str]) -> None:
        for name in present:
            (backup / name).mkdir(exist_ok=True)
            remote.rsync([remote.path(name + "/")], f"{backup / name}/", excludes + extra)
        # rsync skips a file whose size and time (to the second) are unchanged: the manifest is compared by content
        remote.rsync([remote.path("MANIFEST.sha256")], f"{backup}/", ["-c"])

    copy([])
    check = verify_against_manifest(backup)
    recopied = bool(check["differs"])
    if recopied:   # compare contents too, then check again
        copy(["-c"])
        check = verify_against_manifest(backup)
    result = {"utc": utc_now(), "host": remote.host, "seconds": round(time.monotonic() - start, 1),
              "recopied_by_content": recopied, **check}
    # Files that differ were rewritten on the instance after hashing (logs, latest.pt): copied again next time.
    result["checkpoints_differ"] = [rel for rel in result["differs"] if rel.endswith(".pt")]
    with open(backup / "pull_log.jsonl", "a") as log:
        log.write(json.dumps(result) + "\n")
    print(f"PULL {result['utc']}: {result['verified']} files verified, {len(result['differs'])} changed since "
          f"hashing, {len(result['missing'])} missing", flush=True)
    return result


def cmd_pull(args, remote: Remote) -> int:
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
