#!/usr/bin/env python3
"""Track F launcher for the rented RTX 3090 (Vast.ai): checks, training runs, resumes, evaluations, records.

The plan is in miniple-challenge/templates/PROPOSAL.md and the course rules in docs/SETUP.md and
docs/PROTOCOL.md. This script does not train or score anything itself: adapt_italian.py and the
evaluators run as they are. It only builds their command lines, runs them, and writes down what
docs/PROTOCOL.md asks for: GPU model and UUID, driver, PyTorch/CUDA, FlashAttention/Liger versions,
precision, compile flags, thread counts, peak memory (in metrics.jsonl), code revision, every
training segment with its downtime and repeated updates, the exact commands, the logs, and the
hashes of models and data. The aim is that a GPU hour is never spent on a run we could not explain later.

Layout under ROOT (the folder that holds vast/; /workspace/trackf on the instance):
  miniple-challenge/            code (git archive without PROPOSAL.md) with .venv, data/ultrafineweb_3b, baselines/50b
  CODE_VERSION.txt              commit and tag of the code, written by vast/mac_sync.py push
  data_it/fineweb2_ita_3b_v3/   the Italian corpus data_it_v3, copied from the Mac
  sessions/<id>/                one per preflight: environment, preflight.json, session_log.jsonl, logs/
  runs/<run>/                   adapt_italian.py output plus segments.jsonl, status, train.log, hashes.json, lineage.json
  evals/<model>/                evaluation outputs
  caches/                       compiler caches (not copied back)

Commands (run from anywhere; nothing is ever deleted or overwritten):
  install [--constraints FILE]   the course installer (scripts/install.sh) + requirements-eval.txt, with the
                                 package versions we tested in vast/constraints_3090.txt (--no-constraints: without)
  preflight                      the docs/SETUP.md checks, in order; training refuses to start without them
  train ARM                      a new run from the 50B, or continue it from its newest checkpoint
  branch ARM POINT               a shorter run that starts its decay from a saved checkpoint of ARM
  evaluate MODEL [--quick]       the PROPOSAL evaluations of one model (50B, A, A_0.25B, ..., B, ..., C1, C2)
  final-test                     the Italian test split, scored only once, on the 50B, A and B
  status                         a short summary of runs, GPU and disk
  hashes                         sha256 of every file under runs/, evals/, sessions/ (MANIFEST.sha256)
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import time

# --------------------------------------------------------------------------- #
# Plan (templates/PROPOSAL.md)
# --------------------------------------------------------------------------- #
SEQUENCES_PER_UPDATE, SEQ_LEN = 80, 2048
TOKENS_PER_UPDATE = SEQUENCES_PER_UPDATE * SEQ_LEN          # 163,840 (docs/PROTOCOL.md effective batch)
WARMUP_TOKENS = 10_000_000
DECAY_FRACTION = 0.2
CKPT_50B = "baselines/50b/final_l3_mix.pt"
CKPT_50B_SHA256 = "957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898"
PARAMETERS_50B = 146_496_016
ITALIAN_SHA256 = {   # our Italian corpus data_it_v3 (made on Kaggle, kaggle/runs/data_it_v3), as in PROPOSAL "Data sources"
    "train_it.bin": "809dca05b66504f5c443ead74f79ef6d082311c09da5bff0bb0c2adae9e84fa6",
    "dev_it.bin": "2e9ffc7448a46db80af6694224aa56f27141bfa92194f40e24daba57159ad589",
    "test_it.bin": "2cb14159a4a63e0944a1f06dd054766cc9fc86e87b97244461165aeefd6a0bd7",
}
ITALIAN_DIR = "data_it/fineweb2_ita_3b_v3"
ENGLISH_DIR = "data/ultrafineweb_3b"                        # relative to miniple-challenge/

B = 1_000_000_000
SMOKE_UPDATES = 100
# The training runs ("arms") of the experiment.
ARMS = {
    # For each arm: English share, English mix, total tokens, shorter branch runs {label: tokens},
    # and any setting that differs from COMMON_TRAIN.
    # Reduced plan of 11 December 2026 (PROPOSAL "Changes to the plan"): A and B end at 1B tokens, with
    # branch endpoints at 0.25B and 0.5B; the ablations C1, C2 and D were dropped.
    "A": {"replay_share": 0.0, "replay_mix": "l2_qa_style", "end_tokens": B,
          "branches": {"0.25B": B // 4, "0.5B": B // 2}},
    "B": {"replay_share": 0.2, "replay_mix": "l2_qa_style", "end_tokens": B,
          "branches": {"0.25B": B // 4, "0.5B": B // 2}},
    # Ablation brought back on 21 December 2026 (PROPOSAL "Changes to the plan"): as B, only the replay share
    # changes (10% and 40%); 1B tokens, no branch endpoints. D stays dropped.
    "C1": {"replay_share": 0.1, "replay_mix": "l2_qa_style", "end_tokens": B, "branches": {}},
    "C2": {"replay_share": 0.4, "replay_mix": "l2_qa_style", "end_tokens": B, "branches": {}},
    # A 100-update test run on the RTX 3090 (phase 2 in vast/PROCEDURE.md). It checks speed, memory,
    # compile, save/resume, one branch and the evaluation pipeline before the real runs.
    "smoke": {"replay_share": 0.2, "replay_mix": "l2_qa_style", "end_tokens": SMOKE_UPDATES * TOKENS_PER_UPDATE,
              "branches": {"90u": 90 * TOKENS_PER_UPDATE},
              "overrides": {"--save-interval": "25", "--eval-interval": "50"}},
}
# Same settings as the course launcher (scripts/train.sh), wherever adapt_italian.py has the same option.
COMMON_TRAIN = {
    "--lr-scale": "1.0", "--warmup-tokens": str(WARMUP_TOKENS), "--decay-fraction": str(DECAY_FRACTION),
    "--seq-len": str(SEQ_LEN), "--micro-batch": "20", "--dtype": "bf16", "--attn": "flash",
    "--loss-backend": "liger", "--compile-mode": "max-autotune-no-cudagraphs",
    "--eval-interval": "250", "--eval-it-sequences": "256", "--eval-en-sequences": "128",
    "--eval-batch": "8", "--save-interval": "1000", "--log-interval": "10", "--seed": "1337",
}
COMPILE_DEFAULT = True                                      # scripts/train.sh: --compile
THREAD_ENV = {"OMP_NUM_THREADS": "4", "TORCHINDUCTOR_COMPILE_THREADS": "4", "PYTHONUNBUFFERED": "1"}
# If one of these files changed between two segments of the same run, the run would mix two
# versions of the training, so the launcher refuses to continue it.
TRAINING_CODE = ("adapt_italian.py", "train.py", "model.py", "muon.py", "sampled_softmax.py",
                 "attention_sinks.py", "tokenizer_utils.py")

# Evaluations (PROPOSAL "Evaluation grid" and "Final evaluation"). Every model, the 50B included, gets
# the full Italian dev (with the English cross-check), the course English validation and the four
# English benchmarks. The Italian benchmarks run on the 50B and on the final models of A and B, and,
# since 21 December, of the ablation arms C1 and C2. The Italian test split is only for the 50B, A
# and B: the ablation is judged on dev only, so the test split stays untouched by those choices.
IT_BENCH_MODELS = ("50B", "A", "B", "C1", "C2")
TEST_MODELS = ("50B", "A", "B")
EVAL_SETTINGS = {
    "it_dev": ["scripts/evaluate_loss_it.py", "--splits", "dev", "--english", "--batch-size", "4",
               "--dtype", "bf16", "--attn", "flash"],
    "en_val": ["scripts/evaluate_loss.py", "--data-dir", "baselines/validation", "--batch-size", "20",
               "--dtype", "bf16"],
    "en_bench": ["scripts/evaluate.py", "--data-dir", "baselines/validation", "--batch-size", "8",
                 "--dtype", "bf16", "--attn", "flash"],
    "it_bench": ["scripts/evaluate_it_benchmarks.py", "--batch-size", "16", "--dtype", "bf16", "--attn", "flash"],
}
# `evaluate --quick`: only a few windows or questions, to check that the pipeline works. Never reported.
QUICK_LIMITS = {"it_dev": ["--max-windows", "8"], "en_val": [], "en_bench": ["--limit", "20"],
                "it_bench": ["--limit", "20"]}


class Layout:
    """Where everything lives under ROOT (see the folder list at the top of this file)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.repo = self.root / "miniple-challenge"
        self.python = self.repo / ".venv/bin/python"
        self.italian = self.root / ITALIAN_DIR
        self.english = self.repo / ENGLISH_DIR
        self.sessions = self.root / "sessions"
        self.runs = self.root / "runs"
        self.evals = self.root / "evals"
        self.caches = self.root / "caches"
        self.code_version = self.root / "CODE_VERSION.txt"


L = Layout(Path(os.path.abspath(__file__)).parents[1])
TRAIN_ENTRY = "adapt_italian.py"     # relative to the repo; tests may point it to a wrapper
CONSTRAINTS_FILE = "vast/constraints_3090.txt"   # relative to the root: the tested package versions
PYPI_INDEX = "https://pypi.org/simple"


class LaunchError(RuntimeError):
    """A check of the launcher failed; main() prints the message and exits with code 2."""
    pass


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def append_jsonl(path: Path, record: dict) -> None:
    """Add one record at the end of a JSON Lines file (records are only ever added, never rewritten)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:   # a line cut in half by a crash: keep a note of it instead of failing
                records.append({"event": "unreadable_line", "text": line[:200]})
    return records


def write_new(path: Path, text: str) -> None:
    """Write a file that must not exist yet (records are never overwritten)."""
    if path.exists():
        raise LaunchError(f"{path} already exists; records are never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def tokens_label(tokens: int) -> str:
    return f"{tokens:,} tokens ({tokens // TOKENS_PER_UPDATE:,} updates)"


def decay_start(end_steps: int) -> int:
    """The update where the decay starts; the same rule as adapt_italian.decay_start (the tests check this)."""
    return end_steps - round(DECAY_FRACTION * end_steps)


def stable_step(arm: str, label: str) -> int:
    """The update of the saved checkpoint where the branch `label` of `arm` starts its decay."""
    return decay_start(ARMS[arm]["branches"][label] // TOKENS_PER_UPDATE)


def run_logged(cmd: list[str], log: Path, cwd: Path, env: dict | None = None, session: Path | None = None,
               name: str = "", child_holder: dict | None = None) -> dict:
    """Run a command, show its output on screen and append it to `log`, and record how it went.

    Progress bars redraw a line with "\\r"; we turn that into new lines so the log stays readable.
    The command runs in its own process group, so a stop signal can reach it and its children.
    """
    log.parent.mkdir(parents=True, exist_ok=True)
    start, t0 = utc_now(), time.monotonic()
    full_env = {**os.environ, **(env or {})}
    with open(log, "a") as out:
        out.write(f"\n### {start} {' '.join(cmd)} (cwd {cwd})\n")
        out.flush()
        try:
            child = subprocess.Popen(cmd, cwd=cwd, env=full_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        except OSError as error:
            code = 127
            out.write(f"cannot start: {error}\n")
        else:
            if child_holder is not None:
                child_holder["child"] = child
            pending = b""
            while True:
                chunk = child.stdout.read1(65536) if hasattr(child.stdout, "read1") else child.stdout.read(65536)
                if not chunk:
                    break
                pending += chunk.replace(b"\r", b"\n")
                *lines, pending = pending.split(b"\n")
                for line in lines:
                    text = line.decode("utf-8", "replace") + "\n"
                    out.write(text)
                    sys.stdout.write(text)
                out.flush()
                sys.stdout.flush()
            if pending:
                out.write(pending.decode("utf-8", "replace") + "\n")
            code = child.wait()
    record = {"name": name, "command": cmd, "cwd": str(cwd), "env": env or {}, "log": str(log),
              "started_utc": start, "finished_utc": utc_now(), "seconds": round(time.monotonic() - t0, 3),
              "exit": code}
    if session is not None:
        append_jsonl(session / "session_log.jsonl", record)
    return record


def capture(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> tuple[int, str]:
    """Run a short command and return (exit code, output). Exit 127 if it cannot even start."""
    try:
        done = subprocess.run(cmd, cwd=cwd, env={**os.environ, **(env or {})}, capture_output=True, text=True)
    except OSError as error:
        return 127, str(error)
    return done.returncode, (done.stdout + done.stderr).strip()


# --------------------------------------------------------------------------- #
# GPU and environment
# --------------------------------------------------------------------------- #
GPU_FIELDS = ("index", "name", "uuid", "driver_version", "memory.total", "pci.bus_id", "power.limit",
              "clocks.max.sm", "compute_cap")


def gpu_info() -> dict:
    """Model, UUID, driver, memory, power limit, clocks and CUDA version of the first GPU, from nvidia-smi."""
    code, text = capture(["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader"])
    if code != 0 or not text:
        return {"available": False, "error": text[:500]}
    first = [part.strip() for part in text.splitlines()[0].split(",")]
    info = dict(zip(GPU_FIELDS, first))
    info["available"] = True
    info["gpus_visible"] = len(text.splitlines())
    _, cuda = capture(["nvidia-smi"])
    for token in cuda.split("|"):
        if "CUDA Version" in token:
            info["driver_cuda_version"] = token.split("CUDA Version:")[-1].strip()
    return info


def gpu_report() -> tuple[int, str]:
    """Full `nvidia-smi -q` text: power limits, clocks, persistence and compute mode (power/clock policy)."""
    return capture(["nvidia-smi", "-q"])


def gpu_compute_pids(uuid: str | None = None) -> list[str]:
    """Process ids of the programs currently using the GPU."""
    cmd = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"] + (["-i", uuid] if uuid else [])
    code, text = capture(cmd)
    return [line.strip() for line in text.splitlines() if line.strip()] if code == 0 else []


# A small program run with the training Python (.venv), not with the one running this launcher,
# so the versions we record are the ones training really uses.
PY_VERSIONS = r"""
import importlib.metadata as md, json, platform, sys
out = {"python": sys.version.split()[0], "executable": sys.executable}
for name in ("torch", "flash_attn", "liger_kernel", "lm_eval", "numpy", "datasets", "transformers",
             "tokenizers", "triton", "einops"):
    try:
        out[name] = md.version(name.replace("_", "-") if name != "flash_attn" else "flash_attn")
    except md.PackageNotFoundError:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
try:
    import torch
    out["torch_cuda"] = torch.version.cuda
    out["cudnn"] = torch.backends.cudnn.version()
    out["cuda_available"] = torch.cuda.is_available()
    out["torch_threads"] = torch.get_num_threads()
    out["torch_interop_threads"] = torch.get_num_interop_threads()
    if torch.cuda.is_available():
        out["device_name"] = torch.cuda.get_device_name(0)
        out["capability"] = list(torch.cuda.get_device_capability(0))
        out["bf16_supported"] = torch.cuda.is_bf16_supported()
except Exception as error:
    out["torch_error"] = repr(error)
print(json.dumps(out))
"""


def software_info() -> dict:
    """Python and package versions of the training environment (see PY_VERSIONS)."""
    code, text = capture([str(L.python), "-c", PY_VERSIONS], env=THREAD_ENV)
    try:
        return json.loads(text.splitlines()[-1]) if code == 0 else {"error": text[-500:]}
    except (json.JSONDecodeError, IndexError):
        return {"error": text[-500:]}


def code_hashes() -> dict:
    """sha256 of every code and doc file of the repo and of vast/ (data, checkpoints and .venv left out).

    Used to prove that the code did not change between the preflight and the runs.
    """
    hashes = {}
    skip_dirs = {".venv", "data", "__pycache__", "runs", ".git"}
    for base in (L.repo, L.root / "vast"):
        for path in sorted(base.rglob("*")):
            rel = path.relative_to(L.root)
            if path.is_dir() or any(part in skip_dirs for part in rel.parts) or path.suffix in {".pt", ".bin"}:
                continue
            hashes[str(rel)] = sha256_file(path)
    return hashes


def machine_info() -> dict:
    """Host name, OS, CPU, memory and free disk of the rented machine."""
    info = {"hostname": socket.gethostname(), "uname": list(platform.uname()), "cpus": os.cpu_count()}
    for key in ("VAST_CONTAINERLABEL", "CONTAINER_ID", "CUDA_VISIBLE_DEVICES"):
        if os.environ.get(key):
            info[key] = os.environ[key]
    for path, key in ((Path("/etc/os-release"), "os_release"), (Path("/proc/meminfo"), "meminfo")):
        if path.exists():
            lines = path.read_text().splitlines()
            info[key] = lines[:3] if key == "meminfo" else [l for l in lines if l.startswith(("NAME=", "VERSION="))]
    code, text = capture(["lscpu"])
    if code == 0:
        info["cpu_model"] = next((l.split(":", 1)[1].strip() for l in text.splitlines() if l.startswith("Model name")), None)
    usage = shutil.disk_usage(L.root)
    info["disk_gib"] = {"total": round(usage.total / 2**30, 1), "free": round(usage.free / 2**30, 1)}
    return info


def snapshot(dest: Path) -> dict:
    """Save a full picture of the environment (GPU, software, machine, code version) in `dest`."""
    record = {"utc": utc_now(), "gpu": gpu_info(), "software": software_info(), "machine": machine_info(),
              "thread_env": THREAD_ENV,
              "code_version": L.code_version.read_text() if L.code_version.exists() else None}
    dest.mkdir(parents=True, exist_ok=True)
    code, report = gpu_report()
    (dest / "nvidia_smi_q.txt").write_text(report + "\n")
    record["nvidia_smi_q"] = {"file": "nvidia_smi_q.txt", "exit": code,
                              "sha256": hashlib.sha256((report + "\n").encode()).hexdigest()}
    (dest / "environment.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


# --------------------------------------------------------------------------- #
# Sessions and preflight
# --------------------------------------------------------------------------- #
def new_session() -> Path:
    """Create a new session folder, named after the UTC time and the end of the GPU UUID."""
    uuid = gpu_info().get("uuid", "nogpu")
    base = f"{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid[-8:]}"
    L.sessions.mkdir(parents=True, exist_ok=True)
    for n in range(1, 1000):    # two preflights in the same second get different folders
        session = L.sessions / (base if n == 1 else f"{base}_{n}")
        try:
            session.mkdir()
            return session
        except FileExistsError:
            continue
    raise LaunchError("cannot create a session folder")


def current_session() -> Path:
    """The newest session, but only if its preflight passed, on this same GPU, with the code as it is now.

    Otherwise training and evaluation refuse to start: a new GPU or changed code needs a new preflight.
    """
    candidates = sorted(L.sessions.glob("*/preflight.json")) if L.sessions.exists() else []
    if not candidates:
        raise LaunchError("no preflight on this machine: run `preflight` first")
    session = candidates[-1].parent
    record = json.loads(candidates[-1].read_text())
    if record.get("status") != "passed":
        raise LaunchError(f"the last preflight ({session.name}) did not pass: fix it and run `preflight` again")
    uuid = gpu_info().get("uuid")
    if record.get("gpu_uuid") != uuid:
        raise LaunchError(f"the last preflight ran on GPU {record.get('gpu_uuid')}, this is {uuid}: run `preflight`")
    changed = sorted(k for k, v in code_hashes().items() if record["code_sha256"].get(k) != v)
    changed += sorted(set(record["code_sha256"]) - set(code_hashes()))
    if changed:
        raise LaunchError(f"code changed since the preflight ({', '.join(changed[:5])}): run `preflight` again")
    return session


def check_sha256_list(folder: Path, listing: Path, log: Path, session: Path, name: str) -> dict:
    """`sha256sum --check`, as docs/SETUP.md says; the same check in Python where the tool is missing (macOS, for the tests)."""
    if shutil.which("sha256sum"):
        return run_logged(["sha256sum", "--check", str(listing)], log, folder, session=session, name=name)
    start, t0, failures = utc_now(), time.monotonic(), []
    with open(log, "a") as out:
        for line in listing.read_text().splitlines():
            if not line.strip():
                continue
            digest, file_name = line.split(maxsplit=1)
            file_name = file_name.lstrip("*")
            ok = (folder / file_name).exists() and sha256_file(folder / file_name) == digest
            out.write(f"{file_name}: {'OK' if ok else 'FAILED'}\n")
            failures += [] if ok else [file_name]
    record = {"name": name, "command": ["python sha256 check", str(listing)], "cwd": str(folder), "env": {},
              "log": str(log), "started_utc": start, "finished_utc": utc_now(),
              "seconds": round(time.monotonic() - t0, 3), "exit": 1 if failures else 0}
    append_jsonl(session / "session_log.jsonl", record)
    return record


def check_constants(log: Path, session: Path) -> dict:
    """Check that the 50B and the Italian corpus are exactly the files named in the PROPOSAL, and count the 50B's parameters."""
    start, t0, problems, found = utc_now(), time.monotonic(), [], {}
    ckpt = L.repo / CKPT_50B
    found["50B"] = sha256_file(ckpt) if ckpt.exists() else None
    if found["50B"] != CKPT_50B_SHA256:
        problems.append(f"50B sha256 {found['50B']} != {CKPT_50B_SHA256}")
    for name, expected in ITALIAN_SHA256.items():
        path = L.italian / name
        found[name] = sha256_file(path) if path.exists() else None
        if found[name] != expected:
            problems.append(f"{name} sha256 {found[name]} != {expected}")
    count_code = ("import sys, torch; s = torch.load(sys.argv[1], map_location='cpu', weights_only=False)['model']; "
                  "print(sum(v.numel() for v in s.values()))")
    code, text = capture([str(L.python), "-c", count_code, str(ckpt)])
    found["parameters"] = int(text.splitlines()[-1]) if code == 0 and text.splitlines()[-1].isdigit() else text[-300:]
    if found["parameters"] != PARAMETERS_50B:
        problems.append(f"parameters {found['parameters']} != {PARAMETERS_50B}")
    log.write_text(json.dumps({"found": found, "problems": problems}, indent=2) + "\n")
    record = {"name": "plan_constants", "command": ["internal: sha256 of the 50B and data_it_v3, parameter count"],
              "cwd": str(L.root), "env": {}, "log": str(log), "started_utc": start, "finished_utc": utc_now(),
              "seconds": round(time.monotonic() - t0, 3), "exit": 1 if problems else 0, "found": found}
    append_jsonl(session / "session_log.jsonl", record)
    return record


def preflight_steps() -> list[tuple[str, list[str] | str, Path, dict]]:
    """The preflight steps: docs/SETUP.md in order (inspect, install check, verify, tests, data, 50B, debug), plus our own checks."""
    py = str(L.python)
    english_from_data = Path("../../baselines/3b/data.sha256")
    return [
        ("pip_freeze", [py, "-m", "pip", "freeze"], L.repo, {}),
        ("nvidia_smi", ["nvidia-smi"], L.repo, {}),
        ("check_starter", [py, "scripts/check_starter.py"], L.repo, {}),
        ("verify_artifacts_none", [py, "scripts/verify_artifacts.py", "--checkpoints", "none"], L.repo, {}),
        ("course_and_trackf_tests", [py, "-m", "unittest", "discover", "-s", "tests", "-v"], L.repo, {}),
        ("launcher_tests", [py, "-m", "unittest", "discover", "-s", "vast", "-p", "test_*.py", "-v"], L.root, {}),
        ("download_data", [py, "scripts/download_data.py"], L.repo, {}),
        ("validate_data", [py, "train.py", "--data-dir", ENGLISH_DIR, "--validate-data-only"], L.repo,
         {"CUDA_VISIBLE_DEVICES": ""}),
        ("english_sha256", "sha256:" + str(english_from_data), L.english, {}),
        ("download_50b", [py, "scripts/download_checkpoints.py", "--checkpoint", "50b"], L.repo, {}),
        ("verify_artifacts_50b", [py, "scripts/verify_artifacts.py", "--checkpoints", "50b"], L.repo, {}),
        ("italian_sha256", "sha256:data.sha256", L.italian, {}),
        ("plan_constants", "internal", L.root, {}),
        ("debug", ["bash", "scripts/debug.sh"], L.repo, {"PYTHON": py, "DATA_DIR": ENGLISH_DIR}),
    ]


def cmd_preflight(_args) -> int:
    """Run every preflight step in a new session; stop at the first failure. The result goes in preflight.json."""
    session = new_session()
    logs = session / "logs"
    env_record = snapshot(session)
    result = {"session": session.name, "started_utc": utc_now(), "steps": [], "status": "running",
              "gpu_uuid": env_record["gpu"].get("uuid"), "code_sha256": code_hashes()}
    (session / "code_sha256.json").write_text(json.dumps(result["code_sha256"], indent=2, sort_keys=True) + "\n")
    for i, (name, cmd, cwd, env) in enumerate(preflight_steps(), 1):
        log = logs / f"{i:02d}_{name}.log"
        print(f"== preflight {i:02d} {name}", flush=True)
        if cmd == "internal":
            record = check_constants(log, session)
        elif isinstance(cmd, str) and cmd.startswith("sha256:"):
            record = check_sha256_list(cwd, cwd / cmd.split(":", 1)[1], log, session, name)
        else:
            record = run_logged(cmd, log, cwd, env=env, session=session, name=name)
        if name == "pip_freeze" and record["exit"] == 0:   # docs/SETUP.md: pip freeze > environment.txt
            shutil.copy(log, session / "environment.txt")
        result["steps"].append({k: record[k] for k in ("name", "exit", "seconds", "log")})
        if record["exit"] != 0:
            result.update(status="failed", failed_step=name, finished_utc=utc_now())
            write_new(session / "preflight.json", json.dumps(result, indent=2) + "\n")
            print(f"PREFLIGHT FAILED at {name} (exit {record['exit']}); log {log}", flush=True)
            return 1
    result.update(status="passed", finished_utc=utc_now())
    write_new(session / "preflight.json", json.dumps(result, indent=2) + "\n")
    print(f"PREFLIGHT PASSED: session {session.name}", flush=True)
    return 0


def package_key(name: str) -> str:
    """A package name written the way pip compares names (lower case, "-" "_" "." all the same)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def read_pins(path: Path) -> dict[str, str]:
    """{name: version} from the `name==version` lines of a constraints file or a pip freeze."""
    pins = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" in line and " @ " not in line:
            name, version = line.split("==", 1)
            pins[package_key(name)] = version.strip()
    return pins


def version_mismatches(freeze_text: str, pins: dict[str, str]) -> list[str]:
    """Installed packages whose version is not the one we tested.

    The local build label after "+" is ignored (torch 2.8.0+cu128 counts as torch 2.8.0), as pip
    itself does for a constraint written without it."""
    bad = []
    for line in freeze_text.splitlines():
        if "==" not in line or " @ " in line:
            continue
        name, version = line.strip().split("==", 1)
        pinned = pins.get(package_key(name))
        if pinned is not None and version.split("+", 1)[0] != pinned:
            bad.append(f"{name} {version} (tested {pinned})")
    return bad


def cmd_install(args) -> int:
    """Install the course environment, then check that every package has the version we tested."""
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    log = L.root / "install_logs" / f"{stamp}.log"
    if not shutil.which("python3.12"):
        raise LaunchError("python3.12 not found: the course installer needs Linux x86_64 with Python 3.12")
    env, pins = {}, {}
    if not args.no_constraints:
        constraints = (Path(args.constraints) if args.constraints else L.root / CONSTRAINTS_FILE).resolve()
        if not constraints.exists():
            raise LaunchError(f"constraints file not found: {constraints}")
        env["PIP_CONSTRAINT"] = str(constraints)     # applies to every pip call of the installer
        # install.sh takes torch only from the PyTorch index. That index did not have some of the tested
        # versions of torch's own dependencies (filelock 4.4.2, setuptools 84.2.1, MarkupSafe 3.0.4, on
        # 11 December 2026), so we let pip also look on PyPI. torch still comes from the PyTorch index,
        # because pip ranks 2.8.0+cu128 above PyPI's plain 2.8.0.
        env["PIP_EXTRA_INDEX_URL"] = PYPI_INDEX
        pins = read_pins(constraints)
    steps = [(["bash", "scripts/install.sh"], "install_sh"),
             ([str(L.python), "-m", "pip", "install", "-r", "requirements-eval.txt"], "requirements_eval"),
             ([str(L.python), "-m", "pip", "freeze"], "pip_freeze")]
    for cmd, name in steps:
        record = run_logged(cmd, log, L.repo, env=env, name=name)
        append_jsonl(L.root / "install_logs" / "install_log.jsonl", record)
        if record["exit"] != 0:
            print(f"INSTALL FAILED at {name}; log {log}", flush=True)
            return 1
    code, freeze = capture([str(L.python), "-m", "pip", "freeze"])
    (L.root / "install_logs" / f"{stamp}_pip_freeze.txt").write_text(freeze + "\n")
    bad = version_mismatches(freeze, pins) if code == 0 else ["pip freeze failed"]
    append_jsonl(L.root / "install_logs" / "install_log.jsonl",
                 {"name": "version_check", "utc": utc_now(), "constraints": env.get("PIP_CONSTRAINT"),
                  "pinned": len(pins), "mismatches": bad})
    if bad:
        print("INSTALL DIFFERS from the tested versions: " + "; ".join(bad), flush=True)
        return 1
    print(f"INSTALL DONE; log {log}" + (f"; all versions as in {env['PIP_CONSTRAINT']}" if pins else ""), flush=True)
    return 0


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_settings(arm: str) -> dict:
    """COMMON_TRAIN with the arm's own overrides on top."""
    settings = dict(COMMON_TRAIN)
    settings.update(ARMS[arm].get("overrides", {}))
    return settings


def checkpoint_steps(run_dir: Path) -> dict[str, int]:
    """{checkpoint file: updates done} for the checkpoints that still exist, read from metrics.jsonl."""
    steps = {}
    for record in read_jsonl(run_dir / "metrics.jsonl"):
        if record.get("event") == "checkpoint":
            steps[Path(record["path"]).name] = int(record["step"])
    return {name: step for name, step in steps.items() if (run_dir / name).exists()}


def last_event(run_dir: Path, kinds: tuple[str, ...] | None = None) -> dict | None:
    """The last record of metrics.jsonl (of one of these kinds, if given), or None."""
    for record in reversed(read_jsonl(run_dir / "metrics.jsonl")):
        if kinds is None or record.get("event") in kinds:
            return record
    return None


def set_status(run_dir: Path, text: str) -> None:
    """One word in runs/<run>/status (training, complete, ...), shown by the `status` command."""
    (run_dir / "status").write_text(text + "\n")


def build_train_command(arm: str, run_dir: Path, start: list[str], branch_end: int | None,
                        compile_: bool) -> list[str]:
    """The adapt_italian.py command line for one arm (or one of its branches)."""
    spec = ARMS[arm]
    cmd = [str(L.python), "-u", TRAIN_ENTRY, "--italian-dir", str(L.italian), "--english-dir", str(L.english),
           "--out-dir", str(run_dir), *start, "--replay-share", str(spec["replay_share"]),
           "--replay-mix", spec["replay_mix"], "--end-tokens", str(branch_end or spec["end_tokens"])]
    if branch_end is None and spec["branches"]:
        cmd += ["--branch-tokens", *[str(t) for t in spec["branches"].values()]]
    for key, value in train_settings(arm).items():
        cmd += [key, value]
    if compile_:
        cmd.append("--compile")
    return cmd


def wait_for_free_gpu(run_dir: Path, uuid: str | None) -> None:
    """Like scripts/train.sh: never disturb another program on the GPU; check every minute until it is free."""
    while pids := gpu_compute_pids(uuid):
        set_status(run_dir, "waiting_for_gpu")
        append_jsonl(run_dir / "job.log.jsonl", {"utc": utc_now(), "waiting_for_gpu": pids})
        time.sleep(60)


def segment_history(run_dir: Path) -> tuple[list[dict], dict | None]:
    """All segment starts of a run, and the end record of the last segment (None if it never ended cleanly)."""
    records = read_jsonl(run_dir / "segments.jsonl")
    starts = [r for r in records if r.get("event") == "segment_start"]
    ends = {r["segment"]: r for r in records if r.get("event") == "segment_end"}
    return starts, (ends.get(starts[-1]["segment"]) if starts else None)


def train_one(arm: str, run_name: str, start_mode: dict, branch_end: int | None, compile_: bool,
              session: Path, restart_note: str | None = None) -> int:
    """Run one training segment of a run. A file lock makes sure two launchers never train the same run."""
    run_dir = L.runs / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = open(run_dir / "job.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise LaunchError(f"another launcher is running {run_name}")
    try:
        return _train_locked(arm, run_name, run_dir, start_mode, branch_end, compile_, session, restart_note)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def _train_locked(arm, run_name, run_dir, start_mode, branch_end, compile_, session, restart_note) -> int:
    """The body of train_one, run while holding the lock.

    A "segment" is one uninterrupted piece of a run. If the machine stops, the next `train`
    continues from the newest checkpoint as a new segment, and we record the downtime and how many
    updates had to be done again (those after the last checkpoint).
    """
    done = last_event(run_dir, ("complete",))
    if done and (run_dir / "final.pt").exists():
        print(f"{run_name} is already complete ({done['tokens']:,} tokens): nothing to do", flush=True)
        return 0
    stopped = last_event(run_dir, ("stopped", "complete", "start"))
    if stopped and stopped.get("event") == "stopped":
        raise LaunchError(f"{run_name} was stopped by a stopping condition ({stopped.get('reason')}); "
                          "the group decides what to do, the launcher does not resume it")
    starts, last_end = segment_history(run_dir)
    if starts:   # a run must use the same training code from its first segment to its last
        first = json.loads((run_dir / "code_sha256.json").read_text())
        now = code_hashes()
        changed = [f for f in TRAINING_CODE if first.get(f"miniple-challenge/{f}") != now.get(f"miniple-challenge/{f}")]
        if changed:
            raise LaunchError(f"training code changed since the first segment of {run_name}: {changed}")
    else:
        (run_dir / "code_sha256.json").write_text(json.dumps(code_hashes(), indent=2, sort_keys=True) + "\n")

    # Fresh start, or resume from the most advanced checkpoint of this run.
    ckpts = checkpoint_steps(run_dir)
    metrics_exist = (run_dir / "metrics.jsonl").exists()
    if ckpts:
        name = max(ckpts, key=lambda n: ckpts[n])
        start = ["--resume", str(run_dir / name)]
        mode, from_step, from_path = "resume", ckpts[name], run_dir / name
    elif metrics_exist:
        raise LaunchError(f"{run_name} has a log but no checkpoint to resume from; run `train` with "
                          "--restart-fresh to move it aside (it is kept) and start again")
    else:
        start, mode, from_step, from_path = start_mode["argv"], start_mode["mode"], start_mode["step"], start_mode["path"]
    cmd = build_train_command(arm, run_dir, start, branch_end, compile_)

    gpu = gpu_info()
    uuid = gpu.get("uuid")
    wait_for_free_gpu(run_dir, uuid)
    segment = len(starts) + 1
    seg_dir = session / "segments" / f"{run_name}_{segment:02d}"
    env_record = snapshot(seg_dir)
    # A new, empty compiler cache for every segment, as in the course's reference timing,
    # so the compile time is always counted in full.
    cache = L.caches / f"{run_name}_{segment:02d}"
    env = {**THREAD_ENV, "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"), "TRITON_CACHE_DIR": str(cache / "triton")}
    if uuid:
        env["CUDA_VISIBLE_DEVICES"] = uuid
    # The last update the previous segment logged. Updates between the checkpoint we resume from
    # and this one are done twice ("replayed"), and we write that down.
    previous_logged = max((int(r["step"]) for r in read_jsonl(run_dir / "metrics.jsonl")
                           if r.get("event") == "train"), default=0)
    previous_end_time = (last_end or {}).get("finished_unix") or (
        (last_event(run_dir) or {}).get("time_unix") if starts else None)
    start_unix = time.time()
    start_record = {
        "event": "segment_start", "segment": segment, "run": run_name, "arm": arm, "session": session.name,
        "mode": mode, "from_checkpoint": str(from_path), "from_checkpoint_sha256": sha256_file(from_path),
        "from_update": from_step, "command": cmd, "env": env, "compile": compile_, "started_utc": utc_now(),
        "started_unix": start_unix, "gpu": {k: gpu.get(k) for k in ("name", "uuid", "driver_version", "driver_cuda_version")},
        "software": {k: env_record["software"].get(k) for k in ("python", "torch", "torch_cuda", "flash_attn",
                                                                 "liger_kernel", "triton")},
        "code_version": env_record["code_version"],
        "replayed_updates": max(0, previous_logged - from_step) if mode == "resume" else 0,
        "duplicate_log_updates": [from_step + 1, previous_logged] if mode == "resume" and previous_logged > from_step else None,
        "downtime_seconds": round(start_unix - previous_end_time, 1) if previous_end_time else None,
        "previous_segment_end_recorded": bool(last_end) if starts else None,
        "note": restart_note,
    }
    append_jsonl(run_dir / "segments.jsonl", start_record)
    set_status(run_dir, "training")
    print(f"== {run_name} segment {segment}: {mode} from update {from_step:,} ({from_path.name})", flush=True)

    holder: dict = {}
    # If the launcher is asked to stop (Ctrl-C, kill, closed terminal), pass the signal on to the
    # training process; run_logged then returns and we can still write the segment's end record.
    def forward(signum, _frame):
        child = holder.get("child")
        if child and child.poll() is None:
            os.killpg(child.pid, signum)
    old = {s: signal.signal(s, forward) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    t0 = time.monotonic()
    try:
        record = run_logged(cmd, run_dir / "train.log", L.repo, env=env, session=session,
                            name=f"train {run_name} segment {segment}", child_holder=holder)
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)
    code = record["exit"]
    after = [r for r in read_jsonl(run_dir / "metrics.jsonl") if r.get("time_unix", 0) >= start_unix]
    trained = [int(r["step"]) for r in after if r.get("event") == "train"]
    final = last_event(run_dir, ("complete", "stopped"))
    # Exit 3 is adapt_italian.py's "a stop rule was hit". 130, 137 and 143 are the usual exit codes
    # after Ctrl-C, kill -9 and kill (and a negative code means "killed by a signal").
    outcome = ("complete" if code == 0 and final and final.get("event") == "complete" else
               "stopped" if code == 3 else
               "interrupted" if code < 0 or code in (130, 137, 143) else f"failed (exit {code})")
    end_record = {"event": "segment_end", "segment": segment, "run": run_name, "exit": code, "outcome": outcome,
                  "finished_utc": utc_now(), "finished_unix": time.time(),
                  "seconds_process": round(time.monotonic() - t0, 1),
                  "first_logged_update": min(trained, default=None), "last_logged_update": max(trained, default=None),
                  "peak_memory_gib": max((r.get("peak_memory_gib") or 0 for r in after), default=None),
                  "peak_reserved_gib": max((r.get("peak_reserved_gib") or 0 for r in after), default=None),
                  "checkpoints": checkpoint_steps(run_dir)}
    append_jsonl(run_dir / "segments.jsonl", end_record)
    set_status(run_dir, outcome)
    if outcome == "complete":
        record_hashes(run_dir, start_mode)
    print(f"== {run_name} segment {segment}: {outcome}", flush=True)
    return 0 if outcome == "complete" else (code or 1)


def record_hashes(run_dir: Path, start_mode: dict) -> None:
    """At the end of a run: sha256 of its checkpoints (hashes.json) and where final.pt came from (lineage.json)."""
    hashes = {p.name: sha256_file(p) for p in sorted(run_dir.glob("*.pt")) if p.name != "latest.pt"}
    (run_dir / "hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    lineage = {"final.pt": {"sha256": hashes.get("final.pt"), "started_from": str(start_mode["path"]),
                            "started_from_sha256": start_mode["sha256"], "mode": start_mode["mode"]},
               "stable_checkpoints": {n: h for n, h in hashes.items() if n.startswith("stable_")}}
    (run_dir / "lineage.json").write_text(json.dumps(lineage, indent=2) + "\n")


def move_aside(run_dir: Path) -> Path:
    """Rename a run folder with a time stamp instead of deleting it, so nothing is lost."""
    target = run_dir.with_name(f"{run_dir.name}.set_aside_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    run_dir.rename(target)
    return target


def cmd_train(args) -> int:
    """`train ARM`: a new run from the 50B, or continue it if it already has checkpoints."""
    if args.arm not in ARMS:
        raise LaunchError(f"unknown arm {args.arm}; choose from {', '.join(ARMS)}")
    session = current_session()
    note = None
    run_dir = L.runs / args.arm
    if args.restart_fresh and run_dir.exists():
        if checkpoint_steps(run_dir):
            raise LaunchError(f"{args.arm} has checkpoints: resume it instead of restarting")
        note = f"previous attempt without checkpoints moved to {move_aside(run_dir).name}"
    ckpt = L.repo / CKPT_50B
    start = {"mode": "fresh", "argv": ["--init-checkpoint", str(ckpt), "--init-sha256", CKPT_50B_SHA256],
             "step": 0, "path": ckpt, "sha256": CKPT_50B_SHA256}
    return train_one(args.arm, args.arm, start, None, not args.no_compile, session, note)


def cmd_branch(args) -> int:
    """`branch ARM POINT`: a shorter run, decayed from the saved checkpoint of ARM where its decay starts."""
    spec = ARMS.get(args.arm)
    if spec is None or args.point not in spec["branches"]:
        raise LaunchError(f"{args.arm} has no branch {args.point}")
    session = current_session()
    parent = L.runs / args.arm
    step = stable_step(args.arm, args.point)
    source = parent / f"stable_{step:06d}.pt"
    if not source.exists():
        raise LaunchError(f"{source} does not exist yet: run `train {args.arm}` past update {step:,} first")
    start = {"mode": "branch", "argv": ["--branch-from", str(source)], "step": step, "path": source,
             "sha256": sha256_file(source)}
    return train_one(args.arm, f"{args.arm}_{args.point}", start, spec["branches"][args.point],
                     not args.no_compile, session)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def model_checkpoint(model: str) -> Path:
    """The checkpoint to evaluate: the 50B, or the final.pt of a run that really completed."""
    if model == "50B":
        return L.repo / CKPT_50B
    run_dir = L.runs / model
    done = last_event(run_dir, ("complete",)) if run_dir.exists() else None
    if not done or not (run_dir / "final.pt").exists():
        raise LaunchError(f"{model} has no completed final.pt")
    return run_dir / "final.pt"


def known_models() -> list[str]:
    """Every model name `evaluate` accepts: the 50B, each arm, and each branch (e.g. A_0.25B)."""
    names = ["50B"]
    for arm, spec in ARMS.items():
        names.append(arm)
        names += [f"{arm}_{label}" for label in spec["branches"]]
    return names


def eval_step(kind: str, ckpt: Path, out_dir: Path, quick: bool, session: Path) -> dict:
    """Run one evaluation of one model; skip it if its result already exists."""
    cmd = [str(L.python), *EVAL_SETTINGS[kind][:1], "--checkpoint", str(ckpt), *EVAL_SETTINGS[kind][1:]]
    if kind == "it_dev":
        cmd += ["--data-dir", str(L.italian)]
    if quick:
        cmd += QUICK_LIMITS[kind]
    target = out_dir / ("it_bench" if kind == "it_bench" else f"{kind}.json")
    done_marker = target / "summary.json" if kind == "it_bench" else target
    if done_marker.exists():
        print(f"   {kind}: already done ({done_marker})", flush=True)
        return {"name": kind, "exit": 0, "skipped": True}
    if target.exists():   # a benchmark run that was cut off: keep it under another name and start again
        target.rename(target.with_name(f"{target.name}.incomplete_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"))
    cmd += ["--out-dir" if kind == "it_bench" else "--out", str(target)]
    env = {**THREAD_ENV}
    uuid = gpu_info().get("uuid")
    if uuid:
        env["CUDA_VISIBLE_DEVICES"] = uuid
    return run_logged(cmd, out_dir / f"{kind}.log", L.repo, env=env, session=session, name=f"evaluate {kind}")


def cmd_evaluate(args) -> int:
    """`evaluate MODEL`: all the PROPOSAL evaluations of one model, one after the other."""
    if args.model not in known_models():
        raise LaunchError(f"unknown model {args.model}; choose from {', '.join(known_models())}")
    session = current_session()
    ckpt = model_checkpoint(args.model)
    out_dir = L.evals / (args.model + ("_quick" if args.quick else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    kinds = ["it_dev", "en_val", "en_bench"]
    if args.model in IT_BENCH_MODELS or args.quick:
        kinds.append("it_bench")
    info = {"model": args.model, "checkpoint": str(ckpt), "checkpoint_sha256": sha256_file(ckpt),
            "quick": args.quick, "session": session.name, "utc": utc_now(),
            "note": "quick: limited questions/windows, pipeline check only, never reported" if args.quick else None}
    append_jsonl(out_dir / "evaluations.jsonl", info)
    snapshot(out_dir / f"environment_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    for kind in kinds:
        print(f"== evaluate {args.model} {kind}", flush=True)
        record = eval_step(kind, ckpt, out_dir, args.quick, session)
        append_jsonl(out_dir / "evaluations.jsonl", {k: record.get(k) for k in ("name", "exit", "seconds", "skipped")})
        if record["exit"] != 0:
            print(f"EVALUATION FAILED: {args.model} {kind}", flush=True)
            return 1
    print(f"EVALUATION DONE: {args.model}", flush=True)
    return 0


def cmd_final_test(_args) -> int:
    """`final-test`: score the Italian test split once, on the 50B, A and B.

    It refuses to run a second time, and it runs only after the dev evaluations are done, so no
    decision can be made by looking at test scores.
    """
    session = current_session()
    out_dir = L.evals / "final_test"
    if out_dir.exists() and any(out_dir.glob("*.json")):
        raise LaunchError("the Italian test split was already scored (evals/final_test): it is scored once")
    missing = [m for m in TEST_MODELS if not (L.evals / m / "it_dev.json").exists()]
    if missing:
        raise LaunchError(f"first finish the dev evaluations of {', '.join(missing)}")
    checkpoints = {m: model_checkpoint(m) for m in TEST_MODELS}
    out_dir.mkdir(parents=True, exist_ok=True)
    for model, ckpt in checkpoints.items():
        cmd = [str(L.python), EVAL_SETTINGS["it_dev"][0], "--checkpoint", str(ckpt), "--data-dir", str(L.italian),
               "--splits", "test", "--allow-test", "--batch-size", "4", "--dtype", "bf16", "--attn", "flash",
               "--out", str(out_dir / f"{model}.json")]
        env = {**THREAD_ENV}
        uuid = gpu_info().get("uuid")
        if uuid:
            env["CUDA_VISIBLE_DEVICES"] = uuid
        record = run_logged(cmd, out_dir / f"{model}.log", L.repo, env=env, session=session, name=f"final test {model}")
        if record["exit"] != 0:
            print(f"FINAL TEST FAILED on {model}", flush=True)
            return 1
    print("FINAL TEST DONE", flush=True)
    return 0


# --------------------------------------------------------------------------- #
# Status and hashes
# --------------------------------------------------------------------------- #
def cmd_status(_args) -> int:
    """`status`: disk, GPU, and one line per run (state, update, speed, last losses)."""
    print(f"{utc_now()}  root {L.root}")
    usage = shutil.disk_usage(L.root)
    print(f"disk free {usage.free / 2**30:.1f} GiB of {usage.total / 2**30:.1f}")
    gpu = gpu_info()
    if gpu.get("available"):
        _, text = capture(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                           "--format=csv,noheader"])
        print(f"GPU {gpu.get('name')} {gpu.get('uuid')}: {text}")
    for run_dir in sorted(p for p in L.runs.glob("*") if p.is_dir()) if L.runs.exists() else []:
        status = (run_dir / "status").read_text().strip() if (run_dir / "status").exists() else "?"
        train = last_event(run_dir, ("train",)) or {}
        evaluation = last_event(run_dir, ("evaluation",)) or {}
        starts, _ = segment_history(run_dir)
        print(f"{run_dir.name:12s} {status:14s} update {train.get('step', 0):>6} "
              f"| {train.get('tokens_per_second', 0):,.0f} tok/s | loss {train.get('loss', float('nan')):.4f} "
              f"| eval IT bpb {evaluation.get('italian_bpb', float('nan')):.4f} EN CE {evaluation.get('english_loss', float('nan')):.4f} "
              f"| {len(starts)} segment(s) | checkpoints {checkpoint_steps(run_dir)}")
    return 0


def cmd_hashes(_args) -> int:
    """`hashes`: write MANIFEST.sha256, which vast/mac_sync.py pull uses to check every copied file.

    Hashing big checkpoints is slow, so a file whose size, mtime, ctime and inode have not changed
    keeps its previous hash. ctime is in the key because no copy or tool can set it back.
    """
    cache_path = L.root / ".hash_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    lines, new_cache = [], {}
    for base in (L.runs, L.evals, L.sessions):
        for path in sorted(base.rglob("*")) if base.exists() else []:
            if not path.is_file() or path.name in {"job.lock"} or path.suffix == ".tmp":
                continue
            rel = str(path.relative_to(L.root))
            stat = path.stat()
            key = f"{stat.st_size}:{stat.st_mtime_ns}:{stat.st_ctime_ns}:{stat.st_ino}"
            digest = cache.get(rel, {}).get("sha256") if cache.get(rel, {}).get("key") == key else None
            digest = digest or sha256_file(path)
            new_cache[rel] = {"key": key, "sha256": digest}
            lines.append(f"{digest}  {rel}")
    cache_path.write_text(json.dumps(new_cache))
    manifest = L.root / "MANIFEST.sha256"
    manifest.write_text("\n".join(lines) + ("\n" if lines else ""))
    print(manifest.read_text(), end="")
    return 0


def main(argv=None) -> int:
    """Read the command line and run the chosen command.

    Exit code 0 means done and 2 means a check refused to go on; anything else comes from the step
    that failed (usually 1, or the exit code of the training process).
    """
    global L
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", help="the folder that holds vast/ (default: found from this file)")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("install")
    p.add_argument("--constraints", help=f"pip constraints file with the tested package versions (default {CONSTRAINTS_FILE})")
    p.add_argument("--no-constraints", action="store_true", help="run the course installer without fixed versions")
    sub.add_parser("preflight")
    p = sub.add_parser("train")
    p.add_argument("arm")
    p.add_argument("--no-compile", action="store_true",
                   help="run without torch.compile (the course launcher compiles): a fallback only after a "
                        "group decision, recorded in the segment; the tests use it on the CPU")
    p.add_argument("--restart-fresh", action="store_true",
                   help="move aside an attempt that has no checkpoint and start again")
    p = sub.add_parser("branch")
    p.add_argument("arm")
    p.add_argument("point")
    p.add_argument("--no-compile", action="store_true", help="as for train")
    p = sub.add_parser("evaluate")
    p.add_argument("model")
    p.add_argument("--quick", action="store_true", help="few questions: pipeline check, never reported")
    sub.add_parser("final-test")
    sub.add_parser("status")
    sub.add_parser("hashes")
    args = parser.parse_args(argv)
    if args.root:
        L = Layout(Path(os.path.abspath(args.root)))
    handlers = {"install": cmd_install, "preflight": cmd_preflight, "train": cmd_train, "branch": cmd_branch,
                "evaluate": cmd_evaluate, "final-test": cmd_final_test, "status": cmd_status, "hashes": cmd_hashes}
    try:
        return handlers[args.command](args)
    except LaunchError as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
