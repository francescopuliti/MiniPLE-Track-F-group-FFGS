"""MiniPLE Track F -- Italian benchmarks, first full check run (Kaggle T4, development run).

Plan fixed in templates/PROPOSAL.md (Final evaluation, "Italian benchmark evaluator", decision 6, 9 December 2026):
  - scripts/evaluate_it_benchmarks.py on the unmodified 50B and on the three pilot models (lr 1x, 1/2x, 1/4x,
    30M tokens each, trained on data_it_v2), all 41 tasks, full question sets;
  - first a quick run with 20 questions per task on the 50B, which stops the notebook if it fails;
  - it measures the time per model for the RTX 3090 budget, checks the full run end to end and shows which
    tasks stay at chance. No decision depends on these numbers: the list, the metrics and the plan are fixed.
Development numbers only (T4, fp16, sdpa): never mixed with the final RTX 3090 results.

Output in /kaggle/working: bench_it_check_report.json, bench_it/<model>/{summary.json,records.jsonl.gz},
environment files.
"""
import glob
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
REPO = Path("/tmp/miniple-challenge")
OUT = WORK / "bench_it"
REPORT_NAME = "bench_it_check_report.json"
CKPT_50B = ("baselines/50b/final_l3_mix.pt", "957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898")
PILOTS = {                      # kaggle/runs/pilot_lr_v1/models.sha256
    "pilot_lr_1": ("pilot_lr_1_final_weights.pt", "4491d96ed5811a44766a60c81217fd1a6ed59307ee869b3fbaa7518786b3906c"),
    "pilot_lr_0.5": ("pilot_lr_0.5_final_weights.pt", "12951679fa1bc307359033eb7a78352f332c991be888febeb172d69296ce6a53"),
    "pilot_lr_0.25": ("pilot_lr_0.25_final_weights.pt", "9e3e6493fd55ce38a307dc63a76b4f036f2dfa5ca46c4c06a37755b2878aae2c"),
}
EVAL_ARGS = "--dtype fp16 --attn sdpa --batch-size 16"
QUICK_LIMIT = 20
EXPECTED_SHA256 = {            # Kaggle may mount a previous dataset version right after an upload
    "scripts/evaluate_it_benchmarks.py": "e8aa7799e12c9b32531d0d4f33abd7332bf09df5ef197df60e11a79c37df0b53",
    "tests/test_evaluate_it_benchmarks.py": "4bffe5245c3808c7a9757577183d9a678c05b8126008582dd6c709b6bc1cd063",
    "scripts/evaluate.py": "b7598a137ffd17fa0b368a3b9caed542cfa411dd27d95788eb63b75eb4ffdc4f",
    "tests/test_evaluate.py": "a92ea43a4860a8dac1e2ebdb6a3f2b29f0f32e7ea74988534aa5439c3ad66425",
    "model.py": "dbe0d3eb8e4faf2f46c6856d6eee23de7264fd1b36421bc40aadaf40f664a03f",
    "tokenizer_utils.py": "1c7bbc017a76b06a7af1e8750d0a808de9bb5ec6542e303c59ca49e10cf5d0b4",
    "requirements-eval.txt": "d7a76b8ce82a58de452da72b7b2ac1e51c01f1a24a863dbf36d6668916a751d2",
}
report = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": [], "models": {},
          "note": "Italian benchmark check run on Kaggle T4 (fp16, sdpa); development numbers; no decision depends "
                  "on them"}


def save():
    (WORK / REPORT_NAME).write_text(json.dumps(report, indent=2) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd, check=True):
    print(f"\n[{time.strftime('%H:%M:%S')}] $ {cmd}", flush=True)
    start = time.time()
    result = subprocess.run(["bash", "-o", "pipefail", "-c", cmd], cwd=REPO)
    report["steps"].append({"cmd": cmd, "returncode": result.returncode, "seconds": round(time.time() - start, 1)})
    save()
    print(f"[{time.strftime('%H:%M:%S')}] exit {result.returncode} after {time.time() - start:.0f} s", flush=True)
    if check and result.returncode:
        raise SystemExit(f"FAILED ({result.returncode}): {cmd}")
    return result.returncode


def find_unique(pattern, what):
    hits = sorted({Path(h).parent for h in glob.glob(pattern, recursive=True)}, key=lambda p: len(str(p)))
    if not hits:
        raise SystemExit(f"{what} not found ({pattern})")
    return hits[0]


def main_values(summary):
    """One line per benchmark: the main value (Evalita-LLM: mean over prompts), its chance level and stderr."""
    out = {}
    for name, bench in summary["benchmarks"].items():
        main = bench["main"]
        value = main["mean_over_prompts"] if "mean_over_prompts" in main else main["value"]
        stderr = main["mean_stderr"] if "mean_over_prompts" in main else main["stderr"]
        out[name] = {"metric": main["metric"], "value": value, "stderr": stderr, "chance": main["chance"]}
    return out


def evaluate(name, checkpoint, limit=None):
    out = OUT / (f"quick_{name}" if limit else name)
    extra = f" --limit {limit}" if limit else ""
    started = time.time()
    code = run(f"{sys.executable} scripts/evaluate_it_benchmarks.py --checkpoint {checkpoint} --out-dir {out} "
               f"{EVAL_ARGS}{extra}", check=False)
    entry = {"checkpoint": str(checkpoint), "out_dir": str(out), "returncode": code,
             "seconds": round(time.time() - started, 1), "status": "failed"}
    if code == 0 and (out / "summary.json").exists():
        summary = json.loads((out / "summary.json").read_text())
        entry.update(status=summary["status"], checkpoint_sha256=summary["checkpoint_sha256"],
                     scoring_seconds=summary["seconds"], truncated_requests=summary["truncated_requests"],
                     main=main_values(summary))
    return entry


def main():
    # 1) Exact code (sha256 + CODE_VERSION.txt written by kaggle/sync_code.sh) and the pilot models.
    code = find_unique(f"{INPUT}/**/scripts/evaluate_it_benchmarks.py", "Code dataset").parent
    for name, digest in EXPECTED_SHA256.items():
        actual = sha256(code / name)
        if actual != digest:
            raise SystemExit(f"Stale code dataset: {name} sha256 {actual[:12]} != expected {digest[:12]}")
    if not (code / "CODE_VERSION.txt").exists():
        raise SystemExit("CODE_VERSION.txt missing: upload the code with kaggle/sync_code.sh")
    report["code_version"] = (code / "CODE_VERSION.txt").read_text()
    shutil.copy(code / "CODE_VERSION.txt", WORK / "CODE_VERSION.txt")
    shutil.copytree(code, REPO, ignore=shutil.ignore_patterns("__pycache__"))
    models_dir = find_unique(f"{INPUT}/**/models/{PILOTS['pilot_lr_1'][0]}", "Pilot models")
    checkpoints = {}
    for name, (file, digest) in PILOTS.items():
        if sha256(models_dir / file) != digest:
            raise SystemExit(f"Pilot model {file} is not the recorded one (sha256 differs)")
        checkpoints[name] = models_dir / file
    report["code_source"], report["pilot_models"] = str(code), str(models_dir)
    save()

    # 2) Environment (docs/PROTOCOL.md: GPU model/UUID, driver, PyTorch/CUDA, CPU/RAM/storage, packages).
    run(f"nvidia-smi -L | tee {WORK}/gpu_uuid.txt", check=False)
    run(f"nvidia-smi -q > {WORK}/nvidia_smi_q.txt; nvidia-smi", check=False)
    run(f"(lscpu; echo; free -h; echo; df -h /tmp /kaggle/working) > {WORK}/machine.txt; cat {WORK}/machine.txt",
        check=False)
    run("grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt")
    run(f"{sys.executable} -m pip install -q -r /tmp/requirements_no_torch.txt")
    run(f"{sys.executable} -m pip install -q -r requirements-eval.txt")
    run(f"{sys.executable} -m pip freeze > {WORK}/pip_freeze.txt")
    run(f"{sys.executable} -c \"import torch; assert torch.cuda.is_available(), 'no CUDA GPU'; "
        f"print('GPU:', torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)\" "
        f"| tee {WORK}/torch_version.txt")

    # 3) Tests (discover by path: Kaggle has an unrelated package named "tests"), then the 50B checkpoint.
    for test in ("test_evaluate_it_benchmarks.py", "test_evaluate.py"):
        run(f"{sys.executable} -m unittest discover -s tests -p {test} -v")
    run(f"{sys.executable} scripts/download_checkpoints.py --checkpoint 50b")
    run(f"{sys.executable} scripts/verify_artifacts.py --checkpoints 50b")
    if sha256(REPO / CKPT_50B[0]) != CKPT_50B[1]:
        raise SystemExit("The 50B checkpoint is not the recorded one (sha256 differs)")
    checkpoints = {"50b": REPO / CKPT_50B[0], **checkpoints}

    # 4) Quick run on the 50B: a failure here stops the notebook before the long runs.
    quick = evaluate("50b", checkpoints["50b"], limit=QUICK_LIMIT)
    report["quick_50b"] = quick
    save()
    if quick["status"] == "failed":
        raise SystemExit("The quick run on the 50B failed: see the log")

    # 5) The four full runs. A failure is recorded and the next model still runs.
    for name, checkpoint in checkpoints.items():
        report["models"][name] = evaluate(name, checkpoint)
        save()

    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    print(json.dumps({n: {k: e.get(k) for k in ("status", "seconds", "main")} for n, e in report["models"].items()},
                     indent=2), flush=True)
    failed = [n for n, e in report["models"].items() if e["status"] != "complete"]
    print(f"bench_it_check finished; failed: {failed or 'none'}", flush=True)


if __name__ == "__main__":
    main()
