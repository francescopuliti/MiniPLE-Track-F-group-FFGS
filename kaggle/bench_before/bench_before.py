"""MiniPLE Track F -- development run of the 4 original English benchmarks on the unmodified 50B (Kaggle T4).

HellaSwag, PIQA, ARC-Easy, ARC-Challenge with scripts/evaluate.py, zero-shot, full sets (no --limit),
batch size 8 like the 3090 reference (baselines/50b/evaluation_metadata.json), but with
--attn sdpa --dtype fp16 because the T4 has no FlashAttention and no native BF16.
Development numbers only: never mixed with the final RTX 3090 results.

Output: /kaggle/working/bench_50b_t4_fp16.json, /kaggle/working/bench_before_report.json
"""
import glob
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

WORK = Path("/kaggle/working")
REPO = Path("/tmp/miniple-challenge")
REPORT = WORK / "bench_before_report.json"
OUT = WORK / "bench_50b_t4_fp16.json"
REFERENCE = {"hellaswag": ("acc_norm,none", 0.39225253933479387), "piqa": ("acc,none", 0.6795429815016322),
             "arc_easy": ("acc,none", 0.5837542087542088), "arc_challenge": ("acc_norm,none", 0.2764505119453925)}
report = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": [],
          "note": "development run on Kaggle T4 (sdpa, fp16); not comparable with final RTX 3090 numbers"}


def save():
    REPORT.write_text(json.dumps(report, indent=2) + "\n")


def run(cmd, check=True):
    # bash + pipefail so a failing command is not hidden by the progress filter after the pipe
    print(f"\n[{time.strftime('%H:%M:%S')}] $ {cmd}", flush=True)
    start = time.time()
    result = subprocess.run(["bash", "-o", "pipefail", "-c", cmd], cwd=REPO)
    report["steps"].append({"cmd": cmd, "returncode": result.returncode, "seconds": round(time.time() - start, 1)})
    save()
    print(f"[{time.strftime('%H:%M:%S')}] exit {result.returncode} after {time.time() - start:.0f} s", flush=True)
    if check and result.returncode:
        raise SystemExit(f"FAILED ({result.returncode}): {cmd}")


# 1) Code from the private dataset (copied to /tmp, not saved as output); it must contain the new options.
hits = [h for h in glob.glob("/kaggle/input/**/train.py", recursive=True)
        if (Path(h).parent / "scripts/evaluate.py").exists()
        and "--attn" in (Path(h).parent / "scripts/evaluate.py").read_text(errors="ignore")]
if not hits:
    raise SystemExit("Code dataset with the updated scripts/evaluate.py (--attn/--dtype) not found")
code = Path(sorted(hits, key=len)[0]).parent
# Kaggle can mount the previous dataset version right after an upload: require the exact files.
EXPECTED_SHA256 = {'scripts/evaluate.py': 'b7598a137ffd17fa0b368a3b9caed542cfa411dd27d95788eb63b75eb4ffdc4f', 'tests/test_evaluate.py': 'a92ea43a4860a8dac1e2ebdb6a3f2b29f0f32e7ea74988534aa5439c3ad66425'}
for name, digest in EXPECTED_SHA256.items():
    actual = hashlib.sha256((code / name).read_bytes()).hexdigest()
    if actual != digest:
        raise SystemExit(f"Stale code dataset: {name} sha256 {actual[:12]} != expected {digest[:12]}")
shutil.copytree(code, REPO, ignore=shutil.ignore_patterns("__pycache__"))
report["code_source"] = str(code)
save()

# 2) Environment: repo requirements without torch, then the pinned benchmark harness.
run("nvidia-smi", check=False)
run("grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt")
run(f"{sys.executable} -m pip install -q -r /tmp/requirements_no_torch.txt")
run(f"{sys.executable} -m pip install -q -r requirements-eval.txt")
run(f"{sys.executable} -m pip freeze | grep -i -E '^(torch|lm.eval|datasets|tokenizers|numpy)' "
    f"| tee {WORK / 'versions.txt'}")

# 3) Tests of the evaluator options, then the 50B checkpoint verified against the bundled manifest.
# The GPU is required: without it the GPU test would be skipped and the benchmarks would run on CPU.
run(f"{sys.executable} -c \"import torch; assert torch.cuda.is_available(), 'no CUDA GPU'; "
    f"print('GPU:', torch.cuda.get_device_name(0))\"")
run(f"{sys.executable} -m unittest discover -s tests -p test_evaluate.py -v")
run(f"{sys.executable} scripts/download_checkpoints.py --checkpoint 50b")
run(f"{sys.executable} scripts/verify_artifacts.py --checkpoints 50b")

# 4) The 4 benchmarks, full sets. tqdm redraws one line with \r, invisible in Kaggle logs: turn it into lines.
os.environ["TQDM_MININTERVAL"] = "60"
run(f"{sys.executable} scripts/evaluate.py --checkpoint baselines/50b/final_l3_mix.pt "
    f"--data-dir baselines/validation --batch-size 8 --attn sdpa --dtype fp16 --out {OUT} 2>&1 "
    f"| stdbuf -oL tr '\\r' '\\n'")

# 5) Side-by-side with the 3090 reference (development comparison only).
result = json.loads(OUT.read_text())
report["environment"] = result.get("environment")
report["comparison_with_3090_reference"] = {}
for task, (metric, ref) in REFERENCE.items():
    r = result["results"][task]
    value, stderr = r[metric], r[metric.replace(",", "_stderr,")]
    report["comparison_with_3090_reference"][task] = {
        "metric": metric, "t4_fp16": value, "stderr": stderr, "rtx3090_bf16_flash": ref,
        "difference": value - ref, "within_2_stderr": abs(value - ref) <= 2 * stderr}
report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
print(json.dumps(report["comparison_with_3090_reference"], indent=2))
