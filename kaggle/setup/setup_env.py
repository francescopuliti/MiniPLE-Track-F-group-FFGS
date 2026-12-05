"""MiniPLE Track F -- Kaggle environment setup and smoke test.

DEVELOPMENT ONLY: numbers produced here (T4, FP16/FP32, SDPA attention) are not
comparable with the final RTX 3090 BF16 results and must not enter the report tables.

Steps: copy code from the input dataset, record the environment, install the
non-torch requirements, run the repo's CPU checks and tests, download and verify
the 50B checkpoint, then score the frozen English validation (128 x 2048) with
SDPA attention in FP16 and FP32. Everything is summarized in setup_report.json.
"""
import glob
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

WORK = Path("/kaggle/working")
REPO = WORK / "miniple-challenge"
REPORT = WORK / "setup_report.json"
report = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": []}


def save():
    REPORT.write_text(json.dumps(report, indent=2) + "\n")


def run(cmd, check=True):
    print(f"\n$ {cmd}", flush=True)
    start = time.time()
    result = subprocess.run(cmd, shell=True, cwd=REPO if REPO.exists() else WORK)
    report["steps"].append({"cmd": cmd, "returncode": result.returncode,
                            "seconds": round(time.time() - start, 1)})
    save()
    if check and result.returncode:
        raise SystemExit(f"FAILED ({result.returncode}): {cmd}")
    return result.returncode


# 1) Code from the private dataset (a directory, or a zip Kaggle did not expand).
def repo_roots(base):
    hits = glob.glob(f"{base}/**/train.py", recursive=True)
    return sorted((h for h in hits if all((Path(h).parent / f).exists() for f in ("model.py", "prepare_data.py"))),
                  key=len)


print("input tree:", sorted(glob.glob("/kaggle/input/*")) + sorted(glob.glob("/kaggle/input/*/*"))[:20], flush=True)
candidates = repo_roots("/kaggle/input")
if not candidates:
    for archive in glob.glob("/kaggle/input/**/*.zip", recursive=True):
        zipfile.ZipFile(archive).extractall("/tmp/code")
    candidates = repo_roots("/tmp/code")
if not candidates:
    raise SystemExit("Code dataset not found under /kaggle/input")
shutil.copytree(Path(candidates[0]).parent, REPO, ignore=shutil.ignore_patterns("__pycache__"))
report["code_source"] = str(Path(candidates[0]).parent)

# 2) Environment record.
import torch  # noqa: E402

gpu = torch.cuda.is_available()
report["environment"] = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "gpu_count": torch.cuda.device_count(),
    "gpu_name": torch.cuda.get_device_name(0) if gpu else None,
    "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0))) if gpu else None,
    "bf16_supported": bool(gpu and torch.cuda.is_bf16_supported()),
}
print(json.dumps(report["environment"], indent=2), flush=True)
run("nvidia-smi", check=False)

# 3) Requirements without touching Kaggle's CUDA build of torch.
run("grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt || true")
run(f"{sys.executable} -m pip install -q -r /tmp/requirements_no_torch.txt")

# 4) Repository checks (CPU).
run(f"{sys.executable} scripts/check_starter.py", check=False)
run(f"{sys.executable} scripts/verify_artifacts.py --checkpoints none")
run(f"{sys.executable} -m unittest discover -s tests -v", check=False)

# 5) 50B checkpoint, verified against the bundled manifest.
run(f"{sys.executable} scripts/download_checkpoints.py --checkpoint 50b")
run(f"{sys.executable} scripts/verify_artifacts.py --checkpoints 50b")

# 6) Smoke evaluation: frozen English validation, SDPA attention, FP16 vs FP32.
smoke = WORK / "smoke_eval.py"
smoke.write_text('''
import json, math, sys, time
from pathlib import Path
import torch
sys.path.insert(0, ".")
from model import MiniPLE, MiniPLEConfig
from train import MemmapTokenLoader, evaluate
name = sys.argv[1]
dtype = {"fp16": torch.float16, "fp32": torch.float32}[name]
state = torch.load("baselines/50b/final_l3_mix.pt", map_location="cpu", weights_only=False)
cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
cfg.attn_backend, cfg.loss_backend, cfg.gradient_checkpointing = "sdpa", "chunked", False
model = MiniPLE(cfg)
model.load_state_dict(state["model"], strict=True)
del state
device = torch.device("cuda")
model.to(device).eval()
loader = MemmapTokenLoader(Path("baselines/validation/val_l2.bin"), 4, 2048, device, seed=1387)
torch.cuda.synchronize(); start = time.time()
with torch.inference_mode():
    loss = evaluate(model, loader, 128, device, dtype)
torch.cuda.synchronize()
print(json.dumps({"dtype": name, "attention": "sdpa", "loss": loss, "finite": math.isfinite(loss),
                  "reference_3090_bf16_flash": 2.799718, "seconds": round(time.time() - start, 1),
                  "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}))
''')
report["smoke_eval"] = []
for name in ("fp16", "fp32"):
    out = subprocess.run([sys.executable, str(smoke), name], cwd=REPO, capture_output=True, text=True)
    print(out.stdout[-2000:], out.stderr[-4000:], flush=True)
    line = next((l for l in reversed(out.stdout.splitlines()) if l.startswith("{")), None)
    report["smoke_eval"].append(json.loads(line) if line else {"dtype": name, "error": out.stderr[-1500:]})
    save()

# 7) Package snapshot.
(WORK / "pip_freeze.txt").write_text(
    subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout)
report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
print(json.dumps(report, indent=2))
