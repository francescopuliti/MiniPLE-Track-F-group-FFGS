"""MiniPLE Track F -- development measurement of the unmodified 50B on Kaggle (T4).

Italian loss + bits per byte on the full dev split, and English loss on the frozen validation
(128 x 2048), with scripts/evaluate_loss_it.py. Development numbers only: T4, sdpa attention,
fp16 (and fp32 as a precision check) -- never mixed with the final RTX 3090 results.

Inputs : code dataset francescopuliti/miniple-trackf-code,
         corpus = output of notebook francescopuliti/miniple-track-f-data-it (fineweb2_ita_3b/).
Output : /kaggle/working/eval_50b_dev_<dtype>.json, /kaggle/working/eval_before_report.json
"""
import glob
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

WORK = Path("/kaggle/working")
REPO = Path("/tmp/miniple-challenge")
REPORT = WORK / "eval_before_report.json"
report = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": [],
          "note": "development run on Kaggle T4; not comparable with final RTX 3090 numbers"}


def save():
    REPORT.write_text(json.dumps(report, indent=2) + "\n")


def run(cmd, cwd=None, check=True):
    print(f"\n[{time.strftime('%H:%M:%S')}] $ {cmd}", flush=True)
    start = time.time()
    result = subprocess.run(cmd, shell=True, cwd=cwd or REPO)
    report["steps"].append({"cmd": cmd, "returncode": result.returncode,
                            "seconds": round(time.time() - start, 1)})
    save()
    print(f"[{time.strftime('%H:%M:%S')}] exit {result.returncode} after {time.time() - start:.0f} s", flush=True)
    if check and result.returncode:
        raise SystemExit(f"FAILED ({result.returncode}): {cmd}")


# 1) Code (copied to /tmp so it is not saved as output) and the Italian corpus (read in place).
hits = [h for h in glob.glob("/kaggle/input/**/train.py", recursive=True)
        if (Path(h).parent / "scripts/evaluate_loss_it.py").exists()]
if not hits:
    raise SystemExit("Code dataset with scripts/evaluate_loss_it.py not found under /kaggle/input")
code = Path(sorted(hits, key=len)[0]).parent
shutil.copytree(code, REPO, ignore=shutil.ignore_patterns("__pycache__"))
corpora = [Path(m).parent for m in glob.glob("/kaggle/input/**/fineweb2_ita_3b/metadata.json", recursive=True)]
if not corpora:
    raise SystemExit("Italian corpus fineweb2_ita_3b/ not found under /kaggle/input")
CORPUS = sorted(corpora, key=lambda p: len(str(p)))[0]
report["code_source"], report["corpus"] = str(code), str(CORPUS)
save()
print("code:", code, "\ncorpus:", CORPUS, flush=True)

# 2) Environment, same non-torch requirements as the setup notebook.
run("nvidia-smi", check=False)
run("grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt")
run(f"{sys.executable} -m pip install -q -r /tmp/requirements_no_torch.txt")
import torch  # noqa: E402  (after the install step, like the setup notebook)
report["environment"] = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
                         "gpu_name": torch.cuda.get_device_name(0),
                         "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0)))}
save()

# 3) Fast tests of the evaluator, then the 50B checkpoint verified against the bundled manifest.
run(f"{sys.executable} -m unittest discover -s tests -p test_evaluate_loss_it.py -v")
run(f"{sys.executable} scripts/download_checkpoints.py --checkpoint 50b")
run(f"{sys.executable} scripts/verify_artifacts.py --checkpoints 50b")

# 4) The measurement: full dev split + frozen English validation, fp16 then fp32 as a precision check.
report["results"] = {}
for dtype in ("fp16", "fp32"):
    out = WORK / f"eval_50b_dev_{dtype}.json"
    run(f"{sys.executable} scripts/evaluate_loss_it.py --checkpoint baselines/50b/final_l3_mix.pt "
        f"--data-dir {CORPUS} --english --dtype {dtype} --attn sdpa --out {out}")
    report["results"][dtype] = json.loads(out.read_text())
    save()

report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
print(json.dumps(report, indent=2))
