"""MiniPLE Track F -- build the Italian corpus (FineWeb2 ita_Latn, 3B train tokens) on a Kaggle CPU session.

Output (kept as this notebook's output, mountable by later notebooks via kernel_sources):
  /kaggle/working/fineweb2_ita_3b/   train_it.bin, dev_it.bin, test_it.bin, *_docs.jsonl,
                                     tokenizer.json, metadata.json, data.sha256
  /kaggle/working/prepare_report.json
Raw source parquet files are cached in /tmp so they are not saved as output.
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
OUT = WORK / "fineweb2_ita_3b"
CACHE = Path("/tmp/fineweb2_ita_cache")
REPORT = WORK / "prepare_report.json"
report = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": []}


def save():
    REPORT.write_text(json.dumps(report, indent=2) + "\n")


def run(cmd, cwd=None, check=True):
    print(f"\n$ {cmd}", flush=True)
    start = time.time()
    result = subprocess.run(cmd, shell=True, cwd=cwd or REPO)
    report["steps"].append({"cmd": cmd, "returncode": result.returncode,
                            "seconds": round(time.time() - start, 1)})
    save()
    if check and result.returncode:
        raise SystemExit(f"FAILED ({result.returncode}): {cmd}")


# 1) Code from the private dataset; the repo copy lives in /tmp (not saved as output).
hits = [h for h in glob.glob("/kaggle/input/**/train.py", recursive=True)
        if all((Path(h).parent / f).exists() for f in ("model.py", "prepare_italian_data.py"))]
if not hits:
    raise SystemExit("Code dataset with prepare_italian_data.py not found under /kaggle/input")
shutil.copytree(Path(sorted(hits, key=len)[0]).parent, REPO, ignore=shutil.ignore_patterns("__pycache__"))
report["code_source"] = str(Path(sorted(hits, key=len)[0]).parent)
report["machine"] = {"cpus": os.cpu_count(), "python": sys.version.split()[0]}
run("df -h /tmp /kaggle/working | cat", check=False)
run("free -g | cat", check=False)

# 2) Same non-torch requirements as the setup notebook.
run("grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt")
run(f"{sys.executable} -m pip install -q -r /tmp/requirements_no_torch.txt")

# 3) Fast offline tests of the preparation script before the long run.
# Discover by path: Kaggle has an unrelated installed package named "tests".
run(f"{sys.executable} -m unittest discover -s tests -p test_prepare_italian_data.py -v")

# 4) The corpus: pinned FineWeb2 revision, 3B train tokens, seed 1337, ~5M dev / ~5M test.
os.environ["TQDM_MININTERVAL"] = "120"  # keep the Kaggle log readable
run(f"{sys.executable} prepare_italian_data.py --out-dir {OUT} --cache-dir {CACHE} "
    f"--train-tokens 3000000000 --dev-tokens 5000000 --test-tokens 5000000 --seed 1337")

# 5) Verify the written files and summarize.
run("sha256sum -c data.sha256", cwd=OUT)
metadata = json.loads((OUT / "metadata.json").read_text())
expected_bytes = {name: tokens * 2 for name, tokens in metadata["files"].items()}
actual_bytes = {name: (OUT / name).stat().st_size for name in expected_bytes}
report["files"] = metadata["files"]
report["sizes_match_metadata"] = expected_bytes == actual_bytes
report["train_counts"] = metadata["splits"]["train"]["counts"]
report["train_sources"] = [{k: s[k] for k in ("file", "sha256", "row_groups", "row_groups_read")}
                           for s in metadata["splits"]["train"]["sources"]]
report["heldout_skipped"] = metadata["splits"]["heldout_selection"]["skipped"]
report["tokenizer_stats"] = {k: {m: v.get(m) for m in ("documents", "bytes_per_token", "tokens_per_word")}
                             for k, v in metadata["tokenizer_stats"].items()}
shutil.rmtree(CACHE, ignore_errors=True)
report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
print(json.dumps(report, indent=2))
if not report["sizes_match_metadata"]:
    raise SystemExit("File sizes do not match metadata token counts")
