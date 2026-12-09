"""MiniPLE Track F -- the unmodified 50B measured again on the decontaminated Italian dev split (Kaggle T4).

Why: the corpus was re-prepared without benchmark contamination (record kaggle/runs/data_it_v3, adopted on
9 December 2026), and dev changed by 4 removed and 5 new documents. templates/PROPOSAL.md says that Italian
dev values measured before the re-preparation, including the 50B's 2.2154 bpb, are measured again on the new
dev split and only the new values are compared.

What: scripts/evaluate_loss_it.py with the same settings as eval_before_v1 (full dev, English validation
128 x 2048, sdpa, batch 4):
  1. dev v3, fp16 (the development precision of the pilot and of later T4 runs);
  2. dev v3, fp32 (precision check, as in eval_before_v1);
  3. dev v2, fp16, as a control: it must reproduce eval_before_v1 (CE 4.221075), so that the difference
     between 1 and the old value comes from the data and not from the run.
Development numbers only (T4): never mixed with the final RTX 3090 results.

Inputs: code dataset francescopuliti/miniple-trackf-code (kaggle-code-v7; the evaluator is unchanged since
kaggle-code-v2), corpus v3 = output of francescopuliti/miniple-track-f-data-it-v3, corpus v2 = output of
francescopuliti/miniple-track-f-data-it.
Output in /kaggle/working: eval_50b_dev_v3_report.json, eval_50b_<corpus>_<dtype>.json, CODE_VERSION.txt,
pip_freeze.txt, machine.txt, gpu_uuid.txt, nvidia_smi_q.txt, torch_version.txt.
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
REPORT_NAME = "eval_50b_dev_v3_report.json"
CKPT = "baselines/50b/final_l3_mix.pt"
CORPUS_MANIFEST_SHA256 = {     # sha256 of each corpus's data.sha256 (kaggle/runs/data_it_v3, data_it_v2)
    "v3": "ddd0e78474c23d1d54c57c22dff0d972d34ab233f87366945f78ad183d24ed01",
    "v2": "29b83ca949f1d6a79b172fc0db79bfcfa6dc1fef1b2274142fb273cc316a85cf",
}
CORPUS_DIR = {"v3": "fineweb2_ita_3b_v3", "v2": "fineweb2_ita_3b"}
MEASUREMENTS = (("v3", "fp16"), ("v3", "fp32"), ("v2", "fp16"))
EVAL_ARGS = "--english --attn sdpa --batch-size 4"
EVAL_BEFORE_V1_FP16 = {"italian_loss": 4.221075496532936, "italian_bpb": 2.2154373769164946,
                       "english_loss": 2.7963599115610123}   # kaggle/runs/eval_before_v1, dev v2
REPRODUCTION_TOLERANCE = 1e-4
EXPECTED_SHA256 = {            # Kaggle may mount a previous dataset version right after an upload
    "scripts/evaluate_loss_it.py": "9a6442d61792781509d6e48c370bbe1006597126761f5df3a47ccc83243ffea4",
    "tests/test_evaluate_loss_it.py": "a618ddfb04f31d58d9024d644ed85c9cada1ab7289462de57ffaa3622c73cb8b",
    "train.py": "803b4d496e3bfe1e4124d0b329b7d3117cab113191c680b256a023c4263c91b8",
    "model.py": "dbe0d3eb8e4faf2f46c6856d6eee23de7264fd1b36421bc40aadaf40f664a03f",
    "tokenizer_utils.py": "1c7bbc017a76b06a7af1e8750d0a808de9bb5ec6542e303c59ca49e10cf5d0b4",
}
report = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": [], "results": {},
          "note": "development run on Kaggle T4; not comparable with final RTX 3090 numbers"}


def save():
    (WORK / REPORT_NAME).write_text(json.dumps(report, indent=2) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd, cwd=None, check=True):
    print(f"\n[{time.strftime('%H:%M:%S')}] $ {cmd}", flush=True)
    start = time.time()
    result = subprocess.run(["bash", "-o", "pipefail", "-c", cmd], cwd=cwd or REPO)
    report["steps"].append({"cmd": cmd, "returncode": result.returncode, "seconds": round(time.time() - start, 1)})
    save()
    print(f"[{time.strftime('%H:%M:%S')}] exit {result.returncode} after {time.time() - start:.0f} s", flush=True)
    if check and result.returncode:
        raise SystemExit(f"FAILED ({result.returncode}): {cmd}")


def find_unique(pattern, what):
    hits = sorted({Path(h).parent for h in glob.glob(pattern, recursive=True)}, key=lambda p: len(str(p)))
    if not hits:
        raise SystemExit(f"{what} not found ({pattern})")
    return hits[0]


def summary(result):
    """The numbers compared later, from one evaluate_loss_it.py output."""
    dev = result["italian"]["dev"]
    return {"italian_loss": dev["loss"], "italian_bpb": dev["bits_per_byte"], "english_loss": result["english"]["loss"],
            "windows": dev["windows"], "documents": dev["documents_checked"], "file_sha256": dev["file_sha256"],
            "dtype": result["environment"]["dtype"], "seconds": dev["seconds"]}


def compare(results):
    """Control: dev v2 fp16 must reproduce eval_before_v1; then the change from dev v2 to dev v3."""
    control, new = results["v2_fp16"], results["v3_fp16"]
    diffs = {k: control[k] - EVAL_BEFORE_V1_FP16[k] for k in EVAL_BEFORE_V1_FP16}
    return {"control_minus_eval_before_v1": diffs,
            "control_reproduces_eval_before_v1": all(abs(d) <= REPRODUCTION_TOLERANCE for d in diffs.values()),
            "tolerance": REPRODUCTION_TOLERANCE,
            "v3_minus_v2_fp16": {k: new[k] - control[k] for k in ("italian_loss", "italian_bpb", "english_loss")},
            "v3_fp32_minus_fp16": {k: results["v3_fp32"][k] - new[k]
                                   for k in ("italian_loss", "italian_bpb", "english_loss")}}


def main():
    # 1) Exact code (sha256 + CODE_VERSION.txt written by kaggle/sync_code.sh) and the two corpora.
    code = find_unique(f"{INPUT}/**/scripts/evaluate_loss_it.py", "Code dataset").parent
    for name, digest in EXPECTED_SHA256.items():
        actual = sha256(code / name)
        if actual != digest:
            raise SystemExit(f"Stale code dataset: {name} sha256 {actual[:12]} != expected {digest[:12]}")
    if not (code / "CODE_VERSION.txt").exists():
        raise SystemExit("CODE_VERSION.txt missing: upload the code with kaggle/sync_code.sh")
    report["code_version"] = (code / "CODE_VERSION.txt").read_text()
    shutil.copy(code / "CODE_VERSION.txt", WORK / "CODE_VERSION.txt")
    shutil.copytree(code, REPO, ignore=shutil.ignore_patterns("__pycache__"))
    corpora = {}
    for name, folder in CORPUS_DIR.items():
        corpora[name] = find_unique(f"{INPUT}/**/{folder}/data.sha256", f"corpus {name} ({folder})")
        if sha256(corpora[name] / "data.sha256") != CORPUS_MANIFEST_SHA256[name]:
            raise SystemExit(f"The mounted corpus {name} is not the recorded one (data.sha256 differs)")
    report["code_source"], report["corpora"] = str(code), {k: str(v) for k, v in corpora.items()}
    save()

    # 2) Environment (docs/PROTOCOL.md: GPU model/UUID, driver, PyTorch/CUDA, CPU/RAM/storage, packages).
    run(f"nvidia-smi -L | tee {WORK}/gpu_uuid.txt", check=False)
    run(f"nvidia-smi -q > {WORK}/nvidia_smi_q.txt; nvidia-smi", check=False)
    run(f"(lscpu; echo; free -h; echo; df -h /tmp /kaggle/working) > {WORK}/machine.txt; cat {WORK}/machine.txt",
        check=False)
    run("grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt")
    run(f"{sys.executable} -m pip install -q -r /tmp/requirements_no_torch.txt")
    run(f"{sys.executable} -m pip freeze > {WORK}/pip_freeze.txt")
    run(f"{sys.executable} -c \"import torch; assert torch.cuda.is_available(), 'no CUDA GPU'; "
        f"print('GPU:', torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)\" "
        f"| tee {WORK}/torch_version.txt")

    # 3) Tests of the evaluator (discover by path: Kaggle has an unrelated package named "tests"), then the
    #    50B checkpoint verified against the bundled manifest.
    run(f"{sys.executable} -m unittest discover -s tests -p test_evaluate_loss_it.py -v")
    run(f"{sys.executable} scripts/download_checkpoints.py --checkpoint 50b")
    run(f"{sys.executable} scripts/verify_artifacts.py --checkpoints 50b")

    # 4) The measurements.
    for corpus, dtype in MEASUREMENTS:
        out = WORK / f"eval_50b_{corpus}_{dtype}.json"
        run(f"{sys.executable} scripts/evaluate_loss_it.py --checkpoint {CKPT} --data-dir {corpora[corpus]} "
            f"{EVAL_ARGS} --dtype {dtype} --out {out}")
        report["results"][f"{corpus}_{dtype}"] = summary(json.loads(out.read_text()))
        save()

    # 5) Control and comparison.
    report["comparison"] = compare(report["results"])
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    print(json.dumps({k: report[k] for k in ("results", "comparison")}, indent=2), flush=True)
    if not report["comparison"]["control_reproduces_eval_before_v1"]:
        print("WARNING: the dev v2 control does not reproduce eval_before_v1 within the tolerance.", flush=True)
    print("eval_50b_dev_v3 complete.", flush=True)


if __name__ == "__main__":
    main()
