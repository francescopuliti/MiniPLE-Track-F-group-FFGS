"""MiniPLE Track F -- data_it_v3: the Italian corpus re-prepared without benchmark contamination (Kaggle CPU).

Plan fixed in templates/PROPOSAL.md (Final evaluation, "Decontamination"; Changes to the plan, 7 December 2026):
  - the benchmark texts are rebuilt here with scripts/collect_benchmark_texts.py and must have the SHA256
    recorded in kaggle/runs/decon_count_v1 (no copy of the benchmarks is uploaded to Kaggle);
  - prepare_italian_data.py runs with the same settings as data_it_v2 (pinned FineWeb2 revision, 3B train
    tokens, ~5M dev / ~5M test, seed 1337) plus --benchmark-texts: every document of any split that
    contains a benchmark item is excluded (manifest excluded_benchmark_docs.jsonl);
  - the result is compared with data_it_v2 (mounted read-only): dev must be v2's dev without the excluded
    documents, followed by new ones; train must be v2's document sequence without the excluded documents,
    followed by new ones; train must have exactly the same number of tokens.

Output in /kaggle/working: fineweb2_ita_3b_v3/ (corpus, metadata.json, data.sha256, exclusion manifest),
data_it_v3_report.json, CODE_VERSION.txt, pip_freeze.txt, machine.txt. Benchmark texts and FineWeb2 parquet
files stay in /tmp.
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

import numpy as np

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
REPO = Path("/tmp/miniple-challenge")
OUT = WORK / "fineweb2_ita_3b_v3"
CACHE = Path("/tmp/fineweb2_ita_cache")
TEXTS = Path("/tmp/benchmark_texts/benchmark_texts_v1.jsonl")
REPORT = WORK / "data_it_v3_report.json"
TEXTS_SHA256 = "72b13a566eda772523a82f150280ac05b705d80b2bc50e20e5727a3ddecf180e"  # kaggle/runs/decon_count_v1
V2_MANIFEST_SHA256 = "29b83ca949f1d6a79b172fc0db79bfcfa6dc1fef1b2274142fb273cc316a85cf"  # runs/data_it_v2/data.sha256
EXPECTED_SHA256 = {            # Kaggle may mount a previous dataset version right after an upload
    "prepare_italian_data.py": "66e72558241953c082b255f9f4d76411e0e58ca2ea2023f56078a1ef9495d370",
    "scripts/collect_benchmark_texts.py": "7db0c760e5d2b41380d1639bdd96d131200bbbb7c0a7171badacadbaaf2842a5",
    "tests/test_prepare_italian_data.py": "07522ef80577ebe95605db3a0a99cd07fc92e3294875567ab9dd13a67a8f123f",
    "tests/test_collect_benchmark_texts.py": "e2f076874f2be12e654d7e169b3cbc14a72ab1e1972af8d84d2e1b6d08e72b2b",
    "tokenizer_utils.py": "1c7bbc017a76b06a7af1e8750d0a808de9bb5ec6542e303c59ca49e10cf5d0b4",
}
PREPARE_ARGS = "--train-tokens 3000000000 --dev-tokens 5000000 --test-tokens 5000000 --seed 1337"
report = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": [],
          "note": "development run on a Kaggle CPU session; prepares data only"}


def save():
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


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


# --------------------------------------------------------------------------- #
# Comparison with data_it_v2 (pure functions, tested in test_data_it_v3.py)
# --------------------------------------------------------------------------- #

def document_hashes(bin_path, bos, chunk=1 << 26):
    """BLAKE2b-128 of the tokens of every document (BOS to next BOS) of a uint16 token file, in order."""
    tokens = np.memmap(bin_path, dtype=np.uint16, mode="r")
    starts = np.concatenate([np.flatnonzero(tokens[i:i + chunk] == bos) + i for i in range(0, tokens.size, chunk)])
    ends = np.append(starts[1:], tokens.size)
    return [hashlib.blake2b(tokens[s:e].tobytes(), digest_size=16).digest() for s, e in zip(starts, ends)]


def compare_train(v2, v3, excluded_in_train):
    """v3 must be v2's documents minus the removed ones, in the same order, followed by new documents.

    The last document of each file is cut to the exact size, so it is left out. Removed documents can only be
    benchmark exclusions, so there are at most ``excluded_in_train`` of them.
    """
    v2, v3 = v2[:-1], v3[:-1]
    present = set(v3)
    removed = [h for h in v2 if h not in present]
    kept = [h for h in v2 if h in present]
    return {"v2_documents": len(v2), "v3_documents": len(v3), "removed_from_v2": len(removed),
            "excluded_train_documents": excluded_in_train, "new_documents": len(v3) - len(kept),
            "v2_without_removed_is_prefix_of_v3": v3[:len(kept)] == kept,
            "removed_within_exclusions": len(removed) <= excluded_in_train,
            "ok": v3[:len(kept)] == kept and len(removed) <= excluded_in_train}


def compare_dev(v2_ids, v3_ids, excluded_ids):
    """v3 dev must be v2 dev without the excluded documents, followed by the next documents of the stream."""
    kept = [i for i in v2_ids if i not in excluded_ids]
    return {"v2_documents": len(v2_ids), "v3_documents": len(v3_ids),
            "removed_from_v2": len(v2_ids) - len(kept), "new_documents": len(v3_ids) - len(kept),
            "ok": v3_ids[:len(kept)] == kept and not set(v3_ids) & excluded_ids}


def read_ids(index_path):
    return [json.loads(line)["id"] for line in Path(index_path).read_text().splitlines()]


def find_unique(pattern, what):
    hits = sorted({Path(h).parent for h in glob.glob(pattern, recursive=True)}, key=lambda p: len(str(p)))
    if not hits:
        raise SystemExit(f"{what} not found ({pattern})")
    return hits[0]


def main():
    # 1) Exact code (sha256 + CODE_VERSION.txt written by kaggle/sync_code.sh) and the v2 corpus.
    code = find_unique(f"{INPUT}/**/scripts/collect_benchmark_texts.py", "Code dataset").parent
    for name, digest in EXPECTED_SHA256.items():
        actual = sha256(code / name)
        if actual != digest:
            raise SystemExit(f"Stale code dataset: {name} sha256 {actual[:12]} != expected {digest[:12]}")
    if not (code / "CODE_VERSION.txt").exists():
        raise SystemExit("CODE_VERSION.txt missing: upload the code with kaggle/sync_code.sh")
    report["code_version"] = (code / "CODE_VERSION.txt").read_text()
    shutil.copy(code / "CODE_VERSION.txt", WORK / "CODE_VERSION.txt")
    shutil.copytree(code, REPO, ignore=shutil.ignore_patterns("__pycache__"))
    v2 = find_unique(f"{INPUT}/**/fineweb2_ita_3b/data.sha256", "data_it_v2 corpus")
    if sha256(v2 / "data.sha256") != V2_MANIFEST_SHA256:
        raise SystemExit("The mounted data_it_v2 is not the recorded one (data.sha256 differs)")
    report["code_source"], report["v2_corpus"] = str(code), str(v2)
    save()

    # 2) Environment and dependencies (same non-torch requirements as before).
    run(f"(nproc; lscpu; echo; free -h; echo; df -h /tmp /kaggle/working) > {WORK}/machine.txt; "
        f"cat {WORK}/machine.txt", check=False)
    run("grep -v -E '^torch' requirements.txt > /tmp/requirements_no_torch.txt")
    run(f"{sys.executable} -m pip install -q -r /tmp/requirements_no_torch.txt")
    run(f"{sys.executable} -m pip freeze > {WORK}/pip_freeze.txt")
    report["python"] = sys.version.split()[0]

    # 3) Offline tests of the two scripts (discover by path: Kaggle has an unrelated package named "tests").
    run(f"{sys.executable} -m unittest discover -s tests -p test_prepare_italian_data.py -v")
    run(f"{sys.executable} -m unittest discover -s tests -p test_collect_benchmark_texts.py -v")

    # 4) Benchmark texts, rebuilt from the pinned dataset revisions; must be the file measured on 7 December.
    run(f"{sys.executable} scripts/collect_benchmark_texts.py --out {TEXTS} > /tmp/collect.log 2>&1; "
        f"tail -n 40 /tmp/collect.log")
    report["benchmark_texts_sha256"] = sha256(TEXTS)
    save()
    if report["benchmark_texts_sha256"] != TEXTS_SHA256:
        raise SystemExit(f"Benchmark texts differ from decon_count_v1: {report['benchmark_texts_sha256']}")

    # 5) The corpus, same settings as data_it_v2 plus --benchmark-texts.
    os.environ["TQDM_MININTERVAL"] = "120"  # keep the Kaggle log readable
    run(f"{sys.executable} prepare_italian_data.py --out-dir {OUT} --cache-dir {CACHE} {PREPARE_ARGS} "
        f"--benchmark-texts {TEXTS}")
    shutil.rmtree(CACHE, ignore_errors=True)

    # 6) Verify the written files.
    run("sha256sum -c data.sha256", cwd=OUT)
    metadata = json.loads((OUT / "metadata.json").read_text())
    report["files"] = metadata["files"]
    report["sizes_match_metadata"] = all((OUT / n).stat().st_size == t * 2 for n, t in metadata["files"].items())
    report["train_counts"] = metadata["splits"]["train"]["counts"]
    report["heldout_skipped"] = metadata["splits"]["heldout_selection"]["skipped"]
    report["benchmark_decontamination"] = metadata["benchmark_decontamination"]
    report["data_sha256"] = (OUT / "data.sha256").read_text()
    save()

    # 7) Compare with data_it_v2.
    v2_meta = json.loads((v2 / "metadata.json").read_text())
    excluded = [json.loads(line) for line in (OUT / "excluded_benchmark_docs.jsonl").read_text().splitlines()]
    excluded_ids = {r["id"] for r in excluded}
    comparison = {"train_size_equal_v2": metadata["files"]["train_it.bin"] == v2_meta["files"]["train_it.bin"],
                  "dev_test_tokens": {n: {"v2": v2_meta["files"][n], "v3": metadata["files"][n]}
                                      for n in ("dev_it.bin", "test_it.bin")},
                  "dev": compare_dev(read_ids(v2 / "dev_it_docs.jsonl"), read_ids(OUT / "dev_it_docs.jsonl"),
                                     excluded_ids)}
    v2_test, v3_test = set(read_ids(v2 / "test_it_docs.jsonl")), read_ids(OUT / "test_it_docs.jsonl")
    comparison["test"] = {"v3_documents": len(v3_test), "also_in_v2_test": len(v2_test & set(v3_test)),
                          "ok": not set(v3_test) & excluded_ids}
    sys.path.insert(0, str(REPO))
    from tokenizers import Tokenizer
    from tokenizer_utils import BOS_TOKEN
    bos = Tokenizer.from_file(str(OUT / "tokenizer.json")).token_to_id(BOS_TOKEN)
    start = time.time()
    comparison["train"] = compare_train(document_hashes(v2 / "train_it.bin", bos),
                                        document_hashes(OUT / "train_it.bin", bos),
                                        sum(r["split"] == "train" for r in excluded))
    comparison["train"]["seconds"] = round(time.time() - start)
    report["comparison_with_v2"] = comparison
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    print(json.dumps({k: report[k] for k in ("files", "train_counts", "heldout_skipped", "comparison_with_v2")},
                     indent=2), flush=True)
    checks = [report["sizes_match_metadata"], comparison["train_size_equal_v2"], comparison["dev"]["ok"],
              comparison["test"]["ok"], comparison["train"]["ok"]]
    if not all(checks):
        raise SystemExit(f"Checks failed: {checks}")
    print("data_it_v3 complete; all checks passed.", flush=True)


if __name__ == "__main__":
    main()
