"""Compare the outputs of the 3090-like environment on the Mac with the Kaggle-like environment and Kaggle.

Usage: python -I compare.py RECORDS_A RECORDS_B            per-question records (records.jsonl.gz)
       python -I compare.py --json A.json B.json            numbers in two result files
Records: matched on (task, doc_id); fields that differ, then the log-likelihood differences and the choices. JSON: every number at the same key, with the largest absolute difference.
"""
import gzip
import json
import sys


def records(path):
    with gzip.open(path, "rt") as handle:
        return {(r["task"], r["doc_id"]): r for r in map(json.loads, handle)}


def compare_records(path_a, path_b):
    a, b = records(path_a), records(path_b)
    print(f"questions {len(a)} / {len(b)}; same (task, doc_id): {a.keys() == b.keys()}")
    keys = sorted(a.keys() & b.keys())
    for field in ("doc_hash", "prompt_hash", "gold", "length", "byte_length", "text"):
        differ = [k for k in keys if a[k].get(field) != b[k].get(field)]
        tasks = sorted({k[0] for k in differ})
        print(f"{field} differs in {len(differ)} questions" + (f" (tasks {tasks})" if differ else ""))
    diffs = sorted(abs(x - y) for k in keys for x, y in zip(a[k]["loglik"], b[k]["loglik"]))
    print(f"log-likelihood |diff| over {len(diffs)} options: max {diffs[-1]:.6g}, "
          f"median {diffs[len(diffs) // 2]:.6g}, identical {sum(d == 0 for d in diffs)}")
    for field in ("pred", "pred_norm"):
        print(f"{field} differs in {sum(a[k][field] != b[k][field] for k in keys)} questions")


def numbers(value, prefix=""):
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            out.update(numbers(item, f"{prefix}{key}."))
        return out
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return {prefix.rstrip("."): value}
    return {}


def compare_json(path_a, path_b, skip=("seconds",)):
    a, b = (numbers(json.load(open(p))) for p in (path_a, path_b))
    keys = sorted(k for k in a.keys() & b.keys() if not any(s in k for s in skip))
    worst = max(((abs(a[k] - b[k]), k) for k in keys), default=(0, None))
    print(f"{len(keys)} numbers compared (timings skipped); identical {sum(a[k] == b[k] for k in keys)}; "
          f"largest |diff| {worst[0]:.6g} at {worst[1]}; only in one file: {sorted(a.keys() ^ b.keys())}")


if __name__ == "__main__":
    if sys.argv[1] == "--json":
        compare_json(sys.argv[2], sys.argv[3])
    else:
        compare_records(sys.argv[1], sys.argv[2])
