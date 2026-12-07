"""Count how many Italian corpus documents the decontamination rule would remove (measurement only).

Reads the whole held-out source file and a seeded random sample of train row groups, applies the
matching of prepare_italian_data.BenchmarkSet, and reports removals per benchmark, per item length
(what a minimum-length threshold would change), with and without splitting tweets at anonymization
placeholders, plus the items that remove most documents.

Usage (from miniple-challenge/): python count_benchmark_matches.py ITEMS.jsonl OUT.json [--row-groups 100]
"""
import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
import prepare_italian_data as P  # noqa: E402

PLACEHOLDER = re.compile(r"^(mention_\d+|person_\d+|url|user|hashtag)$")
TWEETS = {"evalita_sa", "evalita_hs", "multiblimp_ita"}
TRAIN_DOCS_USED = 2_610_377   # data_it_v2 documents_written (kaggle/runs/data_it_v2/metadata.json)


def split_at_placeholders(items):
    """Tweet items cut into the runs of real words between placeholders (variant B)."""
    out = []
    for item in items:
        if item["benchmark"] not in TWEETS:
            out.append(item)
            continue
        segment = []
        for word in item["text"].split() + ["url"]:
            if PLACEHOLDER.match(word):
                if segment:
                    out.append({**item, "text": " ".join(segment)})
                segment = []
            else:
                segment.append(word)
    return out


def documents(source, path, row_groups):
    pf = source.open(path)
    for g in row_groups:
        yield from P.row_group_documents(pf, g)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("items", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--row-groups", type=int, default=100, help="random train row groups per file")
    args = p.parse_args()
    raw = [json.loads(line) for line in args.items.read_text(encoding="utf-8").splitlines()]
    variants = {"A_as_collected": raw, "B_tweets_split_at_placeholders": split_at_placeholders(raw)}
    sets = {name: P.BenchmarkSet(items, 13) for name, items in variants.items()}
    lengths = {name: [len(i["text"].split()) for i in items] for name, items in variants.items()}

    source = P.HubSource(P.REVISION, Path("/nonexistent"), remote=True)
    rng = np.random.default_rng(1337)
    plan = {"heldout_source": [(P.TEST_FILE, list(range(source.open(P.TEST_FILE).metadata.num_row_groups)))],
            "train_sample": []}
    for path in P.TRAIN_FILES:
        n = source.open(path).metadata.num_row_groups
        plan["train_sample"].append((path, sorted(int(g) for g in rng.choice(n, args.row_groups, replace=False))))

    report = {"items_file_sha256": P.sha256_file(args.items), "revision": P.REVISION, "rule": "BenchmarkSet n=13",
              "plan": {k: [(f, len(g)) for f, g in v] for k, v in plan.items()},
              "train_row_groups": {f: g for f, g in plan["train_sample"]}, "splits": {}}
    examples = defaultdict(list)
    for split, files in plan.items():
        start = time.time()
        total = 0
        # per variant: list of matched-item-length sets per matching document
        doc_lengths = {name: [] for name in sets}
        per_benchmark = {name: Counter() for name in sets}
        per_item = {name: Counter() for name in sets}
        for path, groups in files:
            for doc in documents(source, path, groups):
                total += 1
                normalized = P.normalize_text(doc["text"])
                for name, bset in sets.items():
                    found = bset.matches(normalized)
                    if not found:
                        continue
                    doc_lengths[name].append(sorted({lengths[name][i] for i in found}))
                    for b in {variants[name][i]["benchmark"] for i in found}:
                        per_benchmark[name][b] += 1
                    for i in found:
                        per_item[name][i] += 1
                        if name == "A_as_collected" and len(examples[i]) < 2:
                            examples[i].append({"split": split, "id": doc["id"], "url": doc["url"]})
        result = {"documents": total, "seconds": round(time.time() - start)}
        for name in sets:
            rows = doc_lengths[name]
            threshold = {}
            for k in range(1, 14):   # whole-item check only for items of >= k words (13 = no short items)
                removed = sum(1 for ls in rows if max(ls) >= k)
                threshold[k] = {"documents": removed, "share": removed / total}
            top = [{"benchmark": variants[name][i]["benchmark"], "index": variants[name][i]["index"],
                    "words": lengths[name][i], "text": variants[name][i]["text"][:120], "documents": c}
                   for i, c in per_item[name].most_common(25)]
            result[name] = {"removed_documents": len(rows), "share": len(rows) / total,
                            "documents_per_benchmark": dict(per_benchmark[name]),
                            "matched_items": len(per_item[name]),
                            "removed_if_min_words": threshold, "top_items": top}
        report["splits"][split] = result
        print(split, json.dumps({k: (v if not isinstance(v, dict) else
                                     {m: v[m] for m in ("removed_documents", "share", "matched_items")})
                                 for k, v in result.items()}), flush=True)
    report["train_documents_used_by_data_it_v2"] = TRAIN_DOCS_USED
    report["examples_variant_A"] = {str(k): v for k, v in examples.items()}
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
