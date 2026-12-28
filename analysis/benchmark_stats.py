"""Statistics on the saved benchmark answers, for the report. No GPU and no model are needed.

The evaluations of the RTX 3090 sessions saved one record per question for the Italian benchmarks
(vast/records/*/evals/<model>/it_bench/records.jsonl.gz). Because every model answered exactly the same
questions, two models can be compared question by question, which is more precise than comparing two
totals. This script does three things:

1. Paired differences between models on the 11 Italian benchmarks.
   - Benchmarks with one prompt (MultiBLiMP, Global PIQA, XCOPA, HellaSwag-it, ARC-it): exact McNemar test.
     Only the questions where the two models disagree count: "A right, B wrong" against "A wrong, B right".
   - Evalita-LLM (main value = mean over its six prompts): paired bootstrap. We draw the same random set of
     questions for both models 1,000 times (seed 1337, as in scripts/evaluate_it_benchmarks.py) and look at
     how the difference moves.
   The English benchmarks only saved their totals, so for them we give the difference with the two standard
   errors combined. That is an approximation and is labelled as such.
2. The Evalita sentiment failure case: how often each model picks each answer, against the true answers.
3. MultiBLiMP errors, with the rule fixed on 7 December 2026 (templates/PROPOSAL.md): errors per phenomenon
   for 50B, A and B (C1 and C2 added, labelled as an addition), and two random pairs per phenomenon
   (seed 1337) among the ones B gets wrong.

Before any comparison the script recomputes every benchmark score from the records and stops if one differs
from the value the evaluator saved in summary.json. So the formulas used here are the evaluator's.

    python analysis/benchmark_stats.py        # writes analysis/stats/ and prints a short summary
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REC_DEC = ROOT / "vast" / "records" / "rtx3090_20261211"   # 50B, A, B (11-12 December)
REC_ABL = ROOT / "vast" / "records" / "rtx3090_20261221"   # C1, C2 (21-22 December)
OUT = ROOT / "analysis" / "stats"

MODELS = {"50B": REC_DEC, "A": REC_DEC, "B": REC_DEC, "C1": REC_ABL, "C2": REC_ABL}
MAIN_COMPARISONS = [("50B", "A"), ("50B", "B"), ("A", "B")]
ABLATION_COMPARISONS = [("A", "C1"), ("C1", "B"), ("C1", "C2"), ("B", "C2")]
SEED = 1337
RESAMPLES = 1000

# The four English benchmarks and the metric the course reports for each.
ENGLISH = [("hellaswag", "acc_norm"), ("piqa", "acc"), ("arc_easy", "acc"), ("arc_challenge", "acc_norm")]

# Evalita sentiment: the four answer options, in the order the task uses (lm_eval evalita_llm/metrics.py).
SA_LABELS = ["positive", "negative", "neutral", "mixed"]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_model(name):
    """Records grouped by lm_eval task (sorted by question id) and the evaluator's summary.json."""
    folder = MODELS[name] / "evals" / name / "it_bench"
    tasks = {}
    with gzip.open(folder / "records.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            tasks.setdefault(r["task"], []).append(r)
    for records in tasks.values():
        records.sort(key=lambda r: r["doc_id"])
    summary = json.loads((folder / "summary.json").read_text())
    return {"tasks": tasks, "summary": summary["benchmarks"],
            "inputs": {str(p.relative_to(ROOT)): sha256(p) for p in (folder / "records.jsonl.gz", folder / "summary.json")}}


# --------------------------------------------------------------------------- #
# Scores, written exactly like the evaluator's (lm_eval at the course's pinned commit)
# --------------------------------------------------------------------------- #

def f1_of_label(gold, pred, label):
    tp = np.sum((gold == label) & (pred == label))
    wrong = np.sum((gold != label) & (pred == label)) + np.sum((gold == label) & (pred != label))
    return 2 * tp / (2 * tp + wrong) if 2 * tp + wrong > 0 else 0.0


def f1_binary(gold, pred):
    """lm_eval's "f1" aggregation (sklearn f1_score, positive label 1): used by Evalita WiC and HS."""
    return float(f1_of_label(gold, pred, 1))


def f1_sentiment(gold, pred):
    """lm_eval's Evalita sentiment F1 (_aggreg_sa).

    Each answer becomes two yes/no labels, "has positive" and "has negative" (mixed = both, neutral = none).
    For each of the two, the F1 of every label value that occurs is computed, and the first two are averaged;
    if only one value occurs the second counts as 0, as in the original. The final score is the mean of the two.
    """
    positive = {0: 1, 1: 0, 2: 0, 3: 1}
    negative = {0: 0, 1: 1, 2: 0, 3: 1}
    halves = []
    for mapping in (positive, negative):
        g = np.vectorize(mapping.get)(gold)
        p = np.vectorize(mapping.get)(pred)
        present = sorted(set(g.tolist()) | set(p.tolist()))
        per_value = [f1_of_label(g, p, v) for v in present]
        halves.append((per_value[0] + (per_value[1] if len(per_value) > 1 else 0.0)) / 2)
    return float(sum(halves) / 2)


def task_arrays(records, metric):
    """What one task needs to be scored: per-question correctness, or the gold/predicted answers for F1."""
    gold = np.array([r["gold"] for r in records])
    pred_key = "pred_norm" if metric == "acc_norm" else "pred"
    pred = np.array([r[pred_key] for r in records])
    return gold, pred


def score_task(benchmark, metric, gold, pred):
    if metric == "f1":
        return f1_sentiment(gold, pred) if benchmark == "evalita_sa" else f1_binary(gold, pred)
    return float(np.mean(gold == pred))


def benchmark_arrays(model, benchmark):
    """For every task (prompt) of a benchmark: gold and predicted answers, plus the question hashes."""
    entry = model["summary"][benchmark]
    metric = entry["main_metric"]
    out = {}
    for task in entry["tasks"]:
        records = model["tasks"][task]
        gold, pred = task_arrays(records, metric)
        out[task] = (gold, pred, [r["doc_hash"] for r in records])
    return metric, out


def benchmark_score(benchmark, metric, arrays, index=None):
    """Main value of a benchmark: the task's own score, or the mean over the six Evalita prompts."""
    values = []
    for gold, pred, _ in arrays.values():
        if index is not None:
            gold, pred = gold[index], pred[index]
        values.append(score_task(benchmark, metric, gold, pred))
    return float(np.mean(values))


def check_against_summary(models):
    """Recompute every task score and every main value; stop if one differs from summary.json."""
    checked = 0
    for name, model in models.items():
        for benchmark, entry in model["summary"].items():
            metric, arrays = benchmark_arrays(model, benchmark)
            for task, (gold, pred, _) in arrays.items():
                ours = score_task(benchmark, metric, gold, pred)
                saved = entry["tasks"][task][metric]["value"]
                if not math.isclose(ours, saved, rel_tol=0, abs_tol=1e-9):
                    raise SystemExit(f"{name} {task}: recomputed {metric} {ours} differs from summary.json {saved}")
                checked += 1
            main = entry["main"].get("mean_over_prompts", entry["main"].get("value"))
            if not math.isclose(benchmark_score(benchmark, metric, arrays), main, rel_tol=0, abs_tol=1e-9):
                raise SystemExit(f"{name} {benchmark}: recomputed main value differs from summary.json")
    return checked


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #

def mcnemar_exact(only_first, only_second):
    """Two-sided exact McNemar test: under "no difference" each disagreement is a fair coin flip."""
    n = only_first + only_second
    if n == 0:
        return 1.0
    k = min(only_first, only_second)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap(benchmark, metric, first, second, resamples=RESAMPLES, seed=SEED):
    """Difference first - second, with the same resampled questions for both models.

    Returns the observed difference, the bootstrap standard error, a 95% percentile interval and a two-sided
    p-value (twice the share of resamples on the other side of zero, at most 1). With 1,000 resamples a
    p-value of 0 means p < 0.002, not p = 0.
    """
    n = len(next(iter(first.values()))[0])
    observed = benchmark_score(benchmark, metric, first) - benchmark_score(benchmark, metric, second)
    rng = np.random.default_rng(seed)
    diffs = np.empty(resamples)
    for i in range(resamples):
        index = rng.integers(0, n, n)
        diffs[i] = benchmark_score(benchmark, metric, first, index) - benchmark_score(benchmark, metric, second, index)
    low, high = np.percentile(diffs, [2.5, 97.5])
    p = min(1.0, 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    return observed, float(np.std(diffs, ddof=1)), float(low), float(high), float(p)


def holm(pvalues):
    """Holm's correction for testing several benchmarks at once (keeps the overall false-alarm rate at 5%)."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def compare(models, first, second):
    """All 11 Italian benchmarks for one pair of models."""
    rows = []
    for benchmark, entry in models[first]["summary"].items():
        metric, a = benchmark_arrays(models[first], benchmark)
        _, b = benchmark_arrays(models[second], benchmark)
        for task in a:
            if a[task][2] != b[task][2]:
                raise SystemExit(f"{first} and {second} did not answer the same questions in {task}")
        row = {"comparison": f"{first} vs {second}", "benchmark": benchmark, "kind": entry["kind"], "metric": metric,
               "questions": len(next(iter(a.values()))[0]),
               "first": benchmark_score(benchmark, metric, a),
               "second": benchmark_score(benchmark, metric, b)}
        row["difference"] = row["first"] - row["second"]
        if len(a) == 1:   # one prompt: McNemar on right/wrong per question
            (task,) = a
            right_a = a[task][0] == a[task][1]
            right_b = b[task][0] == b[task][1]
            only_a, only_b = int(np.sum(right_a & ~right_b)), int(np.sum(~right_a & right_b))
            row.update(test="McNemar exact", only_first_right=only_a, only_second_right=only_b,
                       p=mcnemar_exact(only_a, only_b), bootstrap_se="", ci_low="", ci_high="")
        else:             # six Evalita prompts: paired bootstrap of the mean over prompts
            _, se, low, high, p = paired_bootstrap(benchmark, metric, a, b)
            row.update(test=f"paired bootstrap ({RESAMPLES}, seed {SEED})", only_first_right="",
                       only_second_right="", p=p, bootstrap_se=se, ci_low=low, ci_high=high)
        rows.append(row)
    for row, adjusted in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = adjusted
    return rows


def english_differences(pairs):
    """English benchmarks: only totals were saved, so the two standard errors are combined (approximation)."""
    rows = []
    for first, second in pairs:
        results = {}
        for name in (first, second):
            path = MODELS[name] / "evals" / name / "en_bench.json"
            results[name] = json.loads(path.read_text())["results"]
        for task, metric in ENGLISH:
            va, sa = results[first][task][f"{metric},none"], results[first][task][f"{metric}_stderr,none"]
            vb, sb = results[second][task][f"{metric},none"], results[second][task][f"{metric}_stderr,none"]
            z = (va - vb) / math.hypot(sa, sb)
            rows.append({"comparison": f"{first} vs {second}", "benchmark": task, "metric": metric,
                         "first": va, "second": vb, "difference": va - vb, "combined_se": math.hypot(sa, sb),
                         "z": z, "p_approx": math.erfc(abs(z) / math.sqrt(2)),
                         "note": "unpaired approximation: per-question answers were not saved"})
    return rows


# --------------------------------------------------------------------------- #
# Failure case and error examples
# --------------------------------------------------------------------------- #

def sentiment_answers(models):
    """Share of each answer per model and prompt, next to the share of each true answer."""
    rows = []
    gold = np.array([r["gold"] for r in models["50B"]["tasks"]["evalita-mp_sa_prompt-1"]])
    rows.append({"model": "true answers", "prompt": "", **{l: float(np.mean(gold == i)) for i, l in enumerate(SA_LABELS)}})
    for name, model in models.items():
        for prompt in range(1, 7):
            pred = np.array([r["pred"] for r in model["tasks"][f"evalita-mp_sa_prompt-{prompt}"]])
            rows.append({"model": name, "prompt": prompt, **{l: float(np.mean(pred == i)) for i, l in enumerate(SA_LABELS)}})
    return rows


def multiblimp(models):
    """Errors per phenomenon (rule of 7 December) and two random pairs per phenomenon among B's errors."""
    records = {name: model["tasks"]["multiblimp_ita"] for name, model in models.items()}
    for name, rs in records.items():   # below, a question is looked up by its position, so check the order
        if [r["doc_id"] for r in rs] != list(range(len(rs))):
            raise SystemExit(f"{name}: MultiBLiMP question ids are not 0, 1, 2, ...")
    phenomena = sorted({r["item"]["phenomenon"] for r in records["B"]})
    counts = []
    for phenomenon in phenomena:
        row = {"phenomenon": phenomenon}
        for name, rs in records.items():
            items = [r for r in rs if r["item"]["phenomenon"] == phenomenon]
            row["pairs"] = len(items)
            row[f"{name}_errors"] = sum(r["pred"] != r["gold"] for r in items)
        counts.append(row)
    rng = np.random.default_rng(SEED)
    examples = []
    for phenomenon in phenomena:   # one generator, phenomena in alphabetical order: the draw is reproducible
        wrong = [r for r in records["B"] if r["item"]["phenomenon"] == phenomenon and r["pred"] != r["gold"]]
        for i in sorted(rng.choice(len(wrong), size=min(2, len(wrong)), replace=False).tolist()):
            r = wrong[i]
            examples.append({"phenomenon": phenomenon, "doc_id": r["doc_id"], "sent_id": r["item"]["sent_id"],
                             "grammatical": r["item"]["sen"], "ungrammatical": r["item"]["wrong_sen"],
                             "change": r["item"]["feature_vals"],
                             "right_or_wrong": {name: ("right" if records[name][r["doc_id"]]["pred"]
                                                       == records[name][r["doc_id"]]["gold"] else "wrong")
                                                for name in records}})
    return counts, examples


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #

def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)

    models = {name: load_model(name) for name in MODELS}
    checked = check_against_summary(models)
    print(f"Scores recomputed from the records: {checked} task scores equal summary.json.")

    italian = [row for pair in MAIN_COMPARISONS + ABLATION_COMPARISONS for row in compare(models, *pair)]
    english = english_differences(MAIN_COMPARISONS + ABLATION_COMPARISONS)
    sentiment = sentiment_answers(models)
    counts, examples = multiblimp(models)

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "italian_paired_tests.csv", italian)
    write_csv(args.out / "english_differences.csv", english)
    write_csv(args.out / "evalita_sa_answers.csv", sentiment)
    write_csv(args.out / "multiblimp_errors.csv", counts)
    (args.out / "multiblimp_examples.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False) + "\n")
    inputs = {k: v for model in models.values() for k, v in model["inputs"].items()}
    (args.out / "run_info.json").write_text(json.dumps(
        {"script": "analysis/benchmark_stats.py", "seed": SEED, "bootstrap_resamples": RESAMPLES,
         "main_comparisons": MAIN_COMPARISONS, "ablation_comparisons": ABLATION_COMPARISONS,
         "task_scores_checked_against_summary": checked, "inputs_sha256": inputs}, indent=2) + "\n")

    print("\nItalian benchmarks, paired tests (difference = first - second; * = p < 0.05, ** = after Holm):")
    for row in italian:
        mark = "**" if row["p_holm"] < 0.05 else "*" if row["p"] < 0.05 else ""
        # A bootstrap p of 0 only means that none of the 1,000 resamples crossed zero: p < 2/1000.
        p = "p<0.002" if row["p"] == 0 else f"p={row['p']:.4f}"
        print(f"  {row['comparison']:11s} {row['benchmark']:17s} {row['difference']:+.4f}  {p} {mark}")
    print(f"\nWritten to {args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out}/")


if __name__ == "__main__":
    main()
