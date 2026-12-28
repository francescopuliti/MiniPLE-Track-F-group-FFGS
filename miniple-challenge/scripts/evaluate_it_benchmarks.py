"""Zero-shot Italian benchmarks for MiniPLE checkpoints (Track F), keeping one record per question.

It runs the fixed list of benchmarks from templates/PROPOSAL.md ("Italian benchmarks", decided on
7 December 2026) with the course's lm_eval version: the six Evalita-LLM multiple-choice tasks (six
prompts each), MultiBLiMP, Global PIQA (non-parallel), XCOPA, and the Okapi Italian translations of
HellaSwag and ARC-Challenge. The rules we fixed on 9 December 2026 ("Italian benchmark evaluator"):

- we reuse the model wrapper of scripts/evaluate.py as it is, so English and Italian are scored the same way;
- each dataset is loaded at a fixed revision. Before any scoring, the number of questions and a
  fingerprint of their content must match the values below, otherwise the script stops;
- we save a small record for every question: the right answer, the log-likelihood and length of
  each option, the model's choices, the per-question metrics, and lm_eval's hashes of the question and
  prompt. The text itself is kept only for MultiBLiMP, to show examples of errors;
- every metric is computed again from these records, with the task's own formula, and must give
  exactly lm_eval's number. So the records are a faithful copy of the evaluation;
- standard errors: the usual formula for accuracies, 1,000 bootstrap resamples (seed 1337) for F1.
  The chance level is the average score of random guessing (1,000 simulations, seed 1337).
  We do not average different benchmarks together;
- the main metric of each benchmark is fixed below. For Evalita-LLM the main number is the mean over
  the six prompts; the best single prompt is also shown, marked as optimistic.

Output, in a new folder that is never overwritten: summary.json and records.jsonl.gz.
`--fingerprints-only` just loads the datasets and prints their counts and fingerprints (no model needed).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gzip
import hashlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Evalita-LLM's task code imports the Hugging Face package called "evaluate". When we run
# `python scripts/...`, this folder comes first on sys.path, and Python would import our own
# scripts/evaluate.py instead. So we take this folder off the path.
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
SEED = 1337
RESAMPLES = 1000


@dataclass(frozen=True)
class Benchmark:
    """One benchmark of the fixed list, with the facts we check before scoring it."""
    name: str            # our name, as in scripts/collect_benchmark_texts.py
    tasks: tuple           # lm_eval task names (six prompts for Evalita-LLM)
    dataset: str
    revision: str
    questions: int
    main_metric: str       # fixed on 9 December 2026 (PROPOSAL, "Italian benchmark evaluator")
    kind: str              # "native" or "translated"


def _evalita(code, name, dataset, revision, questions, metric):
    """An Evalita-LLM benchmark: the same questions asked with six different prompts."""
    return Benchmark(name, tuple(f"evalita-mp_{code}_prompt-{p}" for p in range(1, 7)), dataset, revision,
                     questions, metric, "native")


BENCHMARKS = (
    _evalita("te", "evalita_te", "evalitahf/textual_entailment", "0a8682cc9db5e906374d79cc218b92dac04d7567", 400, "acc"),
    _evalita("sa", "evalita_sa", "evalitahf/sentiment_analysis", "857e8f37991fbad7166846fa650bd03190bc2437", 2000, "f1"),
    _evalita("wic", "evalita_wic", "evalitahf/word_in_context", "405129892e8645000ed01e5f0fa8c463da272eb2", 500, "f1"),
    _evalita("hs", "evalita_hs", "evalitahf/hatespeech_detection", "59dd5c4518ef9c88ff9a04d1cca913f9214d9d1f", 1763, "f1"),
    _evalita("at", "evalita_at", "evalitahf/admission_test", "5643f1e8957acc5cce096ff5ddae1fee1919641f", 500, "acc"),
    _evalita("faq", "evalita_faq", "evalitahf/faq", "c78458ff3e660c06db8175550183cbe3febc39ae", 401, "acc"),
    Benchmark("multiblimp_ita", ("multiblimp_ita",), "jumelet/multiblimp",
              "de923efa8d2483d6b13364ee68e65308e990a991", 2999, "acc", "native"),
    Benchmark("global_piqa_ita", ("global_piqa_nonparallel_cloze_ita_latn",), "mrlbenchmarks/global-piqa-nonparallel",
              "7394a871c9257746234b2f189bc585734862aa18", 100, "acc", "native"),
    Benchmark("xcopa_it", ("xcopa_it",), "cambridgeltl/xcopa",
              "042f78955ba48e6404616762fa6e05e839c3907a", 500, "acc", "translated"),
    Benchmark("hellaswag_it", ("hellaswag_it",), "alexandrainst/m_hellaswag",
              "9d31dc982bd6285e081e3e3136332a38b9c1d7b7", 9193, "acc_norm", "translated"),
    Benchmark("arc_challenge_it", ("arc_it",), "alexandrainst/m_arc",
              "69b0991ee606079105c4f9e271bcc1fef0014e03", 1169, "acc_norm", "translated"),
)
# The expected fingerprint (sha256) of the questions of each task, at the fixed revision; see
# content_fingerprint. Computed on 10 December 2026 with --fingerprints-only from a fresh download,
# and the download of 7 December gave the same values. Updated later that day, after bench_it_check_v2,
# when we started rounding decimals: only multiblimp_ita changed. All 41 values were checked in two
# environments: the Mac (Python 3.12, pandas 3.1.2) and a copy of Kaggle's (Python 3.13, the 79 packages
# at the versions in Kaggle's pip_freeze, pandas 2.3.3).
FINGERPRINTS: dict[str, str | None] = {
    "evalita-mp_te_prompt-1": "85cef298d1dd6468c226f5cd52897deec55c526c204ea139fccbb0c2422107b6",
    "evalita-mp_te_prompt-2": "85cef298d1dd6468c226f5cd52897deec55c526c204ea139fccbb0c2422107b6",
    "evalita-mp_te_prompt-3": "85cef298d1dd6468c226f5cd52897deec55c526c204ea139fccbb0c2422107b6",
    "evalita-mp_te_prompt-4": "85cef298d1dd6468c226f5cd52897deec55c526c204ea139fccbb0c2422107b6",
    "evalita-mp_te_prompt-5": "85cef298d1dd6468c226f5cd52897deec55c526c204ea139fccbb0c2422107b6",
    "evalita-mp_te_prompt-6": "85cef298d1dd6468c226f5cd52897deec55c526c204ea139fccbb0c2422107b6",
    "evalita-mp_sa_prompt-1": "2f86b35e87587119e30a561643d0a0aab54bb278badfe04c4993db650ba7159e",
    "evalita-mp_sa_prompt-2": "2f86b35e87587119e30a561643d0a0aab54bb278badfe04c4993db650ba7159e",
    "evalita-mp_sa_prompt-3": "2f86b35e87587119e30a561643d0a0aab54bb278badfe04c4993db650ba7159e",
    "evalita-mp_sa_prompt-4": "2f86b35e87587119e30a561643d0a0aab54bb278badfe04c4993db650ba7159e",
    "evalita-mp_sa_prompt-5": "2f86b35e87587119e30a561643d0a0aab54bb278badfe04c4993db650ba7159e",
    "evalita-mp_sa_prompt-6": "2f86b35e87587119e30a561643d0a0aab54bb278badfe04c4993db650ba7159e",
    "evalita-mp_wic_prompt-1": "4f25218b9ccdf22a634c2852a5ec08e43a8fe46313655c144b1e3e915e1532d9",
    "evalita-mp_wic_prompt-2": "4f25218b9ccdf22a634c2852a5ec08e43a8fe46313655c144b1e3e915e1532d9",
    "evalita-mp_wic_prompt-3": "4f25218b9ccdf22a634c2852a5ec08e43a8fe46313655c144b1e3e915e1532d9",
    "evalita-mp_wic_prompt-4": "4f25218b9ccdf22a634c2852a5ec08e43a8fe46313655c144b1e3e915e1532d9",
    "evalita-mp_wic_prompt-5": "4f25218b9ccdf22a634c2852a5ec08e43a8fe46313655c144b1e3e915e1532d9",
    "evalita-mp_wic_prompt-6": "4f25218b9ccdf22a634c2852a5ec08e43a8fe46313655c144b1e3e915e1532d9",
    "evalita-mp_hs_prompt-1": "f14221bf765c91e08ceef42c4b4039904fddc258b147292446aea2642bf9dc30",
    "evalita-mp_hs_prompt-2": "f14221bf765c91e08ceef42c4b4039904fddc258b147292446aea2642bf9dc30",
    "evalita-mp_hs_prompt-3": "f14221bf765c91e08ceef42c4b4039904fddc258b147292446aea2642bf9dc30",
    "evalita-mp_hs_prompt-4": "f14221bf765c91e08ceef42c4b4039904fddc258b147292446aea2642bf9dc30",
    "evalita-mp_hs_prompt-5": "f14221bf765c91e08ceef42c4b4039904fddc258b147292446aea2642bf9dc30",
    "evalita-mp_hs_prompt-6": "f14221bf765c91e08ceef42c4b4039904fddc258b147292446aea2642bf9dc30",
    "evalita-mp_at_prompt-1": "d5aae5b27745712f06aab22f0584cde9005745b3b120e6447e9d52825fdd8462",
    "evalita-mp_at_prompt-2": "d5aae5b27745712f06aab22f0584cde9005745b3b120e6447e9d52825fdd8462",
    "evalita-mp_at_prompt-3": "d5aae5b27745712f06aab22f0584cde9005745b3b120e6447e9d52825fdd8462",
    "evalita-mp_at_prompt-4": "d5aae5b27745712f06aab22f0584cde9005745b3b120e6447e9d52825fdd8462",
    "evalita-mp_at_prompt-5": "d5aae5b27745712f06aab22f0584cde9005745b3b120e6447e9d52825fdd8462",
    "evalita-mp_at_prompt-6": "d5aae5b27745712f06aab22f0584cde9005745b3b120e6447e9d52825fdd8462",
    "evalita-mp_faq_prompt-1": "02a66332a0c85c43b68c1e5922b6adaae51b0fc6f6ec3ca28daced593429edfe",
    "evalita-mp_faq_prompt-2": "02a66332a0c85c43b68c1e5922b6adaae51b0fc6f6ec3ca28daced593429edfe",
    "evalita-mp_faq_prompt-3": "02a66332a0c85c43b68c1e5922b6adaae51b0fc6f6ec3ca28daced593429edfe",
    "evalita-mp_faq_prompt-4": "02a66332a0c85c43b68c1e5922b6adaae51b0fc6f6ec3ca28daced593429edfe",
    "evalita-mp_faq_prompt-5": "02a66332a0c85c43b68c1e5922b6adaae51b0fc6f6ec3ca28daced593429edfe",
    "evalita-mp_faq_prompt-6": "02a66332a0c85c43b68c1e5922b6adaae51b0fc6f6ec3ca28daced593429edfe",
    "multiblimp_ita": "01f3f62d7919e6402d6b18f81822690eed3b568cf25fe947693ab2da27524253",
    "global_piqa_nonparallel_cloze_ita_latn": "9e45676340e98155a23124bb45f990b0781a62058beae43717d20f07c88a1370",
    "xcopa_it": "3c3878d72799a8fdd02afc21e08923b9c05e3f42e4a8a778422d1e79910d274e",
    "hellaswag_it": "3fa30b688608e9c8f8d8f239899f21422dd63b25e647ff4bcb550b7e080d708c",
    "arc_it": "b6286236ed2ece9e2b4c65190f22b3a77f70b605b49c26cd77002bedf2b6cb49",
}
# MultiBLiMP fields kept in the records, for the error examples.
MULTIBLIMP_FIELDS = ("sen", "wrong_sen", "phenomenon", "feature_vals", "distance", "has_attractors")
PER_QUESTION_METRICS = ("acc", "acc_norm", "acc_bytes", "f1")


def load_evaluate():
    """Load our scripts/evaluate.py from its path, under another name.

    lm_eval needs the unrelated Hugging Face "evaluate" package, so our file must not take that name.
    """
    spec = importlib.util.spec_from_file_location("miniple_evaluate", ROOT / "scripts/evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- #
# Datasets: pinned revision, count and fingerprint
# --------------------------------------------------------------------------- #

def task_configs(benchmarks, manager):
    """lm_eval's own task definitions, changed in one way only: the dataset revision is fixed."""
    from lm_eval.tasks._yaml_loader import load_yaml
    configs = []
    for bench in benchmarks:
        for name in bench.tasks:
            config = load_yaml(manager.task_index[name].yaml_path, resolve_func=True)
            config["dataset_kwargs"] = {**(config.get("dataset_kwargs") or {}), "revision": bench.revision}
            configs.append(config)
    return configs


def build_tasks(configs, manager):
    """Let lm_eval build the tasks from these definitions; stop if any task is missing."""
    from lm_eval.tasks import get_task_dict
    tasks = get_task_dict(configs, manager)
    missing = [c["task"] for c in configs if c["task"] not in tasks]
    if missing:
        raise ValueError(f"Tasks not built by the harness: {missing}")
    return {c["task"]: tasks[c["task"]] for c in configs}


FINGERPRINT_DIGITS = 12   # significant digits kept for decimal numbers in the fingerprint


def _rounded(value):
    """The same value, with every decimal number rounded to FINGERPRINT_DIGITS significant digits.

    Why: two pandas versions can read the same decimal text of a .tsv/.csv file into numbers that
    differ in the very last binary digit. We saw this in bench_it_check_v2 (pandas 2.3.3 on Kaggle
    vs 3.1.2 on the Mac, 16 values of the MultiBLiMP column `sample_weight`, which is not even used).
    Rounding hides that tiny difference, while any real change of content still changes the fingerprint."""
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(f"{float(value):.{FINGERPRINT_DIGITS}g}")
    return value


def content_fingerprint(docs):
    """A sha256 of all the questions, in order (each written as JSON with sorted keys, decimals rounded).

    If any question changes, or the order changes, the fingerprint changes too."""
    digest = hashlib.sha256()
    for doc in docs:
        digest.update(json.dumps(_rounded(doc), sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
                      + b"\n")
    return digest.hexdigest()


def check_datasets(benchmarks, tasks, fingerprints):
    """Compare the question count and fingerprint of every task with the expected values.

    Returns what was found; stops with a list of all problems if anything differs.
    """
    found, problems = {}, []
    for bench in benchmarks:
        for name in bench.tasks:
            docs = list(tasks[name].eval_docs)
            found[name] = {"questions": len(docs), "fingerprint": content_fingerprint(docs)}
            if len(docs) != bench.questions:
                problems.append(f"{name}: {len(docs)} questions, expected {bench.questions}")
            if fingerprints.get(name) is None:
                problems.append(f"{name}: fingerprint not pinned")
            elif found[name]["fingerprint"] != fingerprints[name]:
                problems.append(f"{name}: content differs from the pinned revision")
    if problems:
        raise ValueError("Dataset check failed:\n  " + "\n  ".join(problems))
    return found


# --------------------------------------------------------------------------- #
# Records and metrics
# --------------------------------------------------------------------------- #

def gold_index(target, choices):
    """The index of the right option, found the same way lm_eval does: the answer is either an index or the option's text."""
    if isinstance(target, str) and target in choices:
        return choices.index(target)
    if isinstance(target, (int, np.integer)) and not isinstance(target, bool) and 0 <= int(target) < len(choices):
        return int(target)
    raise ValueError(f"Gold answer {target!r} is not one of {len(choices)} options")


def make_record(task, bench, sample):
    """The saved record of one question, built from lm_eval's logged sample."""
    choices = list(task.doc_to_choice(sample["doc"]))
    lls = [float(r[0]) for r in sample["filtered_resps"]]
    if len(lls) != len(choices):
        raise ValueError(f"{task.config.task}: {len(lls)} scores for {len(choices)} options")
    gold = gold_index(sample["target"], choices)
    lengths = [len(c) for c in choices]
    byte_lengths = [len(c.encode("utf-8")) for c in choices]
    # The model's answer is the option with the highest log-likelihood: as is (acc),
    # divided by its length in characters (acc_norm), or in bytes (acc_bytes).
    pred = int(np.argmax(lls))
    pred_norm = int(np.argmax(np.array(lls) / np.array(lengths, dtype=float)))
    pred_byte = int(np.argmax(np.array(lls) / np.array(byte_lengths, dtype=float)))
    name = task.config.task
    record = {"task": name, "benchmark": bench.name,
              "prompt": int(name.rsplit("-", 1)[1]) if name.startswith("evalita-mp_") else None,
              "doc_id": int(sample["doc_id"]), "gold": gold, "loglik": lls, "length": lengths,
              "byte_length": byte_lengths, "pred": pred, "pred_norm": pred_norm, "pred_byte": pred_byte,
              "metrics": {m: _plain(sample[m]) for m in PER_QUESTION_METRICS if m in sample},
              "doc_hash": sample["doc_hash"], "prompt_hash": sample["prompt_hash"]}
    if bench.name == "multiblimp_ita":
        doc = sample["doc"]
        record["item"] = {k: doc[k] for k in MULTIBLIMP_FIELDS}
        record["item"]["sent_id"] = _sent_id(doc.get("metadata"))
    return record


def _plain(value):
    """A per-question metric as plain JSON: a number, or [gold, prediction] for F1."""
    if isinstance(value, (tuple, list)):
        return [int(v) for v in value]
    return float(value)


def _sent_id(metadata):
    """The treebank sentence id of a MultiBLiMP item, or None if the metadata cannot be read."""
    import ast
    try:
        return (ast.literal_eval(metadata) if isinstance(metadata, str) else metadata or {}).get("sent_id")
    except (ValueError, SyntaxError):
        return None


def per_question(records, metric):
    """The value of one metric for each question, computed again from the records as lm_eval defines it.

    For F1 the "value" is the pair (right answer, model answer); F1 is computed over all pairs later.
    """
    if metric == "acc":
        return [float(r["pred"] == r["gold"]) for r in records]
    if metric == "acc_norm":
        return [float(r["pred_norm"] == r["gold"]) for r in records]
    if metric == "acc_bytes":
        return [float(r["pred_byte"] == r["gold"]) for r in records]
    if metric == "f1":
        return [(r["gold"], r["pred"]) for r in records]
    raise ValueError(f"Unsupported metric {metric}")


def mean_stderr(values):
    """Standard error of a mean (for accuracies): sample standard deviation / sqrt(n)."""
    values = np.asarray(values, dtype=float)
    return float(values.std(ddof=1) / math.sqrt(values.size)) if values.size > 1 else float("nan")


def bootstrap_stderr(items, aggregate, resamples=RESAMPLES, seed=SEED):
    """Standard error by bootstrap: score many random resamples of the questions and take the spread.

    Used for F1, which is not a simple mean over questions, so the usual formula does not apply.
    """
    rng = np.random.default_rng(seed)
    n = len(items)
    scores = [aggregate([items[i] for i in rng.integers(0, n, n)]) for _ in range(resamples)]
    return float(np.std(scores, ddof=1))


def chance_level(records, metric, aggregate, simulations=RESAMPLES, seed=SEED):
    """The average score of someone who picks an option at random, on the same questions.

    This tells us what "no skill" looks like, which is not always 1/options (F1, for example).
    """
    rng = np.random.default_rng(seed)
    golds = [r["gold"] for r in records]
    options = [len(r["loglik"]) for r in records]
    scores = []
    for _ in range(simulations):
        guesses = [int(rng.integers(0, k)) for k in options]
        if metric == "f1":
            scores.append(aggregate(list(zip(golds, guesses))))
        else:
            scores.append(float(np.mean([g == p for g, p in zip(golds, guesses)])))
    return float(np.mean(scores))


def task_metrics(task, records, harness_results):
    """Every metric of one task: its value (computed again, must equal lm_eval's), standard error and chance level."""
    aggregations = task.aggregation()
    out = {}
    for metric in [m for m in PER_QUESTION_METRICS if m in aggregations]:
        items = per_question(records, metric)
        # Two checks: our per-question values equal lm_eval's, and so does the final score.
        logged = [tuple(x) if isinstance(x, list) else x for x in (r["metrics"][metric] for r in records)]
        if logged != items:
            raise ValueError(f"{task.config.task}: per-question {metric} differs from the harness")
        value = float(aggregations[metric](items))
        official = harness_results.get(f"{metric},none")
        if official is None or not math.isclose(value, float(official), rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"{task.config.task}: {metric} {value} differs from the harness value {official}")
        stderr = bootstrap_stderr(items, aggregations[metric]) if metric == "f1" else mean_stderr(items)
        out[metric] = {"value": value, "stderr": stderr, "chance": chance_level(records, metric, aggregations[metric])}
    return out


def evalita_summary(bench, tasks, records_by_task, metrics_by_task):
    """The Evalita-LLM main number: the mean over the six prompts, its standard error, and the best prompt.

    The six prompts ask the same questions, so their scores are not independent. The standard error
    therefore resamples the questions once and rescores all six prompts on that same resample.
    """
    metric = bench.main_metric
    values = {name: metrics_by_task[name][metric]["value"] for name in bench.tasks}
    best = max(values, key=values.get)
    # The joint resample only makes sense if all six prompts list the same questions in the same order.
    aligned = all([r["doc_hash"] for r in records_by_task[name]] == [r["doc_hash"] for r in records_by_task[bench.tasks[0]]]
                  for name in bench.tasks)
    stderr = None
    if aligned:
        rng = np.random.default_rng(SEED)
        n = len(records_by_task[bench.tasks[0]])
        per_task = {name: per_question(records_by_task[name], metric) for name in bench.tasks}
        aggregate = {name: tasks[name].aggregation()[metric] for name in bench.tasks}
        scores = []
        for _ in range(RESAMPLES):
            index = rng.integers(0, n, n)
            scores.append(np.mean([aggregate[name]([per_task[name][i] for i in index]) for name in bench.tasks]))
        stderr = float(np.std(scores, ddof=1))
    return {"metric": metric, "mean_over_prompts": float(np.mean(list(values.values()))),
            "mean_stderr": stderr, "questions_aligned_across_prompts": aligned,
            "chance": float(np.mean([metrics_by_task[n][metric]["chance"] for n in bench.tasks])),
            "best_prompt": best, "best_prompt_value": values[best],
            "best_prompt_note": "optimistic: chosen on the test data itself", "per_prompt": values}


def summarize(benchmarks, tasks, records_by_task, results):
    """The "benchmarks" part of summary.json: every metric of every task, and the main number of each benchmark."""
    metrics_by_task = {name: task_metrics(tasks[name], records_by_task[name], results[name])
                       for bench in benchmarks for name in bench.tasks}
    summary = {}
    for bench in benchmarks:
        entry = {"kind": bench.kind, "dataset": bench.dataset, "revision": bench.revision,
                 "main_metric": bench.main_metric,
                 "questions_scored": len(records_by_task[bench.tasks[0]]),
                 "tasks": {name: metrics_by_task[name] for name in bench.tasks}}
        if len(bench.tasks) > 1:
            entry["main"] = evalita_summary(bench, tasks, records_by_task, metrics_by_task)
        else:
            main = metrics_by_task[bench.tasks[0]][bench.main_metric]
            entry["main"] = {"metric": bench.main_metric, **main}
        summary[bench.name] = entry
    return summary


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #

def lm_eval_version():
    """The installed lm_eval version and, if it was installed from git, its commit."""
    dist = importlib.metadata.distribution("lm_eval")
    try:
        commit = json.loads(dist.read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id")
    except json.JSONDecodeError:
        commit = None
    return {"version": dist.version, "commit": commit}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def selected(names):
    """The benchmarks asked for with --benchmarks, in the fixed order; all of them by default."""
    if not names:
        return BENCHMARKS
    unknown = set(names) - {b.name for b in BENCHMARKS}
    if unknown:
        raise SystemExit(f"Unknown benchmarks: {sorted(unknown)}")
    return tuple(b for b in BENCHMARKS if b.name in names)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "baselines/validation",
                        help="Directory with the frozen tokenizer (tokenizer.json)")
    parser.add_argument("--out-dir", type=Path, help="New directory for summary.json and records.jsonl.gz")
    parser.add_argument("--benchmarks", nargs="+", help="Subset of benchmarks (default: the whole fixed list)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, help="Quick check only: first N questions per task; never reported")
    parser.add_argument("--attn", choices=["auto", "flash", "sdpa"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--fingerprints-only", action="store_true",
                        help="Load the datasets and print question counts and fingerprints; no model needed")
    args = parser.parse_args(argv)
    benchmarks = selected(args.benchmarks)

    from lm_eval.tasks import TaskManager
    manager = TaskManager()
    if args.fingerprints_only:
        tasks = build_tasks(task_configs(benchmarks, manager), manager)
        found = {}
        for bench in benchmarks:
            for name in bench.tasks:
                docs = list(tasks[name].eval_docs)
                found[name] = {"questions": len(docs), "expected_questions": bench.questions,
                               "fingerprint": content_fingerprint(docs)}
        print(json.dumps(found, indent=2))
        return found

    if args.checkpoint is None or args.out_dir is None:
        parser.error("--checkpoint and --out-dir are required (or use --fingerprints-only)")
    if args.out_dir.exists():
        parser.error(f"{args.out_dir} exists: results are never overwritten")
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive")
    E = load_evaluate()
    import torch
    try:
        E.choose_precision(torch.device("cuda:0" if torch.cuda.is_available() else "cpu"), args.attn, args.dtype)
    except ValueError as error:
        parser.error(str(error))

    # Datasets first: nothing is scored unless every task has exactly the expected questions.
    tasks = build_tasks(task_configs(benchmarks, manager), manager)
    dataset_check = check_datasets(benchmarks, tasks, FINGERPRINTS)

    from lm_eval import simple_evaluate
    torch.set_float32_matmul_precision("high")
    started = time.time()
    model = E.MiniPLEHarness(args.checkpoint, args.data_dir, args.batch_size, args.attn, args.dtype)
    result = simple_evaluate(model=model, tasks=list(tasks.values()), task_manager=manager, num_fewshot=0,
                             batch_size=args.batch_size, limit=args.limit, log_samples=True, bootstrap_iters=0,
                             random_seed=0, numpy_random_seed=1234, torch_random_seed=1234,
                             fewshot_random_seed=1234)
    seconds = round(time.time() - started, 1)
    # Records are sorted by question id, so every run (and every model) lists the questions in the same order.
    bench_of = {name: b for b in benchmarks for name in b.tasks}
    records_by_task = {name: [make_record(tasks[name], bench_of[name], s)
                              for s in sorted(result["samples"][name], key=lambda s: s["doc_id"])]
                       for name in tasks}
    report = {
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint), "step": model.step,
        "zero_shot": True, "limit": args.limit,
        "status": "quick check only (--limit): never reported" if args.limit else "complete",
        "lm_eval": lm_eval_version(), "dataset_check": dataset_check,
        "truncated_requests": model.truncated, "seconds": seconds,
        "environment": {"device": str(model.device),
                        "gpu_name": torch.cuda.get_device_name(model.device) if model.device.type == "cuda" else None,
                        "attention_backend": model.attn_backend, "dtype": str(model.autocast_dtype or torch.float32),
                        "batch_size": args.batch_size, "torch_version": torch.__version__},
        "rules": {"standard_error": f"closed form for accuracies; {RESAMPLES} bootstrap resamples (seed {SEED}) "
                                    "for F1 and for the Evalita-LLM mean over prompts",
                  "chance": f"uniform random guessing, {RESAMPLES} simulations (seed {SEED})",
                  "main_metric": "fixed on 9 December 2026 (PROPOSAL, Italian benchmark evaluator)"},
        "benchmarks": summarize(benchmarks, tasks, records_by_task, result["results"]),
    }
    args.out_dir.mkdir(parents=True)
    # mtime=0: no timestamp inside the gzip file, so the same records always give the same sha256.
    with gzip.GzipFile(args.out_dir / "records.jsonl.gz", "wb", mtime=0) as f:
        for name in tasks:
            for record in records_by_task[name]:
                f.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
    report["records_sha256"] = sha256_file(args.out_dir / "records.jsonl.gz")
    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({b: report["benchmarks"][b]["main"] for b in report["benchmarks"]}, indent=2))
    return report


if __name__ == "__main__":
    main()
