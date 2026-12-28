#!/usr/bin/env python3
"""Collect the texts of the Italian benchmarks, so the corpus can be cleaned of them (Track F).

The model must not see benchmark questions during training, or its scores would
be inflated. This script downloads the eleven fixed Italian benchmarks, at the
dataset revisions used by the course's lm_eval commit, and writes one line per
question: the question together with its correct answer. The file is then read
by ``prepare_italian_data.py --benchmark-texts``, which drops every document
that contains one of these texts.

The texts are normalized like the corpus (NFKC, lower case, words = ``\\w+``):
punctuation disappears and an apostrophe splits the words on its two sides.

One special case: MultiBLiMP. Its ``sen`` field comes from Universal Dependencies
treebanks, which split contracted forms ("di il fondo", "prender li"). Web text
never looks like that, so we check the original sentence instead, which the
dataset keeps in ``metadata["text"]`` ("del fondo", "prenderli").

Usage: python scripts/collect_benchmark_texts.py --out benchmark_texts.jsonl
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_italian_data import _WORD, normalize_text  # noqa: E402

# Only used for the summary printed at the end: how many questions are shorter
# than the 13-word sequences used by the filter, and how many are very short.
NGRAM = 13
VERY_SHORT = 5


def treebank_text(row: dict) -> str:
    """The original sentence of a MultiBLiMP item, as people actually wrote it.

    ``sen`` has the treebank's split forms ("di il fondo"); ``metadata`` keeps the sentence's
    ``# text`` line, with the words as written ("del fondo", "prenderli").
    """
    metadata = row["metadata"]
    # The dataset stores this field as the text of a Python dict, so we parse it safely.
    if isinstance(metadata, str):
        metadata = ast.literal_eval(metadata)
    text = metadata.get("text") if isinstance(metadata, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"MultiBLiMP item without the treebank text: {row.get('sen')!r}")
    return text


# --------------------------------------------------------------------------- #
# The benchmarks. Dataset revisions are the ones fixed by lm_eval at commit
# d6de81643928d653435c431bae19945d41d32520, so we check the same questions the
# evaluation uses. Each helper below returns [question, correct answer].
# --------------------------------------------------------------------------- #

def okapi_preprocess(text: str) -> str:
    """Copied exactly from lm_eval tasks/okapi, so HellaSwag and ARC texts match what lm_eval shows the model."""
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text


def _letter(row: dict, field: str, letters: str) -> str:
    """The answer letter stored in ``field`` (e.g. "B"); stops with an error if it is not one of ``letters``."""
    letter = str(row[field]).strip().upper()
    if letter not in letters:
        raise ValueError(f"unexpected answer {row[field]!r} in {field}")
    return letter


def _admission_test(row: dict) -> list[str]:
    return [row["Question"], row[_letter(row, "Correct", "ABCDE")]]


def _faq(row: dict) -> list[str]:
    return [row["question"], row[_letter(row, "correct_answer", "ABCD")]]


def _global_piqa(row: dict) -> list[str]:
    return [row["prompt"], row[f"solution{int(row['label'])}"]]


def _xcopa(row: dict) -> list[str]:
    return [row["premise"], row["choice1"] if int(row["label"]) == 0 else row["choice2"]]


def _hellaswag(row: dict) -> list[str]:
    context = okapi_preprocess(row["activity_label"] + ": " + row["ctx_a"] + " " + row["ctx_b"].capitalize())
    return [context, okapi_preprocess(row["endings"][int(row["label"])])]


def _arc(row: dict) -> list[str]:
    option = row[f"option_{_letter(row, 'answer', 'ABCDE').lower()}"]
    return [okapi_preprocess(row["instruction"]), okapi_preprocess(option)]


@dataclass(frozen=True)
class Spec:
    """Where to find one benchmark on the Hugging Face Hub, and how to read its question and answer."""
    name: str
    path: str
    config: str | None
    split: str
    revision: str
    fields: Callable[[dict], list[str]]
    id_field: str | None = None


SPECS = [
    Spec("evalita_te", "evalitahf/textual_entailment", None, "test",
         "0a8682cc9db5e906374d79cc218b92dac04d7567", lambda r: [r["text1"], r["text2"]], "id"),
    Spec("evalita_sa", "evalitahf/sentiment_analysis", None, "test",
         "857e8f37991fbad7166846fa650bd03190bc2437", lambda r: [r["text"]]),
    Spec("evalita_wic", "evalitahf/word_in_context", "default", "test",
         "405129892e8645000ed01e5f0fa8c463da272eb2", lambda r: [r["sentence1"], r["sentence2"]]),
    Spec("evalita_hs", "evalitahf/hatespeech_detection", None, "test_all",
         "59dd5c4518ef9c88ff9a04d1cca913f9214d9d1f", lambda r: [r["full_text"]]),
    Spec("evalita_at", "evalitahf/admission_test", None, "test",
         "5643f1e8957acc5cce096ff5ddae1fee1919641f", _admission_test),
    Spec("evalita_faq", "evalitahf/faq", None, "test_1",
         "c78458ff3e660c06db8175550183cbe3febc39ae", _faq),
    Spec("multiblimp_ita", "jumelet/multiblimp", "ita", "train",
         "de923efa8d2483d6b13364ee68e65308e990a991", lambda r: [treebank_text(r)]),
    Spec("global_piqa_ita", "mrlbenchmarks/global-piqa-nonparallel", "ita_latn", "test",
         "7394a871c9257746234b2f189bc585734862aa18", _global_piqa),
    Spec("xcopa_it", "cambridgeltl/xcopa", "it", "test",
         "042f78955ba48e6404616762fa6e05e839c3907a", _xcopa),
    Spec("hellaswag_it", "alexandrainst/m_hellaswag", "it", "val",
         "9d31dc982bd6285e081e3e3136332a38b9c1d7b7", _hellaswag),
    Spec("arc_challenge_it", "alexandrainst/m_arc", "it", "test",
         "69b0991ee606079105c4f9e271bcc1fef0014e03", _arc, "id"),
]


def item_words(spec: Spec, row: dict) -> list[str]:
    """The normalized words of one question plus its answer, exactly as the corpus filter will see them."""
    return _WORD.findall(normalize_text(" ".join(spec.fields(row))))


def collect(spec: Spec, rows) -> list[dict]:
    """One output record per benchmark row, with enough details to find the row again."""
    items = []
    for index, row in enumerate(rows):
        words = item_words(spec, row)
        items.append({"benchmark": spec.name, "dataset": spec.path, "config": spec.config, "split": spec.split,
                      "revision": spec.revision, "index": index,
                      "source_id": None if spec.id_field is None else str(row[spec.id_field]),
                      "words": len(words), "text": " ".join(words)})
    return items


def load_rows(spec: Spec):
    # Imported here so the rest of the file (and its tests) works without the datasets package.
    from datasets import load_dataset
    return load_dataset(spec.path, spec.config, split=spec.split, revision=spec.revision)


def summarize(items: list[dict]) -> dict:
    """Question lengths per benchmark, to see how many are too short for the 13-word rule."""
    summary = {}
    for name in dict.fromkeys(item["benchmark"] for item in items):
        lengths = [item["words"] for item in items if item["benchmark"] == name]
        summary[name] = {"items": len(lengths), "min_words": min(lengths), "median_words": statistics.median(lengths),
                         "max_words": max(lengths), f"under_{NGRAM}_words": sum(n < NGRAM for n in lengths),
                         f"under_{VERY_SHORT}_words": sum(n < VERY_SHORT for n in lengths),
                         "empty": sum(n == 0 for n in lengths)}
    return summary


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="Output JSON Lines file (must not exist)")
    p.add_argument("--samples", type=int, default=8, help="MultiBLiMP examples (treebank split vs original) to print")
    args = p.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"{args.out} exists; choose a new name")

    items: list[dict] = []
    samples: list[dict] = []
    multiblimp_differs = 0
    for spec in SPECS:
        rows = load_rows(spec)
        collected = collect(spec, rows)
        items.extend(collected)
        # For MultiBLiMP, count (and show a few) sentences where the original
        # text differs from the treebank's split version, as a sanity check.
        if spec.name == "multiblimp_ita":
            for row, item in zip(rows, collected):
                split = " ".join(_WORD.findall(normalize_text(row["sen"])))
                if split != item["text"]:
                    multiblimp_differs += 1
                    if len(samples) < args.samples:
                        samples.append({"sen": split, "original": item["text"]})
        print(f"{spec.name}: {len(collected):,} items", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    report = {"file": str(args.out), "sha256": sha256_file(args.out), "items": len(items),
              "per_benchmark": summarize(items),
              "multiblimp_original_differs_from_sen": multiblimp_differs,
              "multiblimp_samples": samples,
              "shortest_items": [{"benchmark": i["benchmark"], "index": i["index"], "text": i["text"]}
                                 for i in sorted(items, key=lambda i: i["words"])[:20]]}
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
