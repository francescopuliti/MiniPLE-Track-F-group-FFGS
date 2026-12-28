"""Checks for analysis/benchmark_stats.py: the formulas on small cases worked out by hand, then the real records.

    python -m unittest analysis/test_benchmark_stats.py      (from the repository root)
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_stats as S  # noqa: E402


class McNemar(unittest.TestCase):
    def test_no_disagreement_means_no_evidence(self):
        self.assertEqual(S.mcnemar_exact(0, 0), 1.0)
        self.assertEqual(S.mcnemar_exact(3, 3), 1.0)   # capped at 1

    def test_small_case_by_hand(self):
        # 5 disagreements, all on one side: 2 * (1/2)^5
        self.assertAlmostEqual(S.mcnemar_exact(5, 0), 0.0625)

    def test_symmetric_and_matches_the_presentation(self):
        # Global PIQA, B against 50B: 26 against 9, p = 0.006 in the slides of 21 December
        expected = 2 * sum(math.comb(35, i) for i in range(10)) / 2 ** 35
        self.assertAlmostEqual(S.mcnemar_exact(26, 9), expected)
        self.assertEqual(S.mcnemar_exact(26, 9), S.mcnemar_exact(9, 26))
        self.assertEqual(round(S.mcnemar_exact(26, 9), 3), 0.006)


class F1(unittest.TestCase):
    def test_binary(self):
        # one right "yes", one missed "yes", one false "yes": 2*1 / (2*1 + 2)
        self.assertAlmostEqual(S.f1_binary(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0])), 0.5)
        self.assertEqual(S.f1_binary(np.array([0, 0]), np.array([0, 0])), 0.0)

    def test_sentiment_perfect(self):
        labels = np.array([0, 1, 2, 3])
        self.assertAlmostEqual(S.f1_sentiment(labels, labels), 1.0)

    def test_sentiment_always_positive(self):
        # worked out by hand: "has positive" half = (0 + 0.4) / 2, "has negative" half = (6/7 + 0) / 2
        gold, pred = np.array([0, 1, 2, 2]), np.array([0, 0, 0, 0])
        self.assertAlmostEqual(S.f1_sentiment(gold, pred), (0.2 + 3 / 7) / 2)

    def test_sentiment_single_value_quirk(self):
        # only one value occurs: the original counts the missing second value as 0
        neutral = np.array([2, 2, 2])
        self.assertAlmostEqual(S.f1_sentiment(neutral, neutral), 0.5)


class Holm(unittest.TestCase):
    def test_known_case(self):
        self.assertEqual([round(p, 10) for p in S.holm([0.01, 0.04, 0.03])], [0.03, 0.06, 0.06])

    def test_never_above_one(self):
        self.assertEqual(S.holm([0.6, 0.9]), [1.0, 1.0])


class Bootstrap(unittest.TestCase):
    def test_same_model_gives_no_difference(self):
        rng = np.random.default_rng(0)
        gold = rng.integers(0, 2, 200)
        arrays = {"t": (gold, rng.integers(0, 2, 200), [])}
        diff, se, low, high, p = S.paired_bootstrap("evalita_te", "acc", arrays, arrays, resamples=50)
        self.assertEqual((diff, se, low, high, p), (0.0, 0.0, 0.0, 0.0, 1.0))

    def test_clear_difference_is_found(self):
        gold = np.ones(300, dtype=int)
        good = {"t": (gold, np.ones(300, dtype=int), [])}
        bad = {"t": (gold, np.zeros(300, dtype=int), [])}
        diff, _, low, high, p = S.paired_bootstrap("evalita_te", "acc", good, bad, resamples=50)
        self.assertEqual(diff, 1.0)
        self.assertLess(p, 0.05)
        self.assertLessEqual(low, diff)
        self.assertLessEqual(diff, high)


class RealRecords(unittest.TestCase):
    """The saved records of the five models (vast/records), as the report uses them."""

    @classmethod
    def setUpClass(cls):
        cls.models = {name: S.load_model(name) for name in S.MODELS}

    def test_every_score_equals_the_evaluator(self):
        # 41 tasks (6 x 6 Evalita prompts + 5 single benchmarks) for each of the 5 models
        self.assertEqual(S.check_against_summary(self.models), 41 * 5)

    def test_global_piqa_as_in_the_presentation(self):
        rows = {r["benchmark"]: r for r in S.compare(self.models, "50B", "B")}
        piqa = rows["global_piqa_ita"]
        self.assertEqual((piqa["only_first_right"], piqa["only_second_right"]), (9, 26))
        rows = {r["benchmark"]: r for r in S.compare(self.models, "50B", "A")}
        piqa = rows["global_piqa_ita"]
        self.assertEqual((piqa["only_first_right"], piqa["only_second_right"]), (12, 25))
        self.assertEqual(round(piqa["p"], 3), 0.047)

    def test_multiblimp_examples_follow_the_rule(self):
        counts, examples = S.multiblimp(self.models)
        self.assertEqual(sum(row["pairs"] for row in counts), 2999)
        # two pairs per phenomenon, or fewer when B makes fewer errors (SV-G: 12 pairs, B gets 1 wrong)
        self.assertEqual(len(examples), sum(min(2, row["B_errors"]) for row in counts))
        self.assertTrue(all(e["right_or_wrong"]["B"] == "wrong" for e in examples))
        self.assertEqual(examples, S.multiblimp(self.models)[1])     # the draw is reproducible


if __name__ == "__main__":
    unittest.main()
