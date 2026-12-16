"""Unit tests for the scoring rules.  Run:  python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from paperbench.io import normalize_corpus_id  # noqa: E402
from paperbench.scoring import (  # noqa: E402
    harmonic_mean, recall_at_k, score_exact_query, score_litsearch, score_paperfinding)


class TestExact(unittest.TestCase):
    def test_perfect_single(self):
        s = score_exact_query(["1"], ["1"], 1)
        self.assertEqual(s["score"], 1.0)

    def test_right_paper_plus_one_wrong(self):
        # precision 1/2, recall 1/1 -> F1 = 2/3
        s = score_exact_query(["1", "2"], ["1"], 1)
        self.assertAlmostEqual(s["score"], 2 / 3)

    def test_miss_scores_zero(self):
        self.assertEqual(score_exact_query(["2", "3"], ["1"], 1)["score"], 0.0)

    def test_empty_scores_zero(self):
        self.assertEqual(score_exact_query([], ["1"], 1)["score"], 0.0)

    def test_duplicates_counted_once(self):
        s = score_exact_query(["1", "1", "2"], ["1"], 1)
        self.assertEqual(s["n_returned"], 2)
        self.assertAlmostEqual(s["precision"], 0.5)

    def test_metadata_partial(self):
        # 2 of 4 gold found among 4 returned -> P=0.5, R=0.5, F1=0.5
        s = score_exact_query(["1", "2", "8", "9"], ["1", "2", "3", "4"], 4)
        self.assertAlmostEqual(s["score"], 0.5)

    def test_only_first_250_count(self):
        results = [str(i) for i in range(1000, 1250)] + ["1"]
        self.assertEqual(score_exact_query(results, ["1"], 1)["score"], 0.0)

    def test_normalizer_overrides_gold_size(self):
        s = score_exact_query(["1"], ["1"], 2)
        self.assertAlmostEqual(s["recall"], 0.5)

    def test_harmonic_mean_zero(self):
        self.assertEqual(harmonic_mean([0.0, 1.0]), 0.0)


class TestPaperFindingDataset(unittest.TestCase):
    DATA = {
        "specific_1": {"type": "specific", "query": "q", "criteria": {"corpus_ids": ["1"]}, "normalizer": 1},
        "metadata_1": {"type": "metadata", "query": "q", "criteria": {"corpus_ids": ["1", "2"]}, "normalizer": 2},
        "semantic_1": {"type": "semantic", "query": "q", "criteria": {}, "normalizer": 10},
    }

    def test_semantic_skipped_and_missing_is_zero(self):
        rows, summary = score_paperfinding({"specific_1": ["1"]}, self.DATA)
        self.assertEqual(len(rows), 2)
        self.assertEqual(summary["skipped_semantic_queries"], 1)
        self.assertAlmostEqual(summary["overall"]["mean"], 0.5)
        self.assertEqual(summary["by_type"]["metadata"]["n_unanswered"], 1)


class TestLitSearch(unittest.TestCase):
    DATA = {
        "a": {"query": "", "specificity": 1, "query_set": "inline_acl", "gold": ["1"]},
        "b": {"query": "", "specificity": 0, "query_set": "manual_acl", "gold": ["1", "2"]},
    }

    def test_recall_at_k(self):
        self.assertEqual(recall_at_k(["9", "1"], ["1"], 1), 0.0)
        self.assertEqual(recall_at_k(["9", "1"], ["1"], 2), 1.0)

    def test_specific_uses_r5_broad_uses_r20(self):
        ranked = [str(i) for i in range(100, 105)] + ["1"]  # gold at rank 6
        rows, summary = score_litsearch({"a": ranked, "b": ranked}, self.DATA)
        by_id = {r["query_id"]: r for r in rows}
        self.assertEqual(by_id["a"]["score"], 0.0)   # rank 6 is outside top 5
        self.assertEqual(by_id["b"]["score"], 0.5)   # 1 of 2 gold in top 20
        self.assertAlmostEqual(summary["overall"]["mean"], 0.25)

    def test_only_answered(self):
        rows, _ = score_litsearch({"a": ["1"]}, self.DATA, only_answered=True)
        self.assertEqual([r["query_id"] for r in rows], ["a"])


class TestIO(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_corpus_id(" CorpusId:123 "), "123")
        self.assertEqual(normalize_corpus_id(123), "123")


if __name__ == "__main__":
    unittest.main()
