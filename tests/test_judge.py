import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from paperbench.agreement import agreement_report, cohen_kappa
from paperbench.judge import build_prompt, judge_reply_to_level, parse_criterion_levels, to_0_3
from paperbench.semantic import estimated_total_relevant, lower_bound_corrected_ndcg, score_semantic_query

CRITERIA = [
    {"name": "Topic", "description": "about the topic", "weight": 0.6},
    {"name": "Method", "description": "uses the method", "weight": 0.4},
]


def reply(topic, method, summary="x"):
    return "```json\n" + json.dumps({
        "criteria": {"Topic": {"relevance": topic, "relevant_snippet": None},
                     "Method": {"relevance": method, "relevant_snippet": "a b"}},
        "relevance_summary": summary}) + "\n```"


class JudgeParsing(unittest.TestCase):
    def test_prompt_embeds_dict_repr_like_official_code(self):
        p = build_prompt("42", "Title: it's a paper", CRITERIA)
        self.assertIn("'doc_id': '42'}", p)
        self.assertIn('"name": "Topic"', p)
        self.assertNotIn("weight", p)  # weights are not shown to the judge
        self.assertTrue(p.startswith("\nJudge how relevant the following paper"))

    def test_levels(self):
        self.assertEqual(judge_reply_to_level(reply("Perfectly Relevant", "Perfectly Relevant"), CRITERIA), 3)
        self.assertEqual(judge_reply_to_level(reply("Perfectly Relevant", "Somewhat Relevant"), CRITERIA), 2)  # 0.6+0.4/3
        self.assertEqual(judge_reply_to_level(reply("Perfectly Relevant", "Not Relevant"), CRITERIA), 1)  # 0.6
        self.assertEqual(judge_reply_to_level(reply("Somewhat Relevant", "Not Relevant"), CRITERIA), 0)  # 0.2
        self.assertEqual(judge_reply_to_level(reply("Not Relevant", "Not Relevant"), CRITERIA), 0)

    def test_thresholds(self):
        self.assertEqual([to_0_3(x) for x in (0.25, 0.26, 0.67, 0.68, 0.99, 1.0)], [0, 1, 1, 2, 2, 3])

    def test_unusable_replies_are_not_judged(self):
        self.assertIsNone(judge_reply_to_level("no json here", CRITERIA))
        self.assertIsNone(judge_reply_to_level(reply("Highly Relevant", "Not Relevant"), CRITERIA))
        missing = json.dumps({"criteria": {"Topic": {"relevance": "Not Relevant", "relevant_snippet": None}},
                              "relevance_summary": None})
        self.assertIsNone(judge_reply_to_level(missing, CRITERIA))
        extra = json.dumps({"criteria": {
            "Topic": {"relevance": "Not Relevant", "relevant_snippet": None},
            "Method": {"relevance": "Not Relevant", "relevant_snippet": None},
            "Other": {"relevance": "Not Relevant", "relevant_snippet": None}}, "relevance_summary": None})
        self.assertIsNone(judge_reply_to_level(extra, CRITERIA))

    def test_underscores_in_names_become_spaces(self):
        crit = [{"name": "Arabic Dialects", "description": "d", "weight": 1.0}]
        r = json.dumps({"criteria": {"Arabic_Dialects": {"relevance": "Perfectly Relevant", "relevant_snippet": "s"}},
                        "relevance_summary": "s"})
        self.assertEqual(parse_criterion_levels(r), {"Arabic Dialects": 3})
        self.assertEqual(judge_reply_to_level(r, crit), 3)


class SemanticScoring(unittest.TestCase):
    def test_estimated_total(self):
        self.assertEqual(estimated_total_relevant(1), 10)
        self.assertEqual(estimated_total_relevant(2), 6)    # 2 * 2/ln 2 = 5.77
        self.assertEqual(estimated_total_relevant(28), 56)  # factor floor of 2; matches Ai2's log for semantic_1
        with self.assertRaises(ValueError):
            estimated_total_relevant(0)

    def test_rank(self):
        self.assertEqual(lower_bound_corrected_ndcg([3, 1, 0]), 1.0)
        self.assertEqual(lower_bound_corrected_ndcg([0, 1, 3]), 0.0)
        self.assertEqual(lower_bound_corrected_ndcg([3, 3]), 0.0)  # all equal: official code gives 0

    def test_query_score_by_hand(self):
        # perfect_count 5 -> total_relevant = ceil(5 * 2) = 10
        results = ["a", "b", "c", "d"]
        s = score_semantic_query(results, known_good=["c"], judged={"a": 3, "b": 0, "d": 1}, perfect_count=5)
        self.assertEqual(s["total_relevant_estimate"], 10)
        self.assertEqual(s["n_perfect"], 2)
        self.assertAlmostEqual(s["recall_at_estimate"], 0.2)
        levels = [3, 3, 0, 1]  # known-good first, then judged papers in result order
        d = lambda l: sum(x / math.log(i + 1) for i, x in enumerate(l, 1))
        rank = (d(levels) - d(sorted(levels))) / (d(sorted(levels, reverse=True)) - d(sorted(levels)))
        self.assertAlmostEqual(s["rank"], rank)
        self.assertAlmostEqual(s["score"], 2 / (1 / rank + 1 / 0.2))

    def test_unjudged_papers_are_dropped_and_empty_scores_zero(self):
        s = score_semantic_query(["a", "b"], [], {"a": 3}, 5)
        self.assertEqual((s["n_judged"], s["n_not_judged"]), (1, 1))
        self.assertEqual(score_semantic_query([], [], {}, 5)["score"], 0.0)

    def test_only_first_250_results_count(self):
        results = [str(i) for i in range(300)]
        judged = {str(i): 0 for i in range(300)}
        judged["299"] = 3
        self.assertEqual(score_semantic_query(results, [], judged, 5)["n_perfect"], 0)


class Agreement(unittest.TestCase):
    def test_kappa(self):
        self.assertEqual(cohen_kappa([(0, 0), (1, 1), (0, 0), (1, 1)], 2), 1.0)
        self.assertAlmostEqual(cohen_kappa([(0, 0), (0, 1), (1, 0), (1, 1)], 2), 0.0)
        self.assertIsNone(cohen_kappa([(0, 0), (0, 0)], 2))

    def test_report(self):
        rep = agreement_report([(3, 3), (3, 0), (0, 0), (1, 3)], [({"A": 3}, {"A": 3}), ({"A": 3}, {"A": 1})])
        self.assertEqual(rep["n_pairs"], 4)
        self.assertEqual(rep["level_exact_agreement"], 0.5)
        self.assertEqual(rep["perfect_vs_rest"]["precision"], 0.5)
        self.assertEqual(rep["perfect_vs_rest"]["recall"], 0.5)
        self.assertEqual(rep["criterion_label_agreement"], 0.5)


if __name__ == "__main__":
    unittest.main()
