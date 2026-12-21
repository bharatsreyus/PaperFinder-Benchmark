"""The agent's plumbing, tested with a fake LLM and a fake Asta (no network needed)."""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from paperfinder import agent, tools  # noqa: E402

PAPERS = {n: {"corpusId": n, "title": f"Paper {n}", "abstract": f"About topic {n}", "year": 2020, "venue": "ACL",
              "citationCount": n, "authors": [{"authorId": "1", "name": "A. Author"}]} for n in range(1, 8)}


def fake_asta(tool, **args):
    if tool == "search_papers_by_relevance":
        return [PAPERS[1], PAPERS[2]]
    if tool == "snippet_search":
        hit = {"paper": {"corpusId": "3", "title": "Paper 3"},
               "snippet": {"text": "a passage", "annotations": {"refMentions": [{"matchedPaperCorpusId": "4"}]}}}
        return {"data": [hit, hit]}
    if tool == "get_paper_batch":
        return [PAPERS[int(i.split(":")[1])] for i in args["ids"]]
    if tool == "get_citations":
        return [{"contexts": ["we build on it"], "citingPaper": PAPERS[5]}, {"contexts": [], "citingPaper": PAPERS[6]}]
    if tool == "get_paper":
        return {"references": [{"corpusId": "7", "title": "Paper 7"}]}
    if tool == "search_paper_by_title":
        return PAPERS[1]
    if tool == "search_authors_by_name":
        return [{"authorId": "1", "name": "A. Author", "paperCount": 9}]
    if tool == "get_author_papers":
        return [PAPERS[1], PAPERS[2]]
    raise AssertionError(tool)


def fake_llm(kind, decisions=()):
    decisions = list(decisions)

    def chat_json(prompt, schema, **_):
        fields = schema["properties"]
        if "type" in fields:
            return {"type": kind, "title_guess": "Paper 1", "authors": ["A. Author"], "year_from": None,
                    "year_to": None, "keyword_query": "topic", "criteria": ["is about the topic"]}
        if "judgements" in fields:  # even-numbered papers in each batch are relevant
            return {"judgements": [{"number": n, "score": 3 if n % 2 == 0 else 0, "reason": "ok"} for n in range(prompt.count("\n\n["))]}
        if "relevant" in fields:
            return {"relevant": [0]}
        if "tool" in fields:
            return {"reason": "test", "tool": decisions.pop(0), "queries": []}
        return {"queries": ["topic words"]}
    return chat_json


class PaperFinderTest(unittest.TestCase):
    def run_with(self, kind, orchestrator="router", decisions=()):
        llm = fake_llm(kind, decisions)
        with mock.patch.object(tools, "asta", fake_asta), mock.patch.object(tools, "chat_json", llm), \
                mock.patch.object(agent, "chat_json", llm):
            return agent.run("find papers about the topic", {"orchestrator": orchestrator})

    def test_topic_router_searches_judges_and_follows_citations(self):
        results, state = self.run_with("topic")
        self.assertTrue(results)
        self.assertTrue(all(p["score"] >= 2 for p in results))
        self.assertIn("5", state.papers)  # reached only through a citation
        self.assertIn("4", state.papers)  # reached only by being cited in two matching passages
        self.assertEqual([p["score"] for p in results], sorted((p["score"] for p in results), reverse=True))

    def test_known_paper_returns_a_short_list(self):
        results, _ = self.run_with("known_paper")
        self.assertLessEqual(len(results), 3)

    def test_metadata_uses_author_papers(self):
        _, state = self.run_with("metadata")
        self.assertIn("author", state.papers["1"]["sources"])

    def test_coverage_estimate(self):
        state = tools.State("q")
        for corpus_id, rounds in [("1", [1, 2]), ("2", [1, 2]), ("3", [1]), ("4", [2])]:
            state.papers[corpus_id] = {"corpus_id": corpus_id, "score": 3, "rank_score": 0, "rounds": rounds}
        state.round = 2
        estimate = tools.estimate_coverage(state)  # 3 before, 3 now, 2 in both: about 4.3 exist, 4 found
        self.assertEqual(estimate["found"], 4)
        self.assertAlmostEqual(estimate["estimated_total"], 4.3)
        self.assertEqual(estimate["coverage"], 0.92)

    def test_agent_follows_the_llm_choices_and_stops(self):
        results, state = self.run_with("topic", "agent", ["search_topic", "expand_citations", "finish"])
        self.assertEqual([s["tool"] for s in state.trace if s["tool"] == "agent"], ["agent", "agent"])
        self.assertTrue(results)


if __name__ == "__main__":
    unittest.main()
