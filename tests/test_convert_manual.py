import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from paperbench.convert_manual import (TitleCache, convert_sheet, normalize_title,
                                       title_similarity, unmatched_id)

COLS = ["query_id", "query", "system", "rank", "title", "first_author", "year", "url", "notes"]
FAKE = {
    "attention is all you need": {"corpus_id": "13756489", "title": "Attention is All you Need", "year": 2017},
    "bert": {"corpus_id": "999", "title": "A completely different paper", "year": 2019},
}


class ManualConverterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.sheet = os.path.join(self.tmp.name, "sheet.csv")
        self.cache_path = os.path.join(self.tmp.name, "cache.json")
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def lookup(self, title):
        self.calls.append(title)
        return FAKE.get(normalize_title(title))

    def write(self, rows):
        with open(self.sheet, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            for r in rows:
                w.writerow({c: r.get(c, "") for c in COLS})

    def test_normalize_and_similarity(self):
        self.assertEqual(normalize_title("  Attention  Is All You Need! "), "attention is all you need")
        self.assertEqual(normalize_title("Réseaux — profonds"), "reseaux profonds")
        self.assertEqual(title_similarity("Attention is all you need", "ATTENTION IS ALL YOU NEED."), 1.0)
        self.assertEqual(title_similarity("", "x"), 0.0)

    def test_matched_unmatched_and_order(self):
        self.write([
            {"query_id": "q1", "rank": 2, "title": "Unknown paper"},
            {"query_id": "q1", "rank": 1, "title": "Attention Is All You Need"},
            {"query_id": "q1", "rank": 3, "title": "BERT"},
            {"query_id": "q1", "rank": 4, "title": ""},
            {"query_id": "q2", "rank": 1, "title": ""},
        ])
        shared, report = convert_sheet(self.sheet, "google_scholar", self.lookup, TitleCache(self.cache_path))
        self.assertEqual(len(shared), 1)  # q2 was never started
        ids = [r["paper_id"] for r in shared[0]["results"]]
        self.assertEqual(ids, ["13756489", unmatched_id("Unknown paper"), unmatched_id("BERT")])
        status = {r["title"]: r["status"] for r in report}
        self.assertEqual(status["Unknown paper"], "not_found")
        self.assertEqual(status["BERT"], "low_similarity")

    def test_gold_title_matching_without_lookup(self):
        self.write([
            {"query_id": "q1", "rank": 1, "title": "Attention is all you need"},
            {"query_id": "q1", "rank": 2, "title": "Some other paper"},
        ])
        gold = {"q1": {"13756489": {"title": "Attention Is All You Need", "year": 2017}}}
        shared, report = convert_sheet(self.sheet, "s", None, TitleCache(self.cache_path), gold_titles=gold)
        self.assertEqual([r["paper_id"] for r in shared[0]["results"]],
                         ["13756489", unmatched_id("Some other paper")])
        self.assertEqual([r["status"] for r in report], ["matched_gold", "not_gold"])
        self.assertEqual(self.calls, [])

    def test_gold_alias(self):
        self.write([{"query_id": "q1", "rank": 1, "title": "A renamed paper"}])
        gold = {"q1": {"7": {"title": "Original title of it", "aliases": ["A Renamed Paper"]}}}
        shared, _ = convert_sheet(self.sheet, "s", None, TitleCache(self.cache_path), gold_titles=gold)
        self.assertEqual(shared[0]["results"][0]["paper_id"], "7")

    def test_no_results_note_gives_empty_answer(self):
        self.write([{"query_id": "q1", "rank": 1, "title": "", "notes": "no results"}])
        shared, _ = convert_sheet(self.sheet, "google_scholar", self.lookup, TitleCache(self.cache_path))
        self.assertEqual(shared, [{"query_id": "q1", "system": "google_scholar", "results": []}])

    def test_duplicates_removed_and_cache_reused(self):
        self.write([
            {"query_id": "q1", "rank": 1, "title": "Attention Is All You Need"},
            {"query_id": "q1", "rank": 2, "title": "Attention is all you need."},
        ])
        cache = TitleCache(self.cache_path)
        shared, _ = convert_sheet(self.sheet, "s", self.lookup, cache)
        cache.save()
        self.assertEqual(len(shared[0]["results"]), 1)
        self.assertEqual(len(self.calls), 1)
        convert_sheet(self.sheet, "s", self.lookup, TitleCache(self.cache_path))
        self.assertEqual(len(self.calls), 1)  # second run is fully offline


if __name__ == "__main__":
    unittest.main()
