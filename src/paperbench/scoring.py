"""Scoring rules.

PaperFindingBench exact-answer queries (navigational `specific_*` and
`metadata_*`) follow the official AstaBench scorer
(astabench/evals/paper_finder/eval.py, `calc_standard_f1`):

  * keep only the first 250 results;
  * a returned paper is relevant iff it is in the answer key;
  * precision = relevant / number of distinct returned papers;
  * recall    = relevant / normalizer (the answer-key size stored in
                normalizer_reference.json);
  * score     = harmonic mean of precision and recall, 0 if either is 0.

Semantic queries need an LLM judge and are NOT scored here.

LitSearch follows the LitSearch paper: recall@5 for specific questions,
recall@20 for broad ones, where recall@k = (answer-key papers in the top k)
/ (answer-key size).
"""
from __future__ import annotations

from statistics import mean, stdev

MAX_RESULTS_TO_CONSIDER = 250  # official AstaBench limit
EXACT_TYPES = ("specific", "metadata")


def harmonic_mean(values: list[float]) -> float:
    if not all(values):
        return 0.0
    return len(values) / sum(1 / v for v in values)


def score_exact_query(results: list[str], gold: list[str], normalizer: int | None = None) -> dict:
    """Official 'standard_f1' for one navigational or metadata query."""
    top = results[:MAX_RESULTS_TO_CONSIDER]
    distinct = list(dict.fromkeys(top))  # the official scorer keys judgements by paper ID
    gold_set = set(gold)
    relevant = sum(1 for pid in distinct if pid in gold_set)
    total_relevant = normalizer if normalizer else len(gold_set)
    precision = relevant / len(distinct) if distinct else 0.0
    recall = relevant / total_relevant if total_relevant else 0.0
    return {
        "score": harmonic_mean([precision, recall]),
        "precision": precision,
        "recall": recall,
        "n_returned": len(distinct),
        "n_relevant": relevant,
        "n_gold": total_relevant,
    }


def score_paperfinding(results: dict[str, list[str]], dataset: dict[str, dict]) -> tuple[list[dict], dict]:
    """Score every exact-answer query in `dataset`.

    A query with no entry in `results` scores 0 (the system gave no answer).
    Semantic queries are skipped and counted.
    """
    rows = []
    skipped_semantic = 0
    for qid, item in dataset.items():
        if item["type"] not in EXACT_TYPES:
            skipped_semantic += 1
            continue
        answered = qid in results
        s = score_exact_query(results.get(qid, []), item["criteria"]["corpus_ids"], item["normalizer"])
        rows.append({"query_id": qid, "type": item["type"], "answered": answered, **s})
    summary = summarize(rows, group_key="type")
    summary["skipped_semantic_queries"] = skipped_semantic
    return rows, summary


def recall_at_k(results: list[str], gold: list[str], k: int) -> float:
    gold_set = set(gold)
    if not gold_set:
        return 0.0
    return len(gold_set.intersection(results[:k])) / len(gold_set)


def score_litsearch(
    results: dict[str, list[str]], dataset: dict[str, dict], only_answered: bool = False
) -> tuple[list[dict], dict]:
    """Score LitSearch. `score` is recall@5 (specific) or recall@20 (broad).

    With only_answered=True, queries missing from `results` are left out
    (used when a system was run on a sample of the benchmark).
    """
    rows = []
    for qid, item in dataset.items():
        answered = qid in results
        if only_answered and not answered:
            continue
        ranked = results.get(qid, [])
        r5 = recall_at_k(ranked, item["gold"], 5)
        r20 = recall_at_k(ranked, item["gold"], 20)
        specific = item["specificity"] == 1
        rows.append({
            "query_id": qid,
            "type": "specific" if specific else "broad",
            "query_set": item["query_set"],
            "answered": answered,
            "score": r5 if specific else r20,
            "recall_at_5": r5,
            "recall_at_20": r20,
            "n_returned": len(ranked),
            "n_gold": len(item["gold"]),
        })
    return rows, summarize(rows, group_key="type")


def summarize(rows: list[dict], group_key: str) -> dict:
    """Mean score overall and per group, with standard error of the mean."""
    def stats(group):
        scores = [r["score"] for r in group]
        n = len(scores)
        return {
            "n": n,
            "mean": mean(scores) if n else None,
            "stderr": (stdev(scores) / n ** 0.5) if n > 1 else None,
            "n_zero": sum(1 for s in scores if s == 0),
            "n_unanswered": sum(1 for r in group if not r.get("answered", True)),
        }
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r[group_key], []).append(r)
    return {"overall": stats(rows), "by_" + group_key: {g: stats(v) for g, v in sorted(groups.items())}}
