"""Scoring of PaperFindingBench semantic queries from judge output.

Follows the official AstaBench scorer (astabench 0.5.4,
astabench/evals/paper_finder/eval.py, `calc_adjusted_f1` with
k_type=ESTIMATED and k_value=AT_ESTIMATE):

  * keep only the first 250 results;
  * a returned paper listed in `known_to_be_good` is perfectly relevant
    without asking the judge; every other paper gets the judge's 0-3 level;
    papers the judge failed on are dropped;
  * total_relevant = ceil(perfect_count * factor), where perfect_count comes
    from normalizer_reference.json and
    factor = max(2, 2 / ln(perfect_count)) (10 when perfect_count is 1);
  * recall = perfectly relevant papers among the first `total_relevant`
    judged results / total_relevant;
  * rank = (DCG - worst DCG) / (best DCG - worst DCG) over the 0-3 levels;
  * score = harmonic mean of rank and recall, 0 if either is 0.

One difference from Ai2's own runs: they keep a private cache of earlier
GPT-4o judgements (detailed_reference.json) which is not published, so we
judge every returned paper afresh. In the official code cached papers come
first in the list that `rank` is computed over; with no cache that list is
known-good papers first, then judged papers, both in result order.
"""
from __future__ import annotations

import math

from .judge import PERFECT
from .scoring import MAX_RESULTS_TO_CONSIDER, harmonic_mean, summarize

MAX_FACTOR = 10
MIN_FACTOR = 2


def estimated_total_relevant(perfect_count: int) -> int:
    if perfect_count <= 0:
        raise ValueError("perfect count must be positive")
    factor = max(float(MIN_FACTOR), (2 / math.log(perfect_count)) if perfect_count > 1 else float(MAX_FACTOR))
    return math.ceil(perfect_count * factor)


def dcg(levels: list[int]) -> float:
    return sum(float(level) / math.log(order + 1) for order, level in enumerate(levels, 1))


def lower_bound_corrected_ndcg(levels: list[int]) -> float:
    best = dcg(sorted(levels, reverse=True))
    worst = dcg(sorted(levels))
    return (dcg(levels) - worst) / (best - worst) if (best - worst) else 0.0


def score_semantic_query(results: list[str], known_good: list[str], judged: dict[str, int],
                         perfect_count: int) -> dict:
    """`judged` maps paper id -> 0-3 level for the papers the judge handled."""
    top = results[:MAX_RESULTS_TO_CONSIDER]
    known = set(known_good)
    judgements: dict[str, int] = {}
    to_judge: list[str] = []
    for pid in top:
        if pid in known:
            judgements[pid] = PERFECT
        else:
            to_judge.append(pid)
    n_missing = 0
    for pid in to_judge:
        if pid in judged:
            judgements[pid] = judged[pid]
    n_missing = len({p for p in to_judge if p not in judged})

    total_relevant = estimated_total_relevant(perfect_count)
    n_perfect = sum(1 for v in judgements.values() if v == PERFECT)
    top_k = [pid for pid in top if pid in judgements][:total_relevant]
    n_perfect_at_k = sum(1 for pid, v in judgements.items() if v == PERFECT and pid in top_k)
    recall = n_perfect_at_k / total_relevant
    rank = lower_bound_corrected_ndcg(list(judgements.values()))
    return {
        "score": harmonic_mean([rank, recall]),
        "rank": rank,
        "recall_at_estimate": recall,
        "recall_at_full": n_perfect / total_relevant,
        "n_returned": len(dict.fromkeys(top)),
        "n_judged": len(judgements),
        "n_not_judged": n_missing,
        "n_perfect": n_perfect,
        "total_relevant_estimate": total_relevant,
    }


def score_paperfinding_semantic(results: dict[str, list[str]], dataset: dict[str, dict],
                                judged: dict[str, dict[str, int]]) -> tuple[list[dict], dict]:
    """Score every semantic query in `dataset`. Unanswered queries score 0."""
    rows = []
    for qid, item in dataset.items():
        if item["type"] != "semantic":
            continue
        s = score_semantic_query(results.get(qid, []), item["criteria"]["known_to_be_good"],
                                 judged.get(qid, {}), item["normalizer"])
        rows.append({"query_id": qid, "type": "semantic", "answered": qid in results, **s})
    return rows, summarize(rows, group_key="type")
