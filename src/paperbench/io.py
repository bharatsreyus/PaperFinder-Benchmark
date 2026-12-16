"""Reading and writing the shared results format and benchmark files.

Shared results format: one JSON object per line.
    {"query_id": "specific_1", "system": "asta",
     "results": [{"paper_id": "13756489", "evidence": "..."}, ...]}
`results` is ranked, best first. `paper_id` is a Semantic Scholar corpus ID.
"""
from __future__ import annotations

import json
from pathlib import Path


def normalize_corpus_id(corpus_id) -> str:
    """Same normalisation as the official AstaBench scorer."""
    return str(corpus_id).strip().lower().replace("corpusid:", "")


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_results(path) -> dict[str, list[str]]:
    """Return {query_id: ranked list of normalised paper IDs}."""
    out: dict[str, list[str]] = {}
    for row in read_jsonl(path):
        qid = row["query_id"]
        if qid in out:
            raise ValueError(f"duplicate query_id in results file: {qid}")
        ids = []
        for r in row.get("results", []):
            ids.append(normalize_corpus_id(r["paper_id"] if isinstance(r, dict) else r))
        out[qid] = ids
    return out


def load_paperfinding(dataset_path, normalizer_path) -> dict[str, dict]:
    """Return {query_id: {"type", "query", "criteria", "normalizer"}}."""
    with open(dataset_path, encoding="utf-8") as f:
        data = json.load(f)
    with open(normalizer_path, encoding="utf-8") as f:
        normalizer = json.load(f)
    out = {}
    for item in data:
        qid = item["input"]["query_id"]
        out[qid] = {
            "type": qid.split("_")[0],
            "query": item["input"]["query"],
            "criteria": item["scorer_criteria"],
            "normalizer": normalizer.get(qid),
        }
    return out


def load_litsearch(queries_path) -> dict[str, dict]:
    """Return {query_id: {"query", "specificity", "query_set", "gold"}}."""
    out = {}
    for row in read_jsonl(queries_path):
        out[row["query_id"]] = {
            "query": row["query"],
            "specificity": int(row["specificity"]),
            "query_set": row["query_set"],
            "quality": row.get("quality"),
            "gold": [normalize_corpus_id(c) for c in row["corpusids"]],
        }
    return out
