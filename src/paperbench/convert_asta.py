"""Convert an AstaBench Inspect `.eval` log into the shared results format.

An `.eval` file is a zip archive with one `samples/<query_id>_epoch_1.json`
per query. The agent's answer is the JSON string at
output.choices[0].message.content; the official score is at
scores.score_paper_finder.
"""
from __future__ import annotations

import json
import zipfile

from .io import normalize_corpus_id


def read_eval_header(eval_path) -> dict:
    with zipfile.ZipFile(eval_path) as z:
        return json.loads(z.read("header.json"))


def iter_eval_samples(eval_path):
    with zipfile.ZipFile(eval_path) as z:
        for name in sorted(z.namelist()):
            if name.startswith("samples/") and name.endswith(".json"):
                yield json.loads(z.read(name))


def convert_sample(sample: dict, system: str, keep_evidence: bool = True) -> tuple[dict, dict]:
    """Return (shared-format row, official-score row) for one sample."""
    qid = sample["id"]
    content = sample["output"]["choices"][0]["message"]["content"]
    parse_error = None
    try:
        results = json.loads(content)["output"]["results"]
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        results, parse_error = [], repr(e)
    row = {
        "query_id": qid,
        "system": system,
        "results": [
            {"paper_id": normalize_corpus_id(r["paper_id"]),
             **({"evidence": r.get("markdown_evidence", "")} if keep_evidence else {})}
            for r in results
        ],
    }
    score = sample["scores"]["score_paper_finder"]
    meta = score.get("metadata") or {}
    official = {
        "query_id": qid,
        "type": qid.split("_")[0],
        "official_score": score["value"],
        "official_n_relevant": meta.get("relevant_predictions_at_full"),
        "n_returned": len(results),
        "parse_error": parse_error,
    }
    return row, official
