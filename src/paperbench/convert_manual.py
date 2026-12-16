"""Convert a hand-filled collection sheet to the shared results format.

A sheet row is one search result: query_id, system, rank, title, first_author,
year, url, notes. Titles are resolved to Semantic Scholar corpus IDs with the
public title-match endpoint. Every lookup is cached on disk, so a conversion
can be repeated without the network and gives the same answer.

A result whose title cannot be resolved is kept, with a paper_id of the form
"unmatched:<hash>". It can never equal a gold ID, so it counts as a returned
but non-relevant paper, exactly as the official scorer would treat it.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

S2_MATCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search/match"
S2_FIELDS = "corpusId,title,year,authors"
DEFAULT_MIN_SIMILARITY = 0.90


def normalize_title(title: str) -> str:
    """Lower-case, strip accents and punctuation, collapse spaces."""
    t = unicodedata.normalize("NFKD", title or "")
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return " ".join(t.split())


def title_similarity(a: str, b: str) -> float:
    na, nb = normalize_title(a), normalize_title(b)
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


def unmatched_id(title: str) -> str:
    digest = hashlib.sha1(normalize_title(title).encode("utf-8")).hexdigest()[:12]
    return f"unmatched:{digest}"


class TitleCache:
    """JSON file mapping a normalised title to the raw lookup outcome."""

    def __init__(self, path):
        self.path = Path(path)
        self.data = {}
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                self.data = json.load(f)

    def get(self, title):
        return self.data.get(normalize_title(title))

    def put(self, title, value) -> None:
        self.data[normalize_title(title)] = value

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=1, sort_keys=True)


def s2_title_lookup(title: str, api_key: str | None = None, pause: float = 1.1,
                    max_retries: int = 8) -> dict | None:
    """Ask Semantic Scholar for the best title match. None means no match."""
    url = S2_MATCH_URL + "?" + urllib.parse.urlencode({"query": title, "fields": S2_FIELDS})
    headers = {"User-Agent": "paperbench-research-script"}
    if api_key:
        headers["x-api-key"] = api_key
    delay = pause
    for _ in range(max_retries):
        time.sleep(delay)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as r:
                data = json.load(r).get("data") or []
            if not data:
                return None
            p = data[0]
            authors = p.get("authors") or []
            return {
                "corpus_id": str(p["corpusId"]),
                "title": p.get("title"),
                "year": p.get("year"),
                "first_author": authors[0]["name"] if authors else None,
            }
        except urllib.error.HTTPError as e:
            if e.code == 404:  # the endpoint answers 404 when nothing matches
                return None
            if e.code in (429, 500, 502, 503, 504):
                delay = min(delay * 2, 60)
                continue
            raise
        except urllib.error.URLError:
            delay = min(delay * 2, 60)
    raise RuntimeError(f"Semantic Scholar lookup kept failing for: {title!r}")


def read_sheet(path) -> list[dict]:
    """Rows that have a title, with rank as int, in file order."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        title = (r.get("title") or "").strip()
        if not title:
            continue
        out.append({
            "query_id": r["query_id"].strip(),
            "system": (r.get("system") or "").strip(),
            "rank": int(r["rank"]),
            "title": title,
            "first_author": (r.get("first_author") or "").strip(),
            "year": (r.get("year") or "").strip(),
            "url": (r.get("url") or "").strip(),
        })
    return out


def started_queries(path) -> list[str]:
    """Query IDs the collector marked as done: any result row filled in, or a
    note on the first row (use the note 'no results' for an empty result page)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    seen = []
    for r in rows:
        if (r.get("title") or "").strip() or (r.get("notes") or "").strip():
            if r["query_id"].strip() not in seen:
                seen.append(r["query_id"].strip())
    return seen


def match_gold(title: str, gold: dict, min_similarity: float):
    """Best gold paper of this query whose title matches, or None."""
    best_id, best_sim = None, 0.0
    for cid, info in gold.items():
        names = [info.get("title") or ""] + list(info.get("aliases") or [])
        sim = max(title_similarity(title, n) for n in names)
        if sim > best_sim:
            best_id, best_sim = cid, sim
    return (best_id, best_sim) if best_sim >= min_similarity else None


def resolve_row(row: dict, lookup, cache: TitleCache, min_similarity: float,
                gold: dict | None = None) -> dict:
    """Return the row plus paper_id, match status and what it matched to.

    With `gold` (corpus ID -> {"title"} for this query) the title is first
    compared with the gold titles. With `lookup` set to None nothing is looked
    up online: a result that is not a gold paper gets an "unmatched:" ID, which
    scores exactly like any other non-gold paper.
    """
    if gold:
        hit = match_gold(row["title"], gold, min_similarity)
        if hit:
            return dict(row, paper_id=hit[0], status="matched_gold", similarity=round(hit[1], 3),
                        matched_title=gold[hit[0]].get("title") or "",
                        matched_year=gold[hit[0]].get("year") or "")
    cached = cache.get(row["title"])
    if cached is None and lookup is None:
        return dict(row, paper_id=unmatched_id(row["title"]), status="not_gold",
                    matched_title="", matched_year="", similarity="")
    if cached is None:
        found = lookup(row["title"])
        cached = {"found": found}
        cache.put(row["title"], cached)
    found = cached["found"]
    out = dict(row, matched_title="", matched_year="", similarity="", status="")
    if not found:
        out.update(paper_id=unmatched_id(row["title"]), status="not_found")
        return out
    sim = title_similarity(row["title"], found.get("title") or "")
    out.update(matched_title=found.get("title") or "", matched_year=found.get("year") or "",
               similarity=round(sim, 3))
    if sim >= min_similarity:
        out.update(paper_id=found["corpus_id"], status="matched")
    else:
        out.update(paper_id=unmatched_id(row["title"]), status="low_similarity",
                   candidate_id=found["corpus_id"])
    return out


def convert_sheet(sheet_path, system: str, lookup, cache: TitleCache,
                  min_similarity: float = DEFAULT_MIN_SIMILARITY, gold_titles: dict | None = None):
    """Return (shared-format rows, per-result match report)."""
    rows = read_sheet(sheet_path)
    gold_titles = gold_titles or {}
    report = [resolve_row(r, lookup, cache, min_similarity, gold_titles.get(r["query_id"]))
              for r in rows]
    by_query: dict[str, list[dict]] = {q: [] for q in started_queries(sheet_path)}
    for r in sorted(report, key=lambda r: r["rank"]):
        by_query[r["query_id"]].append(r)
    shared = []
    for qid, items in by_query.items():
        results, seen = [], set()
        for r in items:
            if r["paper_id"] in seen:  # same paper listed twice by the engine
                r["status"] += "+duplicate"
                continue
            seen.add(r["paper_id"])
            results.append({"paper_id": r["paper_id"], "evidence": r["title"]})
        shared.append({"query_id": qid, "system": system, "results": results})
    return shared, report
