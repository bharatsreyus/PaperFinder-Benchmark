"""Look up Google Scholar results in OpenAlex to get their abstracts and identifiers.

Usage:  python scripts/fetch_openalex_by_title.py --config configs/fetch_openalex_scholar_paperfinding_semantic.json

Google Scholar shows a title and a short snippet. The relevance judge needs
the abstract, so each title is searched in OpenAlex (an open catalogue of
papers) and accepted only if the best hit's title is at least
`min_similarity` similar to Scholar's title. For accepted hits that have a
DOI or arXiv id, Semantic Scholar's batch endpoint then gives the corpus ID
used everywhere else in this project.

The output is a cache file: run the script again and only missing titles are
looked up. Needs network access to api.openalex.org and api.semanticscholar.org.
"""
import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from _common import load_config, rel
from paperbench.convert_manual import normalize_title, title_similarity
from paperbench.tracking import write_json

OPENALEX = "https://api.openalex.org/works"
SELECT = "id,doi,title,publication_year,ids,authorships,abstract_inverted_index"
S2_BATCH = "https://api.semanticscholar.org/graph/v1/paper/batch?fields=corpusId,title"
UA = {"User-Agent": "paperbench-research-script"}
TAG = re.compile(r"^\s*(\[[A-Z]+\]\s*)+")


def clean_title(title: str) -> str:
    return " ".join(TAG.sub("", title).replace("…", " ").split())


def get_json(url, data=None, retries=6):
    delay = 2
    for _ in range(retries):
        headers = dict(UA)
        if data is not None:
            headers["Content-Type"] = "application/json"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise
        except urllib.error.URLError:
            pass
        time.sleep(delay)
        delay = min(delay * 2, 60)
    raise RuntimeError(f"request kept failing: {url[:120]}")


def abstract_text(inverted) -> str:
    """OpenAlex stores abstracts as {word: [positions]}; rebuild the text."""
    if not inverted:
        return ""
    words = sorted((pos, word) for word, positions in inverted.items() for pos in positions)
    return " ".join(w for _, w in words)


def openalex_lookup(title: str, min_similarity: float):
    words = re.sub(r"[^\w\s-]", " ", title, flags=re.UNICODE).split()
    if not words:
        return None
    url = OPENALEX + "?" + urllib.parse.urlencode({
        "filter": "title.search:" + " ".join(words), "per-page": 5, "select": SELECT})
    best, best_sim = None, 0.0
    for w in get_json(url).get("results", []):
        sim = title_similarity(title, w.get("title") or "")
        # among equally good titles prefer the record that has an abstract
        key = (round(sim, 3), bool(w.get("abstract_inverted_index")))
        if best is None or key > (round(best_sim, 3), bool(best.get("abstract_inverted_index"))):
            best, best_sim = w, sim
    if best is None or best_sim < min_similarity:
        return None
    ids = best.get("ids") or {}
    arxiv = None
    for cand in (ids.get("arxiv"), best.get("doi")):
        m = re.search(r"arxiv\.org/abs/([\w.\-/]+)|10\.48550/arxiv\.([\w.\-/]+)", cand or "", re.I)
        if m:
            arxiv = m.group(1) or m.group(2)
            break
    return {
        "openalex_id": (best.get("id") or "").rsplit("/", 1)[-1],
        "doi": (best.get("doi") or "").replace("https://doi.org/", "") or None,
        "arxiv": arxiv,
        "title": best.get("title"),
        "year": best.get("publication_year"),
        "authors": [a["author"]["display_name"] for a in best.get("authorships") or [] if a.get("author")],
        "abstract": abstract_text(best.get("abstract_inverted_index")),
        "title_similarity": round(best_sim, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    with open(rel(cfg["capture"]), encoding="utf-8") as f:
        capture = json.load(f)
    cache_path = Path(rel(cfg["cache"]))
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    titles = []
    for page in capture.values():
        for r in page["rows"]:
            t = clean_title(r["title"])
            if t and normalize_title(t) not in cache and t not in titles:
                titles.append(t)
    print(f"{len(titles)} titles to look up ({len(cache)} already cached)", flush=True)
    for i, t in enumerate(titles, 1):
        cache[normalize_title(t)] = {"scholar_title": t, "match": openalex_lookup(t, cfg.get("min_similarity", 0.90))}
        if i % 25 == 0 or i == len(titles):
            write_json(cache_path, cache)
            print(f"  {i}/{len(titles)}", flush=True)
        time.sleep(cfg.get("pause_seconds", 1.0))

    # corpus IDs from Semantic Scholar, in batches, for matches that have a DOI or arXiv id
    need = [(k, v["match"]) for k, v in cache.items() if v["match"] and "corpus_id" not in v["match"]]
    refs = []
    for k, m in need:
        ref = f"ARXIV:{m['arxiv']}" if m.get("arxiv") else (f"DOI:{m['doi']}" if m.get("doi") else None)
        if ref:
            refs.append((k, ref))
        else:
            m["corpus_id"] = None
    for i in range(0, len(refs), 400):
        chunk = refs[i:i + 400]
        body = json.dumps({"ids": [r for _, r in chunk]}).encode()
        for (k, _), paper in zip(chunk, get_json(S2_BATCH, data=body)):
            cache[k]["match"]["corpus_id"] = str(paper["corpusId"]) if paper and paper.get("corpusId") else None
        time.sleep(2)
    write_json(cache_path, cache)

    # OpenAlex has no abstract for some papers; ask Semantic Scholar for those it knows
    lacking = [(k, v["match"]) for k, v in cache.items()
               if v["match"] and not v["match"]["abstract"] and v["match"].get("corpus_id")
               and not v["match"].get("s2_abstract_checked")]
    for i in range(0, len(lacking), 400):
        chunk = lacking[i:i + 400]
        body = json.dumps({"ids": [f"CorpusId:{m['corpus_id']}" for _, m in chunk]}).encode()
        for (k, m), paper in zip(chunk, get_json(S2_BATCH + ",abstract", data=body)):
            m["s2_abstract_checked"] = True
            if paper and paper.get("abstract"):
                m["abstract"] = paper["abstract"]
                m["abstract_source"] = "semantic_scholar"
        time.sleep(2)
    write_json(cache_path, cache)

    matched = [v["match"] for v in cache.values() if v["match"]]
    print(f"{len(cache)} titles: {len(matched)} found in OpenAlex, "
          f"{sum(1 for m in matched if m['abstract'])} with an abstract, "
          f"{sum(1 for m in matched if m.get('corpus_id'))} with a Semantic Scholar corpus ID")


if __name__ == "__main__":
    main()
