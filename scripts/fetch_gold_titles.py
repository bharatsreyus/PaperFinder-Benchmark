"""Download the titles of the gold papers of exact-answer queries.

Usage:  python scripts/fetch_gold_titles.py --config configs/fetch_gold_titles_paperfinding.json

Uses Semantic Scholar's batch endpoint (up to 500 corpus IDs per request), so
a whole sample needs only a few requests. The output lets the manual-sheet
converter recognise a gold paper by its title without one lookup per result.
"""
import argparse
import csv
import json
import time
import urllib.error
import urllib.request

from _common import load_config, rel
from paperbench.io import load_litsearch, load_paperfinding, normalize_corpus_id
from paperbench.tracking import write_json

BATCH_URL = "https://api.semanticscholar.org/graph/v1/paper/batch?fields=corpusId,title,year"


def fetch_batch(ids, retries=8):
    body = json.dumps({"ids": [f"CorpusId:{i}" for i in ids]}).encode()
    delay = 2
    for _ in range(retries):
        req = urllib.request.Request(BATCH_URL, data=body, headers={
            "Content-Type": "application/json", "User-Agent": "paperbench-research-script"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise
        except urllib.error.URLError:
            pass
        time.sleep(delay)
        delay = min(delay * 2, 60)
    raise RuntimeError("Semantic Scholar batch lookup kept failing; run again later")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    with open(rel(cfg["query_ids_from"]), encoding="utf-8-sig", newline="") as f:
        qids = [r["query_id"] for r in csv.DictReader(f)]
    if cfg.get("benchmark", "paperfinding") == "litsearch":
        dataset = load_litsearch(rel(cfg["dataset"]))
        gold = {q: dataset[q]["gold"] for q in qids}
    else:
        dataset = load_paperfinding(rel(cfg["dataset"]), rel(cfg["normalizer"]))
        gold = {q: [normalize_corpus_id(c) for c in dataset[q]["criteria"]["corpus_ids"]]
                for q in qids if dataset[q]["type"] in ("specific", "metadata")}
    all_ids = sorted({c for ids in gold.values() for c in ids})
    titles = {}
    for i in range(0, len(all_ids), 500):
        chunk = all_ids[i:i + 500]
        for cid, paper in zip(chunk, fetch_batch(chunk)):
            if paper:
                titles[cid] = {"title": paper.get("title"), "year": paper.get("year")}
        time.sleep(1.5)
    out = {q: {c: titles[c] for c in ids if c in titles} for q, ids in gold.items()}
    missing = {q: [c for c in ids if c not in titles] for q, ids in gold.items()}
    missing = {q: m for q, m in missing.items() if m}
    write_json(rel(cfg["out"]), {"gold_titles": out, "ids_without_title": missing})
    print(f"{len(gold)} queries, {len(all_ids)} gold papers, {len(titles)} titles found -> {cfg['out']}")
    if missing:
        print(f"WARNING: no title for {sum(map(len, missing.values()))} gold papers: {missing}")


if __name__ == "__main__":
    main()
