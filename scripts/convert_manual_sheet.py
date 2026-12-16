"""Convert a hand-filled collection sheet to the shared results format.

Usage:  python scripts/convert_manual_sheet.py --config configs/convert_scholar_paperfinding.json

Needs internet access to api.semanticscholar.org the first time. Lookups are
cached, so later runs are offline and repeatable. An optional Semantic Scholar
key is read from the S2_API_KEY environment variable; none is required.
"""
import argparse
import os
import sys
from collections import Counter

from _common import load_config, rel
from paperbench.convert_manual import (DEFAULT_MIN_SIMILARITY, TitleCache, convert_sheet,
                                       s2_title_lookup)
from paperbench.io import write_jsonl
from paperbench.tracking import write_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    cache = TitleCache(rel(cfg["title_cache"]))
    api_key = os.environ.get("S2_API_KEY")
    done = [0]

    def lookup(title):
        done[0] += 1
        if done[0] % 10 == 0:
            cache.save()
            print(f"  looked up {done[0]} titles...")
        return s2_title_lookup(title, api_key=api_key)

    gold_titles = None
    if cfg.get("gold_titles"):
        gold_titles = load_config(rel(cfg["gold_titles"]))["gold_titles"]
        # Hand-checked alternative titles of a gold paper, each with a reason.
        for a in cfg.get("title_aliases", []):
            gold_titles[a["query_id"]][a["paper_id"]].setdefault("aliases", []).append(a["alias"])
    if not cfg.get("api_lookup", True):
        lookup = None

    try:
        shared, report = convert_sheet(rel(cfg["sheet"]), cfg["system"], lookup, cache,
                                       cfg.get("min_similarity", DEFAULT_MIN_SIMILARITY), gold_titles)
    except RuntimeError as e:
        cache.save()
        sys.exit(f"STOPPED: {e}\nSemantic Scholar is rate-limiting. Nothing was written. Wait a few "
                 f"minutes and run the same command again; finished lookups are cached.")
    finally:
        cache.save()

    write_jsonl(rel(cfg["out_results"]), shared)
    cols = ["query_id", "rank", "title", "first_author", "year", "status", "similarity",
            "paper_id", "candidate_id", "matched_title", "matched_year", "url"]
    write_csv(rel(cfg["out_match_report"]), [{c: r.get(c, "") for c in cols} for r in report])

    status = Counter(r["status"] for r in report)
    print(f"converted {len(shared)} queries, {len(report)} results -> {cfg['out_results']}")
    print(f"match status: {dict(status)}")
    needs_review = sum(v for k, v in status.items()
                       if not k.startswith("matched") and not k.startswith("not_gold"))
    if needs_review:
        print(f"REVIEW: {needs_review} results were not matched to a paper ID. They count as "
              f"wrong answers. Check them in {cfg['out_match_report']} before trusting the score.")


if __name__ == "__main__":
    main()
