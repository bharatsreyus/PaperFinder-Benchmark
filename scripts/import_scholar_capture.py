"""Fill a collection sheet from a browser capture of Google Scholar result pages.

Usage:  python scripts/import_scholar_capture.py --config configs/import_scholar_capture_paperfinding.json

The capture is a JSON file {"<query_id>|<start>": {"q", "start", "n", "t", "rows":
[{"rank", "title", "url", "meta"}]}}, one entry per result page, saved from
the page exactly as Scholar displayed it. This script only reformats it; the
sheet it writes is the same sheet a person would fill by hand.
"""
import argparse
import csv
import json
import re

from _common import load_config, rel

TAG = re.compile(r"^\s*(\[[A-Z]+\]\s*)+")


def clean_title(title: str) -> str:
    return " ".join(TAG.sub("", title).split())


def parse_meta(meta: str):
    """'Z Lan, M Chen… - arXiv preprint, 2019 - arxiv.org' -> ('Z Lan', '2019')."""
    parts = meta.replace("\xa0", " ").split(" - ")
    # A leading "…" means Scholar cut the start of the author list.
    first_author = "" if parts[0].lstrip().startswith("…") else parts[0].split(",")[0].replace("…", "").strip()
    years = re.findall(r"\b(?:19|20)\d{2}\b", " - ".join(parts[1:]))
    return first_author, (years[-1] if years else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)

    with open(rel(cfg["capture"]), encoding="utf-8") as f:
        capture = json.load(f)
    by_query = {}
    for key, page in capture.items():
        qid = key.split("|")[0]
        entry = by_query.setdefault(qid, {"rows": {}, "times": [], "q": page["q"]})
        entry["times"].append(page["t"])
        for r in page["rows"]:
            entry["rows"][int(r["rank"])] = r

    with open(rel(cfg["sheet"]), encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        sheet = list(reader)

    mismatched = []
    for row in sheet:
        qid, rank = row["query_id"], int(row["rank"])
        entry = by_query.get(qid)
        if entry is None:
            continue
        if row["query"] and row["query"] != entry["q"]:
            mismatched.append(qid)
        hit = entry["rows"].get(rank)
        if hit:
            author, year = parse_meta(hit["meta"])
            row.update(title=clean_title(hit["title"]), first_author=author, year=year, url=hit["url"])
        if rank == 1:
            note = f"collected {min(entry['times'])[:10]}; {cfg['collection_note']}; {len(entry['rows'])} results shown"
            row["notes"] = note if entry["rows"] else note + "; no results"
    if mismatched:
        raise SystemExit(f"query text searched differs from the sheet for: {mismatched}")

    with open(rel(cfg["sheet"]), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(sheet)
    n = sum(len(e["rows"]) for e in by_query.values())
    print(f"filled {n} results for {len(by_query)} queries into {cfg['sheet']}")


if __name__ == "__main__":
    main()
