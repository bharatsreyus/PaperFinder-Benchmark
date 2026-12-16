"""Turn a browser capture of the live Asta website into the shared results format.

Usage:  python scripts/import_asta_capture.py --config configs/import_asta_capture_litsearch.json

The capture is a JSON file {"<query_id>": {"q", "mode", "url", "t", "secs", "total",
"n", "rows": [{"rank", "corpus_id", "title"}]}}. Asta links every result to its
Semantic Scholar corpus ID, so no title matching is needed. The collection
sheet is filled too, as the human-readable record of what was shown.
"""
import argparse
import csv
import json

from _common import load_config, rel
from paperbench.io import write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    depth = cfg.get("depth", 20)

    with open(rel(cfg["capture"]), encoding="utf-8") as f:
        capture = json.load(f)
    with open(rel(cfg["sheet"]), encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        sheet = list(reader)

    wanted = {r["query_id"]: r["query"] for r in sheet if r["query"]}
    wrong = [q for q, e in capture.items() if q in wanted and e["q"] != wanted[q]]
    if wrong:
        raise SystemExit(f"query text searched differs from the sheet for: {wrong}")

    shared = []
    for qid, e in capture.items():
        rows = sorted(e["rows"], key=lambda r: r["rank"])[:depth]
        shared.append({"query_id": qid, "system": cfg["system"],
                       "results": [{"paper_id": r["corpus_id"], "evidence": r["title"]} for r in rows]})
    write_jsonl(rel(cfg["out_results"]), shared)

    for row in sheet:
        e = capture.get(row["query_id"])
        if e is None:
            continue
        rank = int(row["rank"])
        hit = next((r for r in e["rows"] if r["rank"] == rank), None)
        if hit:
            row.update(title=hit["title"], url=f"https://api.semanticscholar.org/CorpusId:{hit['corpus_id']}")
        if rank == 1:
            row["notes"] = (f"collected {e['t'][:10]}; {cfg['collection_note']}; mode {e['mode']}; "
                            f"{e.get('total') or e['n']} papers returned; {e['secs']} s; {e['url']}"
                            + ("" if e["rows"] else "; no results"))
    with open(rel(cfg["sheet"]), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(sheet)
    print(f"{len(shared)} queries -> {cfg['out_results']} (top {depth} kept per query)")


if __name__ == "__main__":
    main()
