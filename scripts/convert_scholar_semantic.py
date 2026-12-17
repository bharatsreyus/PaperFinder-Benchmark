"""Turn the Google Scholar capture of semantic queries into the shared results format.

Usage:  python scripts/convert_scholar_semantic.py --config configs/convert_scholar_paperfinding_semantic.json

For each Scholar result, in Scholar's order (top `depth`):
  * paper_id is the Semantic Scholar corpus ID when the lookup found one,
    otherwise `openalex:<id>`, otherwise `unmatched:<hash of the title>`;
  * evidence (the text the judge reads) is title, authors, year and abstract
    from OpenAlex, laid out like Asta's evidence. If no abstract was found,
    the judge gets Scholar's own title, byline and snippet instead, and the
    row is marked in the match report.
A paper that Scholar lists twice is kept once, at its better rank.
"""
import argparse
import json
import re

from _common import load_config, rel
from paperbench.convert_manual import normalize_title, unmatched_id
from paperbench.io import write_jsonl
from paperbench.tracking import write_csv

TAG = re.compile(r"^\s*(\[[A-Z]+\]\s*)+")


def clean_title(title: str) -> str:
    return " ".join(TAG.sub("", title).replace("…", " ").split())


def evidence_from_match(m: dict) -> str:
    return (f"# Title: {m['title']}\n## Authors: {', '.join(m['authors'])}\n"
            f"## Year: {m['year']}\n## Abstract\n{m['abstract']}\n")


def evidence_from_scholar(row: dict, title: str) -> str:
    meta = " ".join(row.get("meta", "").replace("\xa0", " ").split())
    snippet = " ".join(row.get("snippet", "").replace("\xa0", " ").split())
    return (f"# Title: {title}\n## Source line: {meta}\n"
            f"## Snippet (search result excerpt; abstract not available)\n{snippet}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    with open(rel(cfg["capture"]), encoding="utf-8") as f:
        capture = json.load(f)
    with open(rel(cfg["cache"]), encoding="utf-8") as f:
        cache = json.load(f)
    depth = cfg.get("depth", 20)

    by_query: dict[str, dict[int, dict]] = {}
    for key, page in capture.items():
        qid = key.split("|")[0]
        by_query.setdefault(qid, {})
        for r in page["rows"]:
            by_query[qid][int(r["rank"])] = r

    out, report = [], []
    for qid in sorted(by_query):
        results, seen = [], set()
        for rank in sorted(by_query[qid]):
            if rank > depth:
                break
            row = by_query[qid][rank]
            title = clean_title(row["title"])
            m = (cache.get(normalize_title(title)) or {}).get("match")
            if m and m.get("corpus_id"):
                pid, status = m["corpus_id"], "corpus_id"
            elif m:
                pid, status = "openalex:" + m["openalex_id"], "openalex_only"
            else:
                pid, status = unmatched_id(title), "not_found"
            if m and m.get("abstract"):
                evidence, text = evidence_from_match(m), "abstract"
            else:
                evidence, text = evidence_from_scholar(row, title), "snippet"
            dup = pid in seen
            report.append({"query_id": qid, "rank": rank, "scholar_title": title, "paper_id": pid,
                           "id_status": status, "judge_text": text, "duplicate": dup,
                           "matched_title": m["title"] if m else "",
                           "title_similarity": m["title_similarity"] if m else ""})
            if dup:
                continue
            seen.add(pid)
            results.append({"paper_id": pid, "evidence": evidence})
        out.append({"query_id": qid, "system": cfg["system"], "results": results})
    write_jsonl(rel(cfg["out_results"]), out)
    write_csv(rel(cfg["out_match_report"]), report)
    n = len(report)
    print(f"{len(out)} queries, {n} Scholar results -> {cfg['out_results']}")
    for label, field, value in (("corpus ID found", "id_status", "corpus_id"),
                                ("OpenAlex only", "id_status", "openalex_only"),
                                ("not found", "id_status", "not_found"),
                                ("judged on abstract", "judge_text", "abstract"),
                                ("judged on snippet", "judge_text", "snippet")):
        print(f"  {label:20s} {sum(1 for r in report if r[field] == value):4d} of {n}")
    print(f"  duplicates dropped   {sum(1 for r in report if r['duplicate']):4d}")


if __name__ == "__main__":
    main()
