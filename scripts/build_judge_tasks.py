"""Turn a results file into judge tasks for the semantic queries.

Usage:  python scripts/build_judge_tasks.py --config configs/judge_tasks_asta_paperfinding_sample.json

One task per (semantic query, returned paper) that the official scorer would
send to the judge: the first 250 results, minus papers listed as
known_to_be_good, each paper once. The paper text shown to the judge is the
`evidence` field of the shared results format.
"""
import argparse
import csv

from _common import load_config, rel
from paperbench.io import load_paperfinding, normalize_corpus_id, read_jsonl, write_jsonl
from paperbench.judge import build_prompt
from paperbench.scoring import MAX_RESULTS_TO_CONSIDER


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    dataset = load_paperfinding(rel(cfg["dataset"]), rel(cfg["normalizer"]))
    keep = None
    if cfg.get("restrict_to_queries_in"):
        with open(rel(cfg["restrict_to_queries_in"]), encoding="utf-8-sig", newline="") as f:
            keep = {r["query_id"] for r in csv.DictReader(f)}

    tasks, n_queries, n_empty, n_known = [], 0, 0, 0
    for row in read_jsonl(rel(cfg["results"])):
        qid = row["query_id"]
        item = dataset.get(qid)
        if item is None or item["type"] != "semantic" or (keep is not None and qid not in keep):
            continue
        n_queries += 1
        criteria = item["criteria"]["relevance_criteria"]
        known = set(item["criteria"]["known_to_be_good"])
        seen = set()
        for r in row["results"][:MAX_RESULTS_TO_CONSIDER]:
            pid = normalize_corpus_id(r["paper_id"])
            if pid in known:
                n_known += 1
                continue
            if pid in seen:
                continue
            seen.add(pid)
            evidence = r.get("evidence") or ""
            if not evidence.strip():
                n_empty += 1
            tasks.append({"task_id": f"{qid}::{pid}", "query_id": qid, "paper_id": pid,
                          "criteria": criteria, "prompt": build_prompt(pid, evidence, criteria)})
    write_jsonl(rel(cfg["out_tasks"]), tasks)
    print(f"{n_queries} semantic queries, {len(tasks)} judge tasks written to {cfg['out_tasks']}")
    print(f"  {n_known} returned papers are known-good (no judge needed)")
    if n_empty:
        print(f"  WARNING: {n_empty} papers have no evidence text; the judge will see an empty document")


if __name__ == "__main__":
    main()
