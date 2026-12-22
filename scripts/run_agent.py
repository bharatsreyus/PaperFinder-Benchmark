"""Run the Paper Finder agent.

One question, printed on screen:
    python scripts/run_agent.py --query "papers on pruning LLMs without retraining"

A benchmark run, written in the shared results format that scripts/score.py reads:
    python scripts/run_agent.py --config configs/agent_litsearch_sample.json

A benchmark run can be stopped and started again: finished questions are skipped.
"""
import argparse
import csv
import json
import time

from _common import load_config, rel
from paperfinder.agent import run
from paperfinder.clients import stats

parser = argparse.ArgumentParser()
parser.add_argument("--query")
parser.add_argument("--config")
parser.add_argument("--orchestrator", choices=["router", "agent"], help="overrides the config")
parser.add_argument("--limit", type=int, help="only the first N questions")
args = parser.parse_args()

config = load_config(args.config) if args.config else {"agent": {}}
settings = config["agent"]
if args.orchestrator:
    settings["orchestrator"] = args.orchestrator

if args.query:
    results, state = run(args.query, {**settings, "show_steps": True})
    for rank, paper in enumerate(results, 1):
        rating = f"final {paper['rating']}/10, " if paper.get("rating") is not None else ""
        print(f"{rank:3}. ({rating}judge {paper['score']}/3) {paper['title']} ({paper['year']})  id={paper['corpus_id']}\n       {paper['reason']}")
    print("calls:", stats)
else:
    def evidence(paper):
        """The paper's own text, for benchmarks whose judge reads it (PaperFindingBench semantic questions)."""
        passages = " ... ".join(paper["snippets"])
        return f"{paper['title']}\n{paper['abstract']}" + (f"\nPassages: {passages}" if passages else "")

    with open(rel(config["queries"]), encoding="utf-8", newline="") as f:
        questions = list(csv.DictReader(f))[:args.limit]
    output = rel(config["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["query_id"] for line in open(output, encoding="utf-8")} if output.exists() else set()
    with open(output, "a", encoding="utf-8", newline="\n") as out:
        for question in questions:
            if question["query_id"] in done:
                continue
            started, calls_before = time.time(), dict(stats)
            try:
                results, state = run(question["query"], settings)
            except Exception as error:  # one bad question must not stop the run; it is retried next time
                print(f"{question['query_id']}: FAILED {str(error)[:200]}", flush=True)
                continue
            row = {"query_id": question["query_id"], "system": config["system"],
                   "results": [{"paper_id": p["corpus_id"], "evidence": evidence(p)} for p in results],
                   "seconds": round(time.time() - started, 1),
                   **{name: round(stats[name] - calls_before[name], 1) for name in
                      ("llm_calls", "asta_calls", "llm_seconds", "asta_seconds")},
                   "trace": state.trace,
                   # every candidate with its score (None = found but not judged), to see where answers get lost
                   "candidates": [[p["corpus_id"], p["score"]] for p in state.papers.values()]}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{question['query_id']}: {len(results)} papers in {row['seconds']}s", flush=True)
