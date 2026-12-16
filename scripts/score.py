"""Score a results file in the shared format against a benchmark.

Usage:  python scripts/score.py --config configs/score_asta_paperfinding_test.json

Writes results/<run_id>/{metrics.json, per_query.csv, run_record.json}
and appends one line to results/experiments.csv.
"""
import argparse
import csv
import sys

from _common import REPO_ROOT, load_config, rel
from paperbench.io import load_litsearch, load_paperfinding, read_results
from paperbench.scoring import score_litsearch, score_paperfinding
from paperbench.tracking import append_experiment_log, make_run_record, write_csv, write_json


def compare_with_official(rows, official_path, tolerance):
    """Compare our per-query scores with the official ones from the log."""
    with open(official_path, encoding="utf-8") as f:
        official = {r["query_id"]: float(r["official_score"]) for r in csv.DictReader(f)}
    diffs = []
    for r in rows:
        if r["query_id"] in official:
            d = abs(r["score"] - official[r["query_id"]])
            r["official_score"] = official[r["query_id"]]
            r["abs_diff"] = d
            diffs.append((d, r["query_id"]))
    mismatches = sorted([x for x in diffs if x[0] > tolerance], reverse=True)
    by_type = {}
    for r in rows:
        if "official_score" in r:
            by_type.setdefault(r["type"], []).append(r["official_score"])
    return {
        "n_compared": len(diffs),
        "tolerance": tolerance,
        "n_mismatches": len(mismatches),
        "max_abs_diff": max((d for d, _ in diffs), default=None),
        "mismatched_queries": [q for _, q in mismatches][:50],
        "official_mean_by_type": {t: sum(v) / len(v) for t, v in sorted(by_type.items())},
        "passed": len(mismatches) == 0 and len(diffs) > 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    results = read_results(rel(cfg["results"]))
    data_files = [cfg["results"]]
    if cfg["benchmark"] == "paperfinding":
        dataset = load_paperfinding(rel(cfg["dataset"]), rel(cfg["normalizer"]))
        data_files += [cfg["dataset"], cfg["normalizer"]]
        if cfg.get("only_answered"):
            dataset = {q: v for q, v in dataset.items() if q in results}
        if cfg.get("restrict_to_queries_in"):
            with open(rel(cfg["restrict_to_queries_in"]), encoding="utf-8-sig", newline="") as f:
                keep = {r["query_id"] for r in csv.DictReader(f)}
            dataset = {q: v for q, v in dataset.items() if q in keep}
            results = {q: v for q, v in results.items() if q in keep}
            data_files.append(cfg["restrict_to_queries_in"])
        rows, summary = score_paperfinding(results, dataset)
    elif cfg["benchmark"] == "litsearch":
        dataset = load_litsearch(rel(cfg["dataset"]))
        data_files += [cfg["dataset"]]
        rows, summary = score_litsearch(results, dataset, only_answered=cfg.get("only_answered", False))
    else:
        sys.exit(f"unknown benchmark: {cfg['benchmark']}")

    unknown = sorted(set(results) - set(dataset))
    if unknown:
        print(f"WARNING: {len(unknown)} query IDs in the results file are not in the benchmark: {unknown[:5]}")

    metrics = {"benchmark": cfg["benchmark"], "system": cfg["system"], **summary}
    if cfg.get("official_scores"):
        metrics["validation_against_official"] = compare_with_official(
            rows, rel(cfg["official_scores"]), cfg.get("tolerance", 1e-9))
        data_files.append(cfg["official_scores"])

    out_dir = REPO_ROOT / "results" / cfg["run_id"]
    record = make_run_record(REPO_ROOT, cfg["run_id"], args.config, cfg, data_files)
    write_json(out_dir / "metrics.json", metrics)
    write_csv(out_dir / "per_query.csv", rows)
    write_json(out_dir / "run_record.json", record)
    by = next(v for k, v in summary.items() if k.startswith("by_"))
    append_experiment_log(REPO_ROOT / "results" / "experiments.csv", {
        "run_id": cfg["run_id"], "created_utc": record["created_utc"],
        "git_commit": record["git"]["commit"], "git_dirty": record["git"]["dirty"],
        "config": args.config, "benchmark": cfg["benchmark"], "system": cfg["system"],
        "n_scored": summary["overall"]["n"],
        "mean_score": round(summary["overall"]["mean"], 4) if summary["overall"]["n"] else "",
        "by_type": "; ".join(f"{t}={s['mean']:.4f} (n={s['n']})" for t, s in by.items()),
        "notes": cfg.get("notes", ""),
    })

    print(f"run {cfg['run_id']}: {cfg['system']} on {cfg['benchmark']}")
    for t, s in by.items():
        print(f"  {t:10s} n={s['n']:4d}  mean={s['mean']:.4f}  zero-score={s['n_zero']}")
    o = summary["overall"]
    print(f"  {'overall':10s} n={o['n']:4d}  mean={o['mean']:.4f}")
    if summary.get("skipped_semantic_queries"):
        print(f"  skipped {summary['skipped_semantic_queries']} semantic queries (they need the AI judge)")
    v = metrics.get("validation_against_official")
    if v:
        print(f"  check against official scores: {'PASS' if v['passed'] else 'FAIL'} "
              f"({v['n_compared']} compared, {v['n_mismatches']} mismatches, max diff {v['max_abs_diff']})")
        if not v["passed"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
