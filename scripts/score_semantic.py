"""Score the semantic PaperFindingBench queries from judge output.

Usage:  python scripts/score_semantic.py --config configs/score_asta_paperfinding_sample_semantic.json

Needs the results file (shared format), the benchmark files and the
judgements written by scripts/run_judge.py for those results.

Writes results/<run_id>/{metrics.json, per_query.csv, run_record.json}
and appends one line to results/experiments.csv.

If `official_scores` is given (Ai2's own per-query scores for the same
results, graded by GPT-4o with their private cache), the two are shown side
by side. They are not expected to be identical: the judge model differs.
"""
import argparse
import csv
from statistics import mean

from _common import REPO_ROOT, load_config, rel
from paperbench.io import load_paperfinding, read_jsonl, read_results
from paperbench.semantic import score_paperfinding_semantic
from paperbench.tracking import append_experiment_log, make_run_record, write_csv, write_json


def pearson(xs, ys):
    if len(xs) < 3:
        return None
    mx, my = mean(xs), mean(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / (sxx * syy) ** 0.5 if sxx and syy else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    results = read_results(rel(cfg["results"]))
    dataset = load_paperfinding(rel(cfg["dataset"]), rel(cfg["normalizer"]))
    data_files = [cfg["results"], cfg["dataset"], cfg["normalizer"], cfg["judgements"]]
    dataset = {q: v for q, v in dataset.items() if v["type"] == "semantic"}
    if cfg.get("only_answered"):
        dataset = {q: v for q, v in dataset.items() if q in results}
    if cfg.get("restrict_to_queries_in"):
        with open(rel(cfg["restrict_to_queries_in"]), encoding="utf-8-sig", newline="") as f:
            keep = {r["query_id"] for r in csv.DictReader(f)}
        dataset = {q: v for q, v in dataset.items() if q in keep}
        data_files.append(cfg["restrict_to_queries_in"])

    judged: dict[str, dict[str, int]] = {}
    judge_models = set()
    for r in read_jsonl(rel(cfg["judgements"])):
        if r.get("error") or r.get("level") is None:
            continue
        judged.setdefault(r["query_id"], {})[r["paper_id"]] = r["level"]
        judge_models.add(r.get("judge_model"))

    rows, summary = score_paperfinding_semantic(results, dataset, judged)
    metrics = {"benchmark": "paperfinding_semantic", "system": cfg["system"],
               "judge_models": sorted(m for m in judge_models if m), **summary,
               "n_papers_not_judged": sum(r["n_not_judged"] for r in rows),
               "n_papers_judged": sum(r["n_judged"] for r in rows)}

    if cfg.get("official_scores"):
        with open(rel(cfg["official_scores"]), encoding="utf-8") as f:
            official = {r["query_id"]: r for r in csv.DictReader(f)}
        both = []
        for r in rows:
            o = official.get(r["query_id"])
            if o and o["official_score"] != "":
                r["official_score"] = float(o["official_score"])
                r["official_n_perfect"] = o.get("official_n_relevant", "")
                both.append(r)
        if both:
            metrics["compared_with_official"] = {
                "n": len(both),
                "our_mean": mean(r["score"] for r in both),
                "official_mean": mean(r["official_score"] for r in both),
                "mean_abs_diff": mean(abs(r["score"] - r["official_score"]) for r in both),
                "pearson_r": pearson([r["score"] for r in both], [r["official_score"] for r in both]),
            }
        data_files.append(cfg["official_scores"])

    out_dir = REPO_ROOT / "results" / cfg["run_id"]
    record = make_run_record(REPO_ROOT, cfg["run_id"], args.config, cfg, data_files)
    write_json(out_dir / "metrics.json", metrics)
    write_csv(out_dir / "per_query.csv", rows)
    write_json(out_dir / "run_record.json", record)
    o = summary["overall"]
    append_experiment_log(REPO_ROOT / "results" / "experiments.csv", {
        "run_id": cfg["run_id"], "created_utc": record["created_utc"],
        "git_commit": record["git"]["commit"], "git_dirty": record["git"]["dirty"],
        "config": args.config, "benchmark": "paperfinding_semantic", "system": cfg["system"],
        "n_scored": o["n"], "mean_score": round(o["mean"], 4) if o["n"] else "",
        "by_type": f"semantic={o['mean']:.4f} (n={o['n']}); judge={'+'.join(metrics['judge_models'])}" if o["n"] else "",
        "notes": cfg.get("notes", ""),
    })

    print(f"run {cfg['run_id']}: {cfg['system']} on PaperFindingBench semantic queries")
    if o["n"]:
        print(f"  semantic   n={o['n']:4d}  mean={o['mean']:.4f}  zero-score={o['n_zero']}  "
              f"unanswered={o['n_unanswered']}")
    print(f"  judge: {', '.join(metrics['judge_models']) or 'none'}; "
          f"{metrics['n_papers_judged']} papers judged, {metrics['n_papers_not_judged']} without a usable judgement")
    c = metrics.get("compared_with_official")
    if c:
        r = "n/a" if c["pearson_r"] is None else f"{c['pearson_r']:.3f}"
        print(f"  same {c['n']} queries: ours {c['our_mean']:.4f}, Ai2 with GPT-4o {c['official_mean']:.4f}, "
              f"mean abs diff {c['mean_abs_diff']:.4f}, correlation {r}")


if __name__ == "__main__":
    main()
