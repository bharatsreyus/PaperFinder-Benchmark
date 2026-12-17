"""Compare our judge with GPT-4o on the same judge requests.

Usage:  python scripts/judge_agreement.py --config configs/judge_agreement.json

Inputs: the reference file from scripts/extract_judge_reference.py and the
judgements our judge gave for the sampled tasks (scripts/run_judge.py).

Reports, on the pairs both judges handled:
  * how often the 0-3 paper level is identical, and Cohen's kappa
    (plain and quadratically weighted);
  * 'perfectly relevant' (level 3) versus the rest, which is what the
    benchmark's recall is built on: agreement, kappa, and our judge's
    precision and recall against GPT-4o;
  * agreement on the individual criterion labels.

Writes results/<run_id>/{metrics.json, per_pair.csv, run_record.json} and
appends a line to results/experiments.csv.
"""
import argparse

from _common import REPO_ROOT, load_config, rel
from paperbench.agreement import agreement_report
from paperbench.io import read_jsonl
from paperbench.tracking import append_experiment_log, make_run_record, write_csv, write_json


def fmt(x):
    return "n/a" if x is None else f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    reference = {r["task_id"]: r for r in read_jsonl(rel(cfg["reference"]))}
    ours = {}
    for r in read_jsonl(rel(cfg["judgements"])):
        if r["task_id"] not in ours or not r.get("error"):
            ours[r["task_id"]] = r

    pairs, per_pair = [], []
    n_ours_failed = 0
    for tid, o in sorted(ours.items()):
        ref = reference.get(tid)
        if ref is None or ref["reference_level"] is None:
            continue
        if o.get("level") is None:
            n_ours_failed += 1
        else:
            pairs.append((ref, o))
        per_pair.append({"task_id": tid, "query_id": o["query_id"], "paper_id": o["paper_id"],
                         "gpt4o_level": ref["reference_level"],
                         "our_level": "" if o.get("level") is None else o["level"]})

    metrics = agreement_report(
        [(ref["reference_level"], o["level"]) for ref, o in pairs],
        [(ref["reference_criterion_levels"], o["criterion_levels"]) for ref, o in pairs],
    )
    judge_model = next(iter(ours.values()))["judge_model"] if ours else None
    metrics = {"reference_model": cfg.get("reference_model", "openai/gpt-4o-2024-11-20"),
               "judge_model": judge_model,
               "n_tasks_answered_by_our_judge": len(per_pair),
               "n_our_judge_failed": n_ours_failed, **metrics}

    out_dir = REPO_ROOT / "results" / cfg["run_id"]
    record = make_run_record(REPO_ROOT, cfg["run_id"], args.config, cfg, [cfg["reference"], cfg["judgements"]])
    write_json(out_dir / "metrics.json", metrics)
    write_csv(out_dir / "per_pair.csv", per_pair)
    write_json(out_dir / "run_record.json", record)
    append_experiment_log(REPO_ROOT / "results" / "experiments.csv", {
        "run_id": cfg["run_id"], "created_utc": record["created_utc"],
        "git_commit": record["git"]["commit"], "git_dirty": record["git"]["dirty"],
        "config": args.config, "benchmark": "paperfinding_judge_agreement", "system": judge_model,
        "n_scored": metrics["n_pairs"],
        "mean_score": round(metrics["perfect_vs_rest"]["agreement"], 4) if metrics["n_pairs"] else "",
        "by_type": (f"level_exact={fmt(metrics['level_exact_agreement'])}; "
                    f"kappa_perfect={fmt(metrics['perfect_vs_rest']['cohen_kappa'])}; "
                    f"weighted_kappa={fmt(metrics['level_weighted_kappa'])}") if metrics["n_pairs"] else "",
        "notes": cfg.get("notes", ""),
    })

    print(f"run {cfg['run_id']}: {judge_model} versus GPT-4o on {metrics['n_pairs']} pairs "
          f"({n_ours_failed} more where our judge gave no usable reply)")
    if metrics["n_pairs"]:
        p = metrics["perfect_vs_rest"]
        print(f"  same 0-3 level:            {fmt(metrics['level_exact_agreement'])}   "
              f"kappa {fmt(metrics['level_cohen_kappa'])}   weighted kappa {fmt(metrics['level_weighted_kappa'])}")
        print(f"  perfect vs rest agreement: {fmt(p['agreement'])}   kappa {fmt(p['cohen_kappa'])}   "
              f"precision {fmt(p['precision'])}   recall {fmt(p['recall'])}")
        print(f"  share called perfect:      GPT-4o {fmt(p['reference_rate'])}   ours {fmt(p['our_rate'])}")
        print(f"  criterion labels equal:    {fmt(metrics['criterion_label_agreement'])} "
              f"(n={metrics['n_criterion_labels']})")
        print("  confusion (rows GPT-4o 0-3, columns ours 0-3):")
        for row in metrics["level_confusion"]:
            print("   ", row)


if __name__ == "__main__":
    main()
