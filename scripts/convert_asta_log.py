"""Convert Asta Paper Finder's published .eval log to the shared format.

Usage:  python scripts/convert_asta_log.py --config configs/convert_asta_paperfinding_test.json
"""
import argparse

from _common import load_config, rel
from paperbench.convert_asta import convert_sample, iter_eval_samples, read_eval_header
from paperbench.io import write_jsonl
from paperbench.tracking import write_csv, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    eval_path = rel(cfg["eval_log"])
    header = read_eval_header(eval_path)
    rows, official = [], []
    for sample in iter_eval_samples(eval_path):
        row, off = convert_sample(sample, cfg["system"], cfg.get("keep_evidence", True))
        rows.append(row)
        official.append(off)

    write_jsonl(rel(cfg["out_results"]), rows)
    write_csv(rel(cfg["out_official_scores"]), official)
    headline = {
        s["name"]: {k: v["value"] for k, v in s["metrics"].items()}
        for s in header.get("results", {}).get("scores", [])
    }
    write_json(rel(cfg["out_header_summary"]), {
        "task": header["eval"].get("task"),
        "created": header["eval"].get("created"),
        "solver": header.get("plan", {}).get("steps"),
        "official_metrics": headline,
        "model_usage": header.get("stats", {}).get("model_usage"),
    })
    errors = [o["query_id"] for o in official if o["parse_error"]]
    print(f"converted {len(rows)} queries -> {cfg['out_results']}")
    print(f"official metrics in log: {headline}")
    if errors:
        print(f"WARNING: {len(errors)} answers could not be parsed: {errors}")


if __name__ == "__main__":
    main()
