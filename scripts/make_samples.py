"""Pick the query samples for manual runs and create collection sheets.

Usage:  python scripts/make_samples.py --config configs/manual_samples.json

Sampling is stratified and uses a fixed seed, so the same config always
gives the same sample.
"""
import argparse
import random

from _common import load_config, rel
from paperbench.io import load_litsearch, load_paperfinding
from paperbench.tracking import write_csv, write_json


def stratified_sample(items_by_stratum: dict, quotas: dict, rng: random.Random) -> list[str]:
    chosen = []
    for stratum in sorted(quotas):
        pool = sorted(items_by_stratum.get(stratum, []))
        k = min(quotas[stratum], len(pool))
        chosen += rng.sample(pool, k)
    return chosen


def proportional_quotas(sizes: dict, total: int) -> dict:
    """Largest-remainder allocation of `total` across strata."""
    n = sum(sizes.values())
    raw = {s: total * c / n for s, c in sizes.items()}
    quotas = {s: int(v) for s, v in raw.items()}
    for s in sorted(raw, key=lambda s: raw[s] - quotas[s], reverse=True)[: total - sum(quotas.values())]:
        quotas[s] += 1
    return quotas


def sheet_rows(sample: list[tuple[str, str]], system: str, depth: int) -> list[dict]:
    rows = []
    for qid, query in sample:
        for rank in range(1, depth + 1):
            rows.append({"query_id": qid, "query": query if rank == 1 else "", "system": system,
                         "rank": rank, "title": "", "first_author": "", "year": "", "url": "", "notes": ""})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_dir = rel(cfg["out_dir"])
    manifest = {"seed": cfg["seed"], "depth": cfg["depth"], "samples": {}}

    # LitSearch: proportional across (inline/manual) x (specific/broad)
    ls = load_litsearch(rel(cfg["litsearch"]["dataset"]))
    strata = {}
    for qid, item in ls.items():
        src = "inline" if item["query_set"].startswith("inline") else "manual"
        strata.setdefault(f"{src}_{'specific' if item['specificity'] == 1 else 'broad'}", []).append(qid)
    quotas = proportional_quotas({s: len(v) for s, v in strata.items()}, cfg["litsearch"]["n"])
    chosen = stratified_sample(strata, quotas, random.Random(cfg["seed"]))
    sample = [(q, ls[q]["query"]) for q in sorted(chosen)]
    write_csv(out_dir / "litsearch_sample.csv", [{"query_id": q, "query": t} for q, t in sample])
    for system in cfg["litsearch"]["systems"]:
        write_csv(out_dir / f"collect_{system}_litsearch.csv", sheet_rows(sample, system, cfg["depth"]))
    manifest["samples"]["litsearch"] = {"n": len(sample), "quotas": quotas, "query_ids": [q for q, _ in sample]}

    # PaperFindingBench: fixed quotas per query type
    pf = load_paperfinding(rel(cfg["paperfinding"]["dataset"]), rel(cfg["paperfinding"]["normalizer"]))
    strata = {}
    for qid, item in pf.items():
        strata.setdefault(item["type"], []).append(qid)
    chosen = stratified_sample(strata, cfg["paperfinding"]["quotas"], random.Random(cfg["seed"]))
    sample = [(q, pf[q]["query"]) for q in sorted(chosen)]
    write_csv(out_dir / "paperfinding_sample.csv", [{"query_id": q, "query": t} for q, t in sample])
    for system in cfg["paperfinding"]["systems"]:
        write_csv(out_dir / f"collect_{system}_paperfinding.csv", sheet_rows(sample, system, cfg["depth"]))
    manifest["samples"]["paperfinding"] = {"n": len(sample), "quotas": cfg["paperfinding"]["quotas"],
                                           "query_ids": [q for q, _ in sample]}

    write_json(out_dir / "sample_manifest.json", manifest)
    for name, s in manifest["samples"].items():
        print(f"{name}: {s['n']} queries, quotas {s['quotas']}")
    print(f"sheets written to {cfg['out_dir']}")


if __name__ == "__main__":
    main()
