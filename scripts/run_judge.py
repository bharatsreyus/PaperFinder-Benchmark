"""Send judge tasks to an OpenAI-compatible endpoint and save the replies.

Usage:  python scripts/run_judge.py --config configs/judge_run_agreement.json

The endpoint is normally a vLLM server started by jobs/deltaai_judge.sbatch
on the same node, so no API key and no outside network are involved. The
script only uses the Python standard library.

It can be stopped and started again: tasks that already have a reply in the
output file are skipped. Environment variables override the config:
  JUDGE_BASE_URL   e.g. http://127.0.0.1:8000/v1
  JUDGE_LIMIT      only run the first N tasks (smoke test)

Writes  <out_judgements>                       one JSON line per task (reply text kept; not committed)
        results/<run_id>/judgement_levels.csv  query_id, paper_id, level (small; committed)
        results/<run_id>/judge_run_record.json code, config, data, model and counts
"""
import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from _common import REPO_ROOT, load_config, rel
from paperbench.io import read_jsonl
from paperbench.judge import judge_reply_to_level, parse_criterion_levels
from paperbench.tracking import make_run_record, write_csv, write_json


def http_json(url, payload=None, timeout=600):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ask(base_url, model, request_cfg, prompt, max_retries):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    payload.update({k: v for k, v in request_cfg.items() if k != "extra_body"})
    payload.update(request_cfg.get("extra_body", {}))
    last = None
    for attempt in range(max_retries + 1):
        try:
            out = http_json(base_url.rstrip("/") + "/chat/completions", payload)
            choice = out["choices"][0]
            return {"raw": choice["message"].get("content") or "",
                    "finish_reason": choice.get("finish_reason"),
                    "usage": out.get("usage"), "error": None}
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:500]
            last = f"HTTP {e.code}: {body}"
            if 400 <= e.code < 500 and e.code != 429:
                break  # e.g. the paper text is longer than the model's context; retrying will not help
        except Exception as e:  # connection reset, timeout, bad JSON
            last = repr(e)
        time.sleep(min(30, 2 ** attempt))
    return {"raw": "", "finish_reason": None, "usage": None, "error": last}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ep = cfg["endpoint"]
    base_url = os.environ.get("JUDGE_BASE_URL") or ep["base_url"]
    limit = int(os.environ["JUDGE_LIMIT"]) if os.environ.get("JUDGE_LIMIT") else cfg.get("limit")

    # Taken before anything is written, so our own output files do not make the tree look modified.
    record = make_run_record(REPO_ROOT, cfg["run_id"], args.config, cfg, [cfg["tasks"]])

    tasks = read_jsonl(rel(cfg["tasks"]))
    if limit:
        tasks = tasks[:limit]
    out_path = Path(rel(cfg["out_judgements"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out_path.exists():
        for row in read_jsonl(out_path):
            if not row.get("error"):
                done[row["task_id"]] = row
    todo = [t for t in tasks if t["task_id"] not in done]
    print(f"{len(tasks)} tasks, {len(tasks) - len(todo)} already done, {len(todo)} to run", flush=True)

    served = http_json(base_url.rstrip("/") + "/models", timeout=60)
    served_ids = [m.get("id") for m in served.get("data", [])]
    if ep["model"] not in served_ids:
        raise SystemExit(f"the server does not serve {ep['model']!r}; it serves {served_ids}")

    lock = threading.Lock()
    started = time.time()
    counts = {"ok": 0, "unparsed": 0, "error": 0}
    tokens = {"prompt_tokens": 0, "completion_tokens": 0}

    def work(task):
        r = ask(base_url, ep["model"], cfg.get("request", {}), task["prompt"], cfg.get("max_retries", 3))
        row = {"task_id": task["task_id"], "query_id": task["query_id"], "paper_id": task["paper_id"],
               "judge_model": ep["model"],
               "level": None if r["error"] else judge_reply_to_level(r["raw"], task["criteria"]),
               "criterion_levels": None if r["error"] else parse_criterion_levels(r["raw"]),
               **r}
        return row

    with open(out_path, "a", encoding="utf-8", newline="\n") as f, \
            ThreadPoolExecutor(max_workers=cfg.get("concurrency", 32)) as pool:
        futures = [pool.submit(work, t) for t in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            with lock:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            if row["error"]:
                counts["error"] += 1
            elif row["level"] is None:
                counts["unparsed"] += 1
            else:
                counts["ok"] += 1
                done[row["task_id"]] = row
            for k in tokens:
                tokens[k] += (row.get("usage") or {}).get(k, 0) or 0
            if i % 200 == 0 or i == len(futures):
                el = time.time() - started
                print(f"  {i}/{len(futures)} done in {el:.0f}s ({i / el:.1f}/s)  {counts}", flush=True)

    # final state of every task in this run (latest good reply wins)
    final = {}
    for row in read_jsonl(out_path):
        if row["task_id"] not in final or not row.get("error"):
            final[row["task_id"]] = row
    wanted = [final[t["task_id"]] for t in tasks if t["task_id"] in final]
    levels = [{"query_id": r["query_id"], "paper_id": r["paper_id"],
               "level": "" if r["level"] is None else r["level"],
               "status": "error" if r.get("error") else ("unparsed" if r["level"] is None else "ok")}
              for r in wanted]
    out_dir = REPO_ROOT / "results" / cfg["run_id"]
    write_csv(out_dir / "judgement_levels.csv", levels)
    try:
        version = http_json(base_url.rsplit("/v1", 1)[0] + "/version", timeout=30)
    except Exception:
        version = None
    record["judge"] = {
        "model": ep["model"], "base_url": base_url, "server_version": version,
        "served_models": served.get("data"),
        "n_tasks": len(tasks),
        "n_ok": sum(1 for r in levels if r["status"] == "ok"),
        "n_unparsed": sum(1 for r in levels if r["status"] == "unparsed"),
        "n_error": sum(1 for r in levels if r["status"] == "error"),
        "n_missing": len(tasks) - len(wanted),
        "this_invocation": {"ran": len(todo), **counts, **tokens, "seconds": round(time.time() - started, 1)},
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "limit": limit,
    }
    write_json(out_dir / "judge_run_record.json", record)
    j = record["judge"]
    print(f"judge run {cfg['run_id']}: {j['n_ok']} ok, {j['n_unparsed']} unparsed, "
          f"{j['n_error']} errors, {j['n_missing']} missing of {j['n_tasks']} tasks")


if __name__ == "__main__":
    main()
