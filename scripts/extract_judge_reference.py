"""Pull the official GPT-4o judge calls out of an AstaBench `.eval` log.

Usage:  python scripts/extract_judge_reference.py --config configs/judge_reference_asta_test.json

Ai2's log of the Asta run stores every judge request that was not served
from their private cache: the exact prompt and GPT-4o's reply. This script
writes them as a reference file and draws a seeded sample of them as judge
tasks, so our open judge can be asked the very same questions and compared
with GPT-4o (scripts/judge_agreement.py).

Outputs go under data/converted/ (not committed: they derive from gated data).
"""
import argparse
import ast
import json
import random
import re
import zipfile

from _common import load_config, rel
from paperbench.io import write_jsonl
from paperbench.judge import OFFICIAL_GRADER, build_prompt, judge_reply_to_level, parse_criterion_levels

DOC_ID_RE = re.compile(r"'doc_id': '([^']*)'\}\s*```\s*$")
DOC_RE = re.compile(r"\{'document': (.*), 'criteria': '\[", re.S)


def message_text(content, attachments):
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    if isinstance(content, str) and content.startswith("attachment://"):
        return attachments[content[len("attachment://"):]]
    return content


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    grader = cfg.get("grader_model", OFFICIAL_GRADER).split("/")[-1]

    rows, seen = [], set()
    n_calls = n_unparsed = n_prompt_mismatch = 0
    with zipfile.ZipFile(rel(cfg["eval_log"])) as z:
        for name in sorted(z.namelist()):
            if not (name.startswith("samples/semantic_") and name.endswith(".json")):
                continue
            sample = json.loads(z.read(name))
            qid = sample["id"]
            criteria = json.loads(sample["target"])["relevance_criteria"]
            att = sample.get("attachments", {})
            for ev in sample["events"]:
                if ev.get("event") != "model" or grader not in ev.get("model", ""):
                    continue
                n_calls += 1
                prompt = message_text(ev["input"][0]["content"], att)
                choices = ev["output"].get("choices") or []
                reply = message_text(choices[0]["message"]["content"], att) if choices else ""
                m = DOC_ID_RE.search(prompt)
                if not m:
                    n_unparsed += 1
                    continue
                pid = m.group(1)
                task_id = f"{qid}::{pid}"
                if task_id in seen:
                    continue
                seen.add(task_id)
                rows.append({
                    "task_id": task_id, "query_id": qid, "paper_id": pid, "criteria": criteria,
                    "prompt": prompt,
                    "reference_model": ev["model"],
                    "reference_raw": reply,
                    "reference_criterion_levels": parse_criterion_levels(reply),
                    "reference_level": judge_reply_to_level(reply, criteria),
                })
                # self-check: our prompt builder must give back the logged prompt
                d = DOC_RE.search(prompt)
                if d:
                    try:
                        doc = ast.literal_eval(d.group(1))  # a Python string literal from repr()
                        if build_prompt(pid, doc, criteria) != prompt:
                            n_prompt_mismatch += 1
                    except Exception:
                        n_prompt_mismatch += 1
                else:
                    n_prompt_mismatch += 1

    write_jsonl(rel(cfg["out_reference"]), rows)
    usable = [r for r in rows if r["reference_level"] is not None]
    print(f"{n_calls} judge calls in the log, {len(rows)} distinct (query, paper) pairs, "
          f"{len(usable)} with a usable GPT-4o judgement, {n_unparsed} prompts without a paper id")
    print(f"prompt builder check: {len(rows) - n_prompt_mismatch} of {len(rows)} logged prompts reproduced exactly")
    dist = {}
    for r in usable:
        dist[r["reference_level"]] = dist.get(r["reference_level"], 0) + 1
    print("GPT-4o level counts (0-3):", dict(sorted(dist.items())))

    s = cfg.get("sample")
    if s:
        rng = random.Random(s["seed"])
        pool = sorted(usable, key=lambda r: r["task_id"])
        picked = rng.sample(pool, min(s["n"], len(pool)))
        tasks = [{k: r[k] for k in ("task_id", "query_id", "paper_id", "criteria", "prompt")} for r in picked]
        write_jsonl(rel(s["out_tasks"]), tasks)
        print(f"wrote {len(tasks)} agreement tasks (seed {s['seed']}) to {s['out_tasks']}")


if __name__ == "__main__":
    main()
