"""Check that every Asta tool the agent needs answers from this machine.

    python scripts/smoke_test.py

Prints one line per check. Needs the ASTA_API_KEY environment variable.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from paperfinder.clients import asta, stats  # noqa: E402

LORA = "CorpusId:235458009"  # "LoRA: Low-Rank Adaptation of Large Language Models"
PAPER_FIELDS = "title,corpusId,year,venue,citationCount"


def check(name, call, describe):
    print(f"...   {name}", flush=True)
    try:
        print(f"OK    {name}: {describe(call())}", flush=True)
    except Exception as error:  # keep going so one failure does not hide the others
        print(f"FAIL  {name}: {str(error)[:200]}", flush=True)


def share_with_citing_sentence(citations):
    with_sentence = sum(1 for c in citations if c.get("contexts"))
    example = next((c["contexts"][0][:120] for c in citations if c.get("contexts")), "none")
    return f"{with_sentence} of {len(citations)} citations carry the citing sentence. Example: {example}"


print("ASTA_API_KEY is", "set" if os.environ.get("ASTA_API_KEY") else "NOT set (calls will be slow or fail)")
check("title search", lambda: asta("search_paper_by_title", title="Attention is all you need", fields=PAPER_FIELDS),
      lambda r: f"{r['title']} (corpus ID {r['corpusId']})")
check("keyword search", lambda: asta("search_papers_by_relevance", keyword="low-rank adaptation of language models", fields=PAPER_FIELDS, limit=5),
      lambda r: f"{len(r)} papers, first: {r[0]['title']}")
check("snippet search", lambda: asta("snippet_search", query="fine-tuning with low-rank weight updates", limit=5),
      lambda r: f"answer keys {list(r)[:5] if isinstance(r, dict) else type(r).__name__}, text: {str(r)[:300]}")
check("author search", lambda: asta("search_authors_by_name", name="Yoav Goldberg", fields="name,paperCount", limit=3),
      lambda r: f"{len(r)} authors, first: {r[0]}")
check("author papers", lambda: asta("get_author_papers", author_id="2157840220", paper_fields=PAPER_FIELDS, limit=5),
      lambda r: f"{len(r)} papers, first: {str(r[0])[:150]}")
check("citations (newer papers citing LoRA)", lambda: asta("get_citations", paper_id=LORA, fields="title,corpusId,contexts,intents", limit=100),
      share_with_citing_sentence)
check("references (older papers LoRA cites)", lambda: asta("get_paper", paper_id=LORA, fields="title,references.corpusId,references.title"),
      lambda r: f"{len(r['references'])} references, first: {r['references'][0]}")
check("paper details in bulk", lambda: asta("get_paper_batch", ids=[LORA], fields=PAPER_FIELDS + ",abstract"),
      lambda r: f"{len(r)} paper, abstract starts: {r[0]['abstract'][:80]}")
print("calls made:", stats)
