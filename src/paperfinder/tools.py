"""The tools: each one is a plain function that reads and updates one State.

    analyze             understand the question (type, filters, criteria)
    find_known_paper    the user wants one specific paper
    search_by_metadata  the user names authors
    search_topic        the user describes a topic
    expand_citations    follow citations of the best papers, keeping only relevant ones
    judge_relevance     LLM scores each candidate 0 to 3
    check_gaps          LLM proposes queries for criteria not yet covered
    finish              rank and return the final list

The fixed router and the LLM agent (agent.py) both call these same functions.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .clients import asta, chat_json

PAPER_FIELDS = "title,corpusId,abstract,year,venue,citationCount,authors"
DEFAULTS = {
    "max_judged": 240,          # most papers the LLM may judge per question
    "judged_per_round": 80,     # most papers judged in one judging step, so later rounds keep some budget
    "parallel_llm_calls": 8,    # judging requests sent side by side
    "results_per_search": 30,   # papers asked from each search call
    "citation_seeds": 5,        # how many top papers get their citations followed
    "max_results": 100,         # longest list we return
    "published_before": "",     # e.g. "2024-06": ignore newer papers (benchmark fairness)
}


@dataclass
class State:
    query: str
    config: dict = field(default_factory=dict)
    analysis: dict = field(default_factory=dict)
    papers: dict = field(default_factory=dict)   # corpus ID -> paper record
    trace: list = field(default_factory=list)    # what each tool did, for the demo and for debugging

    def setting(self, name):
        return self.config.get(name, DEFAULTS[name])

    def judged(self):
        return [p for p in self.papers.values() if p["score"] is not None]

    def relevant(self, min_score=2):
        best_first = sorted(self.judged(), key=lambda p: (p["score"], p["rank_score"]), reverse=True)
        return [p for p in best_first if p["score"] >= min_score]

    def log(self, tool, note):
        self.trace.append({"tool": tool, "note": note})
        if self.config.get("show_steps"):
            print(f"  [{tool}] {note}", flush=True)


# ---------------------------------------------------------------- helpers

def _add(state: State, paper: dict, source: str, rank: int = 0, snippet: str = "") -> None:
    """Add one found paper to the candidate pool, or strengthen it if already there."""
    if not paper or not paper.get("corpusId"):
        return
    corpus_id = str(paper["corpusId"])
    record = state.papers.setdefault(corpus_id, {
        "corpus_id": corpus_id, "title": "", "abstract": "", "year": None, "venue": "", "authors": [],
        "citations": 0, "sources": [], "snippets": [], "rank_score": 0.0, "score": None, "reason": ""})
    record["title"] = record["title"] or paper.get("title") or ""
    record["abstract"] = record["abstract"] or paper.get("abstract") or ""
    record["year"] = record["year"] or paper.get("year")
    record["venue"] = record["venue"] or paper.get("venue") or ""
    record["citations"] = record["citations"] or paper.get("citationCount") or 0
    if not record["authors"]:
        record["authors"] = [a["name"] if isinstance(a, dict) else a for a in paper.get("authors") or []]
    if source not in record["sources"]:
        record["sources"].append(source)
    if snippet and len(record["snippets"]) < 2:
        record["snippets"].append(snippet[:500])
    record["rank_score"] += 1 / (60 + rank)  # reciprocal rank fusion: found early and often = high


def _date_range(state: State) -> str:
    """Publication date filter in Asta's "start:end" form, from the question and the config."""
    start = state.analysis.get("year_from") or ""
    end = state.setting("published_before") or state.analysis.get("year_to") or ""
    return f"{start}:{end}" if start or end else ""


def _keyword_search(state: State, query: str, source: str) -> None:
    papers = asta("search_papers_by_relevance", keyword=query, fields=PAPER_FIELDS,
                  limit=state.setting("results_per_search"), publication_date_range=_date_range(state))
    for rank, paper in enumerate(papers):
        _add(state, paper, source, rank)


def _snippet_search(state: State, query: str, source: str) -> None:
    """Search inside paper bodies. Papers cited inside a matching passage are remembered too."""
    args = {"query": query, "limit": state.setting("results_per_search")}
    if state.setting("published_before"):
        args["inserted_before"] = state.setting("published_before")
    for rank, hit in enumerate(asta("snippet_search", **args)["data"]):
        _add(state, hit["paper"], source, rank, hit["snippet"]["text"])
        for mention in (hit["snippet"].get("annotations") or {}).get("refMentions") or []:
            cited = mention.get("matchedPaperCorpusId")
            if cited:
                state.analysis.setdefault("cited_in_snippets", {}).setdefault(str(cited), 0)
                state.analysis["cited_in_snippets"][str(cited)] += 1


def _fill_details(state: State, corpus_ids: list[str]) -> None:
    """Fetch title, abstract, year and venue for papers we only know by ID or title."""
    for start in range(0, len(corpus_ids), 100):
        batch = corpus_ids[start:start + 100]
        for paper in asta("get_paper_batch", ids=[f"CorpusId:{i}" for i in batch], fields=PAPER_FIELDS):
            if paper:
                record = state.papers[str(paper["corpusId"])]
                record.update(title=paper.get("title") or record["title"], abstract=paper.get("abstract") or "",
                              year=paper.get("year"), venue=paper.get("venue") or "",
                              citations=paper.get("citationCount") or 0,
                              authors=[a["name"] for a in paper.get("authors") or []])


def _describe(paper: dict, number: int) -> str:
    text = paper["abstract"][:1200] or " ... ".join(paper["snippets"])[:800] or "(no abstract)"
    authors = ", ".join(paper["authors"][:6])
    return f"[{number}] {paper['title']} ({paper['year']}, {paper['venue'] or 'venue unknown'}; {authors})\n{text}"


# ---------------------------------------------------------------- tools

ANALYSIS_SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"enum": ["known_paper", "metadata", "topic"]},
        "title_guess": {"type": "string"},
        "authors": {"type": "array", "items": {"type": "string"}},
        "year_from": {"type": ["integer", "null"]},
        "year_to": {"type": ["integer", "null"]},
        "keyword_query": {"type": "string"},
        "criteria": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["type", "title_guess", "authors", "year_from", "year_to", "keyword_query", "criteria"],
}


def analyze(state: State) -> None:
    """One LLM call that turns the free-text question into a small form the other tools read."""
    state.analysis = chat_json(f"""A user is looking for research papers. Fill in this form about their request.

type: "known_paper" if they want one specific paper they half remember, "metadata" if they name authors,
      "topic" if they want papers about a subject.
title_guess: for known_paper, your best guess of the paper's exact title. Otherwise "".
authors: author names mentioned, else [].
year_from, year_to: publication year limits if stated, else null.
keyword_query: 3 to 8 keywords for a search engine.
criteria: 1 to 4 short conditions a paper must meet, taken only from what the user wrote.
          Do not add conditions the user did not ask for. Read terms broadly, the way a researcher
          would (for example "large language models" includes BERT-style pre-trained models).

Request: {state.query}""", ANALYSIS_SCHEMA)
    state.log("analyze", f"type={state.analysis['type']}, criteria={state.analysis['criteria']}")


def find_known_paper(state: State) -> None:
    """Three tries at one specific paper: exact title match, keyword search, snippet search."""
    for title in {state.analysis.get("title_guess"), state.query[:200]} - {"", None}:
        try:
            _add(state, asta("search_paper_by_title", title=title, fields=PAPER_FIELDS), "title_match")
        except RuntimeError:
            pass  # no paper with that title
    _keyword_search(state, state.analysis["keyword_query"], "keyword")
    _snippet_search(state, state.query, "snippet")
    state.log("find_known_paper", f"{len(state.papers)} candidates")


def search_by_metadata(state: State) -> None:
    """List the papers of each named author. With several authors, keep papers they share."""
    per_author = []
    for name in state.analysis.get("authors", []):
        people = asta("search_authors_by_name", name=name, fields="name,paperCount", limit=10)
        people = sorted(people, key=lambda a: a.get("paperCount") or 0, reverse=True)[:3]  # name clashes: keep the busiest
        papers = {}
        for person in people:
            for paper in asta("get_author_papers", author_id=person["authorId"], paper_fields=PAPER_FIELDS,
                              limit=500, publication_date_range=_date_range(state)):
                papers[str(paper.get("corpusId"))] = paper
        per_author.append(papers)
    if not per_author:
        return state.log("search_by_metadata", "no author named")
    shared = set.intersection(*(set(p) for p in per_author))
    chosen = shared or set.union(*(set(p) for p in per_author))
    for papers in per_author:
        for corpus_id in chosen & set(papers):
            _add(state, papers[corpus_id], "author")
    state.log("search_by_metadata", f"{len(chosen)} papers by {state.analysis['authors']}")


QUERIES_SCHEMA = {"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
                  "required": ["queries"]}


def search_topic(state: State, queries: list[str] | None = None) -> None:
    """Search the topic with several phrasings, by keywords and inside paper bodies."""
    if not queries:
        queries = chat_json(f"""Write 4 different search queries to find papers for this request.
Make 2 short keyword queries using different terminology (synonyms, the field's own jargon)
and 2 full sentences describing what such a paper does, as it might appear in an abstract.

Request: {state.query}""", QUERIES_SCHEMA)["queries"][:5]
        queries.append(state.query)
    before = len(state.papers)
    for query in queries:
        if len(query.split()) <= 8:
            _keyword_search(state, query, f"keyword: {query}")
        _snippet_search(state, query, f"snippet: {query}")
    state.log("search_topic", f"{len(queries)} queries, {len(state.papers) - before} new candidates")


PICK_SCHEMA = {"type": "object", "properties": {"relevant": {"type": "array", "items": {"type": "integer"}}},
               "required": ["relevant"]}


def expand_citations(state: State) -> None:
    """Follow citations of the best papers, but keep only the ones made in a context that fits the request.

    Forward: newer papers citing the seed, shown to the LLM with the sentence in which they cite it.
    Backward: the seed's references, plus papers cited inside passages that matched our searches.
    """
    seeds = [p for p in state.relevant() if not p.get("expanded")][:state.setting("citation_seeds")]
    before = len(state.papers)
    for seed in seeds:
        seed["expanded"] = True
        seed_id = f"CorpusId:{seed['corpus_id']}"
        options = []  # (paper, text shown to the LLM)
        for citation in asta("get_citations", paper_id=seed_id, fields="title,corpusId,year,contexts", limit=60,
                             publication_date_range=_date_range(state)):
            sentence = (citation.get("contexts") or ["(citing sentence not available)"])[0][:300]
            options.append((citation["citingPaper"], f"{citation['citingPaper'].get('title')} | cites it here: {sentence}"))
        references = asta("get_paper", paper_id=seed_id, fields="references.corpusId,references.title").get("references") or []
        options += [(ref, f"{ref.get('title')} | is cited by it") for ref in references[:60]]
        options = [(paper, text) for paper, text in options if paper.get("corpusId") and str(paper["corpusId"]) not in state.papers]
        if not options:
            continue
        listing = "\n".join(f"[{n}] {text}" for n, (_, text) in enumerate(options))
        picked = chat_json(f"""A user wants: {state.query}

The paper "{seed['title']}" is a good answer. Below are papers connected to it by a citation.
Return the numbers of those likely to also be good answers. Judge by the title and, when given,
by the sentence in which the citation is made: a citation about an unrelated side point does not count.
Return an empty list if none fit.

{listing}""", PICK_SCHEMA)["relevant"]
        for number in picked:
            if 0 <= number < len(options):
                _add(state, options[number][0], f"citation of {seed['corpus_id']}")
    for corpus_id, count in state.analysis.get("cited_in_snippets", {}).items():
        if count >= 2:  # cited in two or more passages that matched the request
            _add(state, {"corpusId": corpus_id}, "cited in matching passages")
    state.log("expand_citations", f"{len(seeds)} seeds, {len(state.papers) - before} new candidates")


JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"judgements": {"type": "array", "items": {
        "type": "object",
        "properties": {"number": {"type": "integer"}, "score": {"type": "integer"}, "reason": {"type": "string"}},
        "required": ["number", "score", "reason"]}}},
    "required": ["judgements"],
}


def judge_relevance(state: State, batch_size: int = 8) -> None:
    """LLM scores the not-yet-judged candidates, strongest search hits first, within the budget."""
    budget = min(state.setting("judged_per_round"), state.setting("max_judged") - len(state.judged()))
    waiting = sorted((p for p in state.papers.values() if p["score"] is None), key=lambda p: -p["rank_score"])[:max(budget, 0)]
    _fill_details(state, [p["corpus_id"] for p in waiting if not p["abstract"]])
    criteria = "\n".join(f"- {c}" for c in state.analysis.get("criteria", []))

    def judge_batch(batch):
        listing = "\n\n".join(_describe(paper, number) for number, paper in enumerate(batch))
        answer = chat_json(f"""A user wants: {state.query}

Conditions a good answer must meet (including any author, venue or year the user asked for):
{criteria}

Score each paper below:
3 = exactly what the user wants, meets every condition
2 = clearly relevant, meets most conditions
1 = related to the subject but not what was asked
0 = not relevant
Give a reason of at most 15 words. Judge only from the text shown.

{listing}""", JUDGE_SCHEMA)
        for judgement in answer["judgements"]:
            if 0 <= judgement["number"] < len(batch):
                batch[judgement["number"]].update(score=max(0, min(3, judgement["score"])), reason=judgement["reason"])
        for paper in batch:
            if paper["score"] is None:
                paper.update(score=0, reason="not judged by the model")

    batches = [waiting[start:start + batch_size] for start in range(0, len(waiting), batch_size)]
    with ThreadPoolExecutor(state.setting("parallel_llm_calls")) as pool:
        list(pool.map(judge_batch, batches))
    state.log("judge_relevance", f"judged {len(waiting)}, relevant so far {len(state.relevant())}")


def check_gaps(state: State) -> list[str]:
    """Ask the LLM which conditions the papers found so far do not cover. Returns new queries (maybe none)."""
    found = "\n".join(f"- {p['title']}" for p in state.relevant()[:25]) or "(nothing relevant yet)"
    queries = chat_json(f"""A user wants: {state.query}

Relevant papers found so far:
{found}

Is an important part of the request still poorly covered, or is there a different terminology
that other research communities would use for it? If so write up to 3 new search queries that
would find the missing papers. If the list already covers the request well, return no queries.""", QUERIES_SCHEMA)["queries"][:3]
    state.log("check_gaps", f"new queries: {queries}")
    return queries


def finish(state: State) -> list[dict]:
    """The final ranked list: best score first, then how strongly the searches agreed on the paper."""
    kind = state.analysis.get("type")
    if kind == "known_paper":
        results = state.relevant(min_score=3)[:3] or state.relevant()[:1]
    elif kind == "metadata":
        results = state.relevant(min_score=3) or state.relevant()
    else:
        results = state.relevant()
    results = results[:state.setting("max_results")]
    state.log("finish", f"{len(results)} papers returned out of {len(state.papers)} candidates")
    return results
