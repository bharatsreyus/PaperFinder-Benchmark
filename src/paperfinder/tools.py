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
    "max_judged": 300,          # most papers the LLM may judge per question
    "judged_per_round": 100,    # most papers judged in one judging step, so later rounds keep some budget
    "parallel_llm_calls": 8,    # judging requests sent side by side
    "parallel_searches": 4,     # Asta searches sent side by side (the key allows 10 per second)
    "results_per_search": 30,   # papers asked from each search call
    "citation_seeds": 5,        # how many top papers get their citations followed
    "max_results": 100,         # longest list we return
    "short_list_for_known_paper": False,
    "metadata_tools": False,    # exact filters on venue, year, citation count and "cites this paper"  # return only the best few papers when the user wants one paper
    "published_before": "",     # e.g. "2024-06": ignore newer papers (benchmark fairness)
}


@dataclass
class State:
    query: str
    config: dict = field(default_factory=dict)
    analysis: dict = field(default_factory=dict)
    papers: dict = field(default_factory=dict)   # corpus ID -> paper record
    trace: list = field(default_factory=list)    # what each tool did, for the demo and for debugging
    round: int = 1                               # search round, for the coverage estimate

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
        "citations": 0, "sources": [], "snippets": [], "rank_score": 0.0, "score": None, "reason": "", "rounds": []})
    if state.round not in record["rounds"]:
        record["rounds"].append(state.round)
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


def _search(state: State, kind: str, query: str) -> list[dict]:
    """One search call. kind is "keyword" (titles and abstracts) or "snippet" (inside paper bodies)."""
    if kind == "keyword":
        return asta("search_papers_by_relevance", keyword=query, fields=PAPER_FIELDS,
                    limit=state.setting("results_per_search"), publication_date_range=_date_range(state))
    return asta("snippet_search", query=query, limit=state.setting("results_per_search"))["data"]


def _run_searches(state: State, searches: list[tuple[str, str]]) -> None:
    """Run (kind, query) searches side by side, then add their hits to the candidate pool in order."""
    with ThreadPoolExecutor(state.setting("parallel_searches")) as pool:
        all_hits = list(pool.map(lambda search: _search(state, *search), searches))
    for (kind, query), hits in zip(searches, all_hits):
        for rank, hit in enumerate(hits):
            if kind == "keyword":
                _add(state, hit, f"keyword: {query}", rank)
                continue
            _add(state, hit["paper"], f"snippet: {query}", rank, hit["snippet"]["text"])
            # Papers cited inside a matching passage are remembered: they are often relevant too.
            for mention in (hit["snippet"].get("annotations") or {}).get("refMentions") or []:
                if mention.get("matchedPaperCorpusId"):
                    cited = state.analysis.setdefault("cited_in_snippets", {})
                    cited[str(mention["matchedPaperCorpusId"])] = cited.get(str(mention["matchedPaperCorpusId"]), 0) + 1


def _fill_details(state: State, corpus_ids: list[str]) -> None:
    """Fetch title, abstract, year and venue for papers we only know by ID or title."""
    for start in range(0, len(corpus_ids), 100):
        batch = corpus_ids[start:start + 100]
        answers = asta("get_paper_batch", ids=[f"CorpusId:{i}" for i in batch], fields=PAPER_FIELDS)
        for corpus_id, paper in zip(batch, answers):  # answers come back in the order asked; a merged paper
            if paper:                                 # can carry a different ID, so match by position
                record = state.papers[corpus_id]
                record.update(title=paper.get("title") or record["title"], abstract=paper.get("abstract") or "",
                              year=paper.get("year"), venue=paper.get("venue") or "",
                              citations=paper.get("citationCount") or 0,
                              authors=[a["name"] for a in paper.get("authors") or []])


def _describe(paper: dict, number: int) -> str:
    text = paper["abstract"][:1200] or "(no abstract)"
    if paper["snippets"]:  # passages from inside the paper that matched a search: details abstracts leave out
        text += "\nPassages from the paper: " + " ... ".join(paper["snippets"])[:800]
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
    _run_searches(state, [("keyword", state.analysis["keyword_query"]), ("snippet", state.query)])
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


FILTERS_SCHEMA = {
    "type": "object",
    "properties": {
        "venues": {"type": "array", "items": {"type": "string"}},
        "cited_titles": {"type": "array", "items": {"type": "string"}},
        "min_citations": {"type": ["integer", "null"]},
        "min_authors": {"type": ["integer", "null"]},
        "topic": {"type": "string"},
    },
    "required": ["venues", "cited_titles", "min_citations", "min_authors", "topic"],
}
FILTER_FIELDS = PAPER_FIELDS + ",publicationVenue"


def search_with_filters(state: State) -> bool:
    """Questions that are really database lookups: papers citing given papers, by given authors,
    in given venues, with enough citations. Candidates come from citation lists and author lists,
    then exact filters keep only the papers that meet every condition. Returns False if the
    question has no such conditions, so the normal search runs instead."""
    wanted = state.analysis["filters"] = chat_json(f"""A user is looking for research papers. Fill in this form.

venues: venues the papers must be published in, each written both as its short name and its full
        name (for example "NeurIPS" and "Neural Information Processing Systems"), else [].
cited_titles: exact titles of papers that the wanted papers must cite, else [].
min_citations: the least number of citations the papers must have, else null.
min_authors: the least number of authors the papers must have, else null.
topic: what the papers must be about, if the user names a subject, else "".

Request: {state.query}""", FILTERS_SCHEMA)
    if not (wanted["cited_titles"] or wanted["venues"] or wanted["min_citations"]):
        return False
    pools = []
    for title in wanted["cited_titles"]:
        try:
            cited = asta("search_paper_by_title", title=title, fields="corpusId,title")
            citing = asta("get_citations", paper_id=f"CorpusId:{cited['corpusId']}", fields=FILTER_FIELDS,
                          limit=1000, publication_date_range=_date_range(state))
            pools.append({str(c["citingPaper"]["corpusId"]): c["citingPaper"] for c in citing if c["citingPaper"].get("corpusId")})
        except RuntimeError as error:
            state.log("search_with_filters", f"could not list papers citing {title!r}: {str(error)[:80]}")
    for name in state.analysis.get("authors", []):
        papers = {}
        for person in asta("search_authors_by_name", name=name, fields="name,paperCount", limit=3):
            for paper in asta("get_author_papers", author_id=person["authorId"], paper_fields=FILTER_FIELDS,
                              limit=1000, publication_date_range=_date_range(state)):
                papers[str(paper.get("corpusId"))] = paper
        pools.append(papers)
    if not pools and wanted["venues"]:  # only a venue (and a topic): search inside that venue
        hits = asta("search_papers_by_relevance", keyword=wanted["topic"] or state.analysis["keyword_query"],
                    fields=FILTER_FIELDS, limit=100, venues=",".join(wanted["venues"]),
                    publication_date_range=_date_range(state))
        pools.append({str(p["corpusId"]): p for p in hits if p.get("corpusId")})
    if not pools:
        return False
    candidates = {k: v for k, v in pools[0].items() if all(k in pool for pool in pools[1:])}

    def keep(paper):
        names = [paper.get("venue") or ""] + [(paper.get("publicationVenue") or {}).get("name") or ""]
        names += (paper.get("publicationVenue") or {}).get("alternate_names") or []
        names = [n.lower() for n in names if n]
        venue_ok = not wanted["venues"] or any(v.lower() in n or n == v.lower() for v in wanted["venues"] for n in names)
        cited_ok = (paper.get("citationCount") or 0) >= (wanted["min_citations"] or 0)
        authors_ok = len(paper.get("authors") or []) >= (wanted["min_authors"] or 0)
        return venue_ok and cited_ok and authors_ok

    matches = [p for p in candidates.values() if keep(p)]
    for paper in matches:
        _add(state, paper, "exact filters")
    state.analysis["type"] = "metadata"
    if wanted["topic"]:  # the filters are exact; only the subject still needs the judge
        judge_relevance(state)
    else:
        for paper in state.papers.values():
            paper.update(score=3, reason="meets every condition of the request")
    state.log("search_with_filters", f"{len(candidates)} candidates, {len(matches)} meet {wanted}")
    return True


QUERIES_SCHEMA = {"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
                  "required": ["queries"]}


def search_topic(state: State, queries: list[str] | None = None) -> None:
    """Search the topic with several phrasings, by keywords and inside paper bodies."""
    titles = []
    if not queries:
        titles = chat_json(f"""Name up to 5 existing research papers that you already know and that may be what
this request is looking for. Give only their exact titles. If you know none, return an empty list.

Request: {state.query}""", QUERIES_SCHEMA)["queries"][:5]
        queries = chat_json(f"""Write 4 different search queries to find papers for this request.
Make 2 short keyword queries using different terminology (synonyms, the field's own jargon)
and 2 full sentences describing what such a paper does, as it might appear in an abstract.

Request: {state.query}""", QUERIES_SCHEMA)["queries"][:5]
        queries.append(state.query)
    before = len(state.papers)
    searches = [("snippet", query) for query in queries]
    searches += [("keyword", query) for query in queries if len(query.split()) <= 8]  # keyword search suits short queries
    searches += [("keyword", title) for title in titles]  # a wrong guess is harmless: the judge filters it out
    if state.analysis.get("keyword_query") and not state.papers:  # first search of this question
        searches.append(("keyword", state.analysis["keyword_query"]))
    _run_searches(state, searches)
    state.log("search_topic", f"{len(queries)} queries, {len(titles)} known titles, {len(state.papers) - before} new candidates")


PICK_SCHEMA = {"type": "object", "properties": {"relevant": {"type": "array", "items": {"type": "integer"}}},
               "required": ["relevant"]}


def expand_citations(state: State) -> None:
    """Follow citations of the best papers, but keep only the ones made in a context that fits the request.

    Forward: newer papers citing the seed, shown to the LLM with the sentence in which they cite it.
    Backward: the seed's references, plus papers cited inside passages that matched our searches.
    """
    seeds = [p for p in state.relevant() if not p.get("expanded")][:state.setting("citation_seeds")]
    before = len(state.papers)

    def connected_papers(seed):
        """All papers linked to the seed by a citation, each with the text the LLM will see."""
        seed_id = f"CorpusId:{seed['corpus_id']}"
        options = []
        try:  # Asta fails on a few papers: skip that seed's links instead of failing the whole question
            for citation in asta("get_citations", paper_id=seed_id, fields="title,corpusId,year,contexts", limit=60,
                                 publication_date_range=_date_range(state)):
                sentence = (citation.get("contexts") or ["(citing sentence not available)"])[0][:300]
                options.append((citation["citingPaper"], f"{citation['citingPaper'].get('title')} | cites it here: {sentence}"))
            references = asta("get_paper", paper_id=seed_id, fields="references.corpusId,references.title").get("references") or []
            options += [(ref, f"{ref.get('title')} | is cited by it") for ref in references[:60]]
        except RuntimeError as error:
            state.log("expand_citations", f"skipped links of {seed['corpus_id']}: {str(error)[:80]}")
        return [(paper, text) for paper, text in options if paper.get("corpusId") and str(paper["corpusId"]) not in state.papers]

    def pick_relevant(seed, options):
        if not options:
            return []
        listing = "\n".join(f"[{n}] {text}" for n, (_, text) in enumerate(options))
        picked = chat_json(f"""A user wants: {state.query}

The paper "{seed['title']}" is a good answer. Below are papers connected to it by a citation.
Return the numbers of those likely to also be good answers. Judge by the title and, when given,
by the sentence in which the citation is made: a citation about an unrelated side point does not count.
Return an empty list if none fit.

{listing}""", PICK_SCHEMA)["relevant"]
        return [options[n][0] for n in picked if 0 <= n < len(options)]

    with ThreadPoolExecutor(state.setting("parallel_searches")) as pool:
        options_per_seed = list(pool.map(connected_papers, seeds))
        picked_per_seed = list(pool.map(pick_relevant, seeds, options_per_seed))
    for seed, picked in zip(seeds, picked_per_seed):
        seed["expanded"] = True
        for paper in picked:
            _add(state, paper, f"citation of {seed['corpus_id']}")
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
    waiting = [p for p in state.papers.values() if p["score"] is None]
    _fill_details(state, [p["corpus_id"] for p in waiting if not p["abstract"]])
    cutoff_year = int(state.setting("published_before")[:4] or 9999)  # snippet search has no date filter, so check here
    for paper in waiting:  # done before the budget is spent, so too-new papers do not use it up
        if (paper["year"] or 0) > cutoff_year:
            paper.update(score=0, reason="published after the cutoff date")
    used = sum(p["reason"] != "published after the cutoff date" for p in state.judged())
    budget = min(state.setting("judged_per_round"), state.setting("max_judged") - used)
    waiting = sorted((p for p in waiting if p["score"] is None), key=lambda p: -p["rank_score"])[:max(budget, 0)]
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
Give a reason of at most 15 words. Use the text shown and also what you already know about the paper.
The text is just an abstract (sometimes missing) and a few passages: when a paper fits the subject and
the text does not say whether a detailed condition holds, assume it probably does and give 2, not 1.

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


RATE_SCHEMA = {
    "type": "object",
    "properties": {"judgements": {"type": "array", "items": {
        "type": "object",
        "properties": {"number": {"type": "integer"}, "reason": {"type": "string"}, "score": {"type": "integer"}},
        "required": ["number", "reason", "score"]}}},
    "required": ["judgements"],
}


def estimate_coverage(state: State) -> dict:
    """Capture-recapture: how complete is the set of relevant papers after the latest search round?

    The papers found before this round are a first "catch", the relevant papers this round found
    are a second one. If the second catch is mostly papers we already had, few are left to find.
    Chapman's estimator gives the total number of relevant papers; coverage = found / estimated total.
    """
    relevant = state.relevant()
    before = {p["corpus_id"] for p in relevant if min(p["rounds"]) < state.round}
    now = {p["corpus_id"] for p in relevant if state.round in p["rounds"]}
    both = len(before & now)
    found = len(before | now)
    total = (len(before) + 1) * (len(now) + 1) / (both + 1) - 1
    coverage = min(1.0, found / total) if total > 0 else 1.0
    result = {"round": state.round, "found": found, "estimated_total": round(total, 1), "coverage": round(coverage, 2)}
    state.analysis.setdefault("coverage", []).append(result)
    state.log("estimate_coverage", f"round {state.round}: {found} relevant found, about {total:.0f} exist, "
                                   f"coverage {coverage:.0%}")
    return result


def finish(state: State) -> list[dict]:
    """The final ranked list: the LLM compares the best candidates side by side, the rest follow by score."""
    if state.analysis.get("type") == "metadata":
        results = state.relevant(min_score=3) or state.relevant()
    else:
        results = state.relevant()
        near_misses = sorted((p for p in state.judged() if p["score"] == 1), key=lambda p: -p["rank_score"])
        top = results[:20]
        top += near_misses[:30 - len(top)]  # the first judge is strict, so strong search hits get a second chance
        if len(top) > 1:  # scores 0-3 leave many ties, so one more LLM call compares the best candidates
            listing = "\n\n".join(_describe(paper, number) for number, paper in enumerate(top))
            answer = chat_json(f"""A user wants: {state.query}

Rate how likely each paper below is the one the user is looking for, from 0 to 10.
Compare the papers with each other and use the whole scale: give 9 or 10 only to the few best.
Check every detail of the request. You may also use what you already know about a paper.
Rate a paper that does what is asked above surveys and above papers that only mention it.
For each paper give its number, a reason of at most 8 words, and the score. Rate all {len(top)} papers.

{listing}""", RATE_SCHEMA)
            ratings = {j["number"]: j["score"] for j in answer["judgements"]}
            for n, paper in enumerate(top):
                paper["rating"] = ratings.get(n, 0)
            order = sorted(range(len(top)), key=lambda n: -ratings.get(n, 0))  # ties keep the earlier order
            state.log("rank", f"LLM rated the best {len(top)} candidates side by side (0-10); top 5: "
                              + "; ".join(f"{top[n]['rating']}/10 {top[n]['title'][:50]}" for n in order[:5]))
            results = [top[n] for n in order] + results[20:]
    if state.setting("short_list_for_known_paper") and state.analysis.get("type") == "known_paper":
        # Benchmarks like PaperFindingBench count every extra paper against us: keep only the clear matches.
        results = [p for p in results[:3] if p.get("rating", 0) >= 9] or results[:1]
    results = results[:state.setting("max_results")]
    state.log("finish", f"{len(results)} papers returned out of {len(state.papers)} candidates")
    return results
