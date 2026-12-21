"""Two ways to run the same tools.

    run_router  the code decides the order (like Asta Paper Finder)
    run_agent   the LLM decides the next tool after each step (like PaperQA2)

Both return (results, state). Choose one with config["orchestrator"].
"""
from __future__ import annotations

from . import tools
from .clients import chat_json
from .tools import State


def run_router(query: str, config: dict) -> tuple[list[dict], State]:
    state = State(query, config)
    tools.analyze(state)
    if state.setting("metadata_tools") and tools.search_with_filters(state):
        return tools.finish(state), state
    kind = state.analysis["type"]
    if kind == "known_paper":
        tools.find_known_paper(state)
        tools.judge_relevance(state)
    elif kind == "metadata":
        tools.search_by_metadata(state)
        tools.judge_relevance(state)
    if kind != "metadata" or not state.relevant():  # "which paper did X" questions need the topic search too
        tools.search_topic(state)
        tools.judge_relevance(state)
        for _ in range(config.get("rounds", 2) - 1):
            state.round += 1
            if config.get("use_citations", True):
                tools.expand_citations(state)
            if config.get("use_gap_check", True):
                new_queries = tools.check_gaps(state)
                if new_queries:
                    tools.search_topic(state, new_queries)
            tools.judge_relevance(state)
            # Part 3: with a coverage target, keep searching until the estimate says little is left to find.
            target = config.get("coverage_target")
            if target and tools.estimate_coverage(state)["coverage"] >= target:
                break
    return tools.finish(state), state


MENU = {
    "find_known_paper": "Look for one specific paper by title match, keywords and passages.",
    "search_by_metadata": "List papers by the authors named in the request.",
    "search_topic": "Search a topic. Put your own search queries in `queries`, or leave it empty for automatic ones.",
    "expand_citations": "Follow citations of the best papers found so far. Useful once a few relevant papers exist.",
    "finish": "Stop and return the relevant papers. Use when new steps stop finding relevant papers.",
}
DECISION_SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "tool": {"enum": list(MENU)},
                   "queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["reason", "tool", "queries"],
}


def run_agent(query: str, config: dict) -> tuple[list[dict], State]:
    state = State(query, config)
    tools.analyze(state)
    history = []
    for step in range(config.get("max_steps", 8)):
        relevant = state.relevant()
        summary = "\n".join(f"- ({p['score']}) {p['title']}" for p in relevant[:15]) or "(none yet)"
        decision = chat_json(f"""You are finding research papers for a user. Choose the next tool.

Request: {query}
What we understood: {state.analysis}

Tools:
{chr(10).join(f"- {name}: {text}" for name, text in MENU.items())}

Steps taken so far: {history or "none"}
Candidates found: {len(state.papers)}, judged: {len(state.judged())} of at most {state.setting("max_judged")}
Relevant papers so far ({len(relevant)}), best first:
{summary}

Usual recipe: search first, follow citations once you have relevant papers, search again with
new wording if part of the request is not covered, then finish. Do not repeat a step that found nothing new.""",
                             DECISION_SCHEMA)
        tool = decision["tool"]
        if tool == "finish" or history[-2:] == [tool, tool]:  # asked to stop, or stuck repeating itself
            break
        if tool == "search_topic":
            tools.search_topic(state, decision["queries"])
        else:
            getattr(tools, tool)(state)
        tools.judge_relevance(state)
        history.append(tool)
        state.log("agent", f"step {step + 1}: {tool} because {decision['reason']}")
    return tools.finish(state), state


def run(query: str, config: dict) -> tuple[list[dict], State]:
    return (run_agent if config.get("orchestrator") == "agent" else run_router)(query, config)
