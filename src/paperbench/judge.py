"""The relevance judge for PaperFindingBench semantic queries.

This reproduces the official AstaBench judging step
(astabench 0.5.4, astabench/evals/paper_finder/relevance.py) with the judge
model swapped: the official grader is openai/gpt-4o-2024-11-20, ours is an
open model served on DeltaAI. Everything else is kept the same:

  * the prompt text is copied verbatim;
  * one request per (query, returned paper);
  * each criterion gets "Perfectly Relevant" (3), "Somewhat Relevant" (1) or
    "Not Relevant" (0);
  * paper score = min(1, sum(weight * level / 3)), mapped to a 0-3 level with
    the official thresholds (<=0.25 -> 0, <=0.67 -> 1, <=0.99 -> 2, else 3);
  * a reply that cannot be parsed, or that misses a criterion, means the
    paper is left out of the judgements (the official scorer does the same).

Note on the prompt: the official code fills the `{criteria}` slot with the
Python repr of a dict holding the paper text, the criteria and the paper id
(not with the criteria alone). We do the same so the judge sees exactly the
text GPT-4o saw.
"""
from __future__ import annotations

import json

OFFICIAL_GRADER = "openai/gpt-4o-2024-11-20"

# Verbatim from astabench 0.5.4 (relevance_criteria_judgement_prompt_with_relevant_snippets_after).
JUDGE_PROMPT = """
Judge how relevant the following paper is to each of the provided criteria. For each criterion, consider its entire description when making your judgement.

For each criterion, provide the following outputs:
- `relevance` (str): one of "Perfectly Relevant", "Somewhat Relevant", "Not Relevant".
- `relevant_snippet` (str | null): a snippet from the document that best show the relevance of the paper to the criterion. To be clear, copy EXACT text ONLY. Choose one short text span that best shows the relevance in a concrete and specific way, up to 20 words. ONLY IF NECESSARY, you can add another few-words-long span (e.g. for coreference, disambiguation, necessary context), separated by ` ... `. If relevance is "Not Relevant" output null. The snippet may contain citations, but make sure to only take snippets that directly show the relevance of this paper. 

Also provide another field `relevance_summary` (str): a short summary explanation of how the paper is relevant to the criteria in general. null if it is not relevant to any of the criteria.
- This should be short but convey the most useful and specific information for a user skimming a list of papers, up to 30 words.
- No need to mention which are perfectly relevant, somewhat relevant, or not relevant. Just provide new information that was not mentioned in the criteria.
- Start with perfectly relevant ones, include a specific and interesting detail about what matches them. Then go on to somewhat relevant ones, saying why it is close but not a perfect match. No need to add extra info for not relevant ones.
- Start with actionable info. Instead of saying "The paper uses X to...", just say "Uses X to...".

Output a JSON:
- top-level key `criteria`. Under it, for every criterion name (exactly as given in the provided criteria), there should be an object containing two fields: `relevance` and `relevant_snippet`.
- top-level key `relevance_summary` with string value or null.

Criteria:
```
{criteria}
```"""  # noqa: E501

CRITERION_LEVELS = {"Perfectly Relevant": 3, "Somewhat Relevant": 1, "Not Relevant": 0}
# "Highly Relevant" (2) exists in the official code table but the official
# reply schema rejects it, so a reply using it is a failed judgement there too.

LEVEL_NAMES = {
    0: "not_relevant_papers",
    1: "somewhat_relevant_papers",
    2: "highly_relevant_papers",
    3: "perfectly_relevant_papers",
}
PERFECT = 3


def format_criteria(criteria: list[dict]) -> str:
    return json.dumps([{"name": c["name"], "description": c["description"]} for c in criteria], indent=2)


def build_prompt(paper_id: str, markdown: str, criteria: list[dict]) -> str:
    """The exact text the official scorer sends for one paper."""
    doc_text = {"document": markdown, "criteria": format_criteria(criteria), "doc_id": paper_id}
    return JUDGE_PROMPT.format(criteria=doc_text)


def extract_json(response: str):
    """Same tolerant JSON extraction as astabench.evals.utils.extract_json_from_response."""
    start = response.find("{")
    end = response.rfind("}") + 1
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(response[start:end])
    except json.JSONDecodeError:
        try:
            return json.loads(response[start + 1:end - 1])
        except json.JSONDecodeError:
            return None


def parse_criterion_levels(response: str) -> dict[str, int] | None:
    """Return {criterion name: level} from a judge reply, or None if the reply is unusable.

    Mirrors the official pydantic check: there must be a `criteria` object,
    each entry must carry a `relevance` that is one of the three allowed
    labels and a `relevant_snippet` key, and `relevance_summary` must be present.
    Underscores in criterion names are turned into spaces, as in the official code.
    """
    data = extract_json(response or "")
    if not isinstance(data, dict) or "relevance_summary" not in data:
        return None
    if data["relevance_summary"] is not None and not isinstance(data["relevance_summary"], str):
        return None
    crit = data.get("criteria")
    if not isinstance(crit, dict):
        return None
    out = {}
    for name, value in crit.items():
        if not isinstance(value, dict) or "relevant_snippet" not in value:
            return None
        snippet = value["relevant_snippet"]
        if snippet is not None and not isinstance(snippet, str):
            return None
        if value.get("relevance") not in CRITERION_LEVELS:
            return None
        out[str(name).replace("_", " ")] = CRITERION_LEVELS[value["relevance"]]
    return out


def relevance_score(criteria: list[dict], levels: dict[str, int]) -> float:
    weights = {c["name"]: c["weight"] for c in criteria}
    score = 0.0
    for name, level in levels.items():
        score += weights[name] * level / 3  # KeyError on an unknown name, as in the official code
    return min(1.0, score)


def to_0_3(score: float) -> int:
    if score <= 0.25:
        return 0
    if score <= 0.67:
        return 1
    if score <= 0.99:
        return 2
    return 3


def judge_reply_to_level(response: str, criteria: list[dict]) -> int | None:
    """0-3 relevance of one paper from the judge's reply; None means 'not judged'."""
    levels = parse_criterion_levels(response)
    if levels is None:
        return None
    if any(c["name"] not in levels for c in criteria):
        return None
    try:
        return to_0_3(relevance_score(criteria, levels))
    except KeyError:
        return None
