"""Clients: the only code that talks to the outside world.

    asta(tool, **args)   call one Asta Scientific Corpus tool (Semantic Scholar data)
    chat(messages, ...)  call the LLM (any OpenAI-compatible server, e.g. vLLM)

Every answer is cached in a small SQLite file, so a repeated call costs nothing
and reruns see exactly the same data. Failed calls are retried with a growing wait.

Settings come from environment variables:
    ASTA_API_KEY   Asta tool key (optional, but without it the rate limits are low)
    LLM_BASE_URL   e.g. http://127.0.0.1:8000/v1
    LLM_MODEL      model name the server expects
    LLM_API_KEY    only for hosted providers (HF_TOKEN is used if this is not set)
    LLM_EXTRA_BODY optional JSON added to every LLM request
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ASTA_URL = "https://asta-tools.allen.ai/mcp/v1"
CACHE_PATH = Path(os.environ.get("PF_CACHE", Path(__file__).resolve().parents[2] / ".cache" / "paperfinder.sqlite"))
MIN_SECONDS_BETWEEN_ASTA_CALLS = 0.15  # the Asta key allows 10 requests per second
MAX_TRIES = 3

_db = None
_db_lock = threading.Lock()  # LLM calls may run side by side, the cache file is shared
_last_asta_call = 0.0
_asta_lock = threading.Lock()
stats = {"asta_calls": 0, "llm_calls": 0, "cache_hits": 0, "asta_seconds": 0.0, "llm_seconds": 0.0}


def _cached(kind: str, request: dict, fetch):
    """Return the stored answer for this exact request, or fetch and store it."""
    global _db
    key = hashlib.sha256(json.dumps([kind, request], sort_keys=True).encode()).hexdigest()
    with _db_lock:
        if _db is None:
            CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            _db = sqlite3.connect(CACHE_PATH, check_same_thread=False)
            _db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT)")
        row = _db.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
    if row:
        stats["cache_hits"] += 1
        return json.loads(row[0])
    value = fetch()
    with _db_lock:
        _db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, json.dumps(value)))
        _db.commit()
    return value


def _post(url: str, body: dict, headers: dict, timeout: int = 30) -> str:
    """POST JSON and return the response text. Retries on rate limits and server errors."""
    data = json.dumps(body).encode()
    headers = {"Content-Type": "application/json", **headers}
    for attempt in range(MAX_TRIES):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=timeout) as response:
                lines = []
                for line in response:
                    line = line.decode()
                    if line.startswith("data: "):  # event stream: the answer is on this line, so stop
                        return line[6:]            # here and do not wait for the server to hang up
                    lines.append(line)
                return "".join(lines)
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise RuntimeError(f"{url} answered {error.code}: {error.read().decode()[:300]}") from error
            problem = f"HTTP {error.code}"
        except (urllib.error.URLError, TimeoutError) as error:
            problem = str(error)
        print(f"  retrying ({attempt + 1}/{MAX_TRIES}): {problem}", file=sys.stderr, flush=True)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"{url} kept failing after {MAX_TRIES} tries: {problem}")


def asta(tool: str, **args):
    """Call one Asta tool, e.g. asta("snippet_search", query="...", limit=20)."""
    def fetch():
        global _last_asta_call
        with _asta_lock:  # calls may come from several threads: space them out to respect the rate limit
            time.sleep(max(0.0, _last_asta_call + MIN_SECONDS_BETWEEN_ASTA_CALLS - time.time()))
            _last_asta_call = time.time()
        stats["asta_calls"] += 1
        headers = {"Accept": "application/json, text/event-stream"}
        if os.environ.get("ASTA_API_KEY"):
            headers["x-api-key"] = os.environ["ASTA_API_KEY"]
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": args}}
        started = time.time()
        for attempt in range(MAX_TRIES):  # Asta's own servers fail now and then: ask again before giving up
            result = json.loads(_post(ASTA_URL, body, headers))["result"]
            if not result.get("isError"):
                break
            time.sleep(2 ** attempt)
        stats["asta_seconds"] += time.time() - started  # summed over parallel calls
        if result.get("isError"):
            raise RuntimeError(f"Asta tool {tool} failed: {result['content'][0]['text'][:300]}")
        if "structuredContent" in result:
            return result["structuredContent"].get("result", result["structuredContent"])
        return json.loads(result["content"][0]["text"])

    return _cached("asta", {"tool": tool, "args": args}, fetch)


def chat(messages: list[dict], json_schema: dict | None = None, tools: list[dict] | None = None, max_tokens: int = 2000) -> dict:
    """Ask the LLM. Returns the assistant message: {"content": ..., "tool_calls": ...}.

    json_schema forces the answer to be JSON of that shape. tools lets the model pick a tool.
    """
    body = {"model": os.environ["LLM_MODEL"], "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    if json_schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": json_schema}}
    if tools:
        body["tools"] = tools
    body.update(json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")))  # e.g. switch a model's thinking mode off

    def fetch():
        stats["llm_calls"] += 1
        headers = {"Authorization": f"Bearer {os.environ.get('LLM_API_KEY') or os.environ.get('HF_TOKEN') or 'none'}"}
        started = time.time()
        text = _post(os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions", body, headers, timeout=600)
        stats["llm_seconds"] += time.time() - started
        choice = json.loads(text)["choices"][0]
        if not choice["message"].get("content") and not choice["message"].get("tool_calls"):
            raise RuntimeError(f"the model gave an empty answer (finish_reason={choice.get('finish_reason')}); "
                               "if it is a thinking model, switch thinking off with LLM_EXTRA_BODY or raise max_tokens")
        return choice["message"]

    return _cached("chat", body, fetch)


def chat_json(prompt: str, json_schema: dict, system: str = "You are a careful research librarian. Answer with JSON only.") -> dict:
    """Shortcut: one prompt in, one JSON object out."""
    message = chat([{"role": "system", "content": system}, {"role": "user", "content": prompt}], json_schema=json_schema)
    text = message["content"]
    return json.loads(text[text.index("{"):text.rindex("}") + 1])  # ignore any words around the JSON
