"""Check the LLM endpoint with a few tiny requests (a fraction of a cent in total).

Tries several ways of switching a model's thinking mode off and prints the setting that works.
Usage: python scripts/check_llm.py
"""
import json
import os
import urllib.error
import urllib.request

OPTIONS = [  # different providers use different switches
    {},
    {"chat_template_kwargs": {"enable_thinking": False}},
    {"reasoning": {"enabled": False}},
    {"reasoning": {"effort": "none"}},
    {"reasoning_effort": "none"},
    {"enable_thinking": False},
]
url = os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions"
headers = {"Content-Type": "application/json",
           "Authorization": f"Bearer {os.environ.get('LLM_API_KEY') or os.environ.get('HF_TOKEN') or 'none'}"}

for extra in OPTIONS:
    body = {"model": os.environ["LLM_MODEL"], "temperature": 0, "max_tokens": 200,
            "messages": [{"role": "user", "content": "Which is larger, 17 or 23? Answer with the number only."}], **extra}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), headers), timeout=120) as response:
            answer = json.loads(response.read())
    except urllib.error.HTTPError as error:
        print(f"REJECTED  {json.dumps(extra)}  (HTTP {error.code}: {error.read().decode()[:120]})")
        continue
    message, usage = answer["choices"][0]["message"], answer.get("usage", {})
    thinking = bool(message.get("reasoning") or message.get("reasoning_content"))
    print(f"{'THINKING ON ' if thinking else 'THINKING OFF'}  {json.dumps(extra)}  "
          f"answer={message.get('content')!r}  tokens used={usage.get('completion_tokens')}")
    if not thinking and message.get("content") and extra:
        print(f"\nUse this line:\nset LLM_EXTRA_BODY={json.dumps(extra, separators=(',', ':'))}")
        break
