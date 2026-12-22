"""A small local web page for the Paper Finder agent.

    python scripts/serve.py                      then open http://127.0.0.1:8000
    python scripts/serve.py --config configs/agent_litsearch_dev.json --port 8000

Type a request, watch the agent's steps as they happen, and get the ranked papers with links.
It runs the same agent, settings and cache as scripts/run_agent.py, so a question asked before
(with the same config) is answered from the cache in about a second. Only reachable from this computer.
"""
import argparse
import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from _common import load_config
from paperfinder import tools
from paperfinder.agent import run

PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Paper Finder</title>
<style>
 body { font-family: system-ui, sans-serif; max-width: 860px; margin: 2em auto; padding: 0 1em; color: #222; }
 textarea { width: 100%; height: 4.5em; font: inherit; padding: .5em; box-sizing: border-box; }
 button { font: inherit; padding: .4em 1.2em; margin-top: .5em; }
 #steps { background: #f4f4f4; padding: .6em .9em; font-family: monospace; font-size: .85em; white-space: pre-wrap; }
 #steps:empty { display: none; }
 ol li { margin-bottom: .7em; }
 .meta { color: #666; font-size: .9em; }
</style></head><body>
<h1>Paper Finder</h1>
<p>Describe the papers you are looking for.</p>
<textarea id="q"></textarea><br>
<button id="go">Find papers</button> <span id="status" class="meta"></span>
<h3>Steps</h3><div id="steps"></div>
<h3>Papers</h3><ol id="papers"></ol>
<script>
const $ = id => document.getElementById(id);
$("go").onclick = () => {
  const q = $("q").value.trim();
  if (!q) return;
  $("steps").textContent = ""; $("papers").textContent = ""; $("status").textContent = "searching...";
  $("go").disabled = true;
  const source = new EventSource("/run?q=" + encodeURIComponent(q));
  source.addEventListener("step", e => { const s = JSON.parse(e.data);
    $("steps").textContent += "[" + s.tool + "] " + s.note + "\\n"; });
  source.addEventListener("result", e => {
    for (const p of JSON.parse(e.data)) {
      const li = document.createElement("li");
      const a = document.createElement("a");
      a.href = "https://api.semanticscholar.org/CorpusId:" + encodeURIComponent(p.corpus_id);
      a.target = "_blank"; a.textContent = p.title;
      const meta = document.createElement("div"); meta.className = "meta";
      meta.textContent = (p.year || "") + (p.rating == null ? "" : " · final rating " + p.rating + "/10")
        + " · judge score " + p.score + "/3 · " + p.reason;
      li.append(a, meta); $("papers").append(li);
    }
    $("status").textContent = "done"; $("go").disabled = false; source.close(); });
  source.addEventListener("failed", e => {
    $("status").textContent = "failed: " + JSON.parse(e.data); $("go").disabled = false; source.close(); });
};
</script></body></html>"""

# Let a request see the agent's steps as they happen: State.log also calls config["on_step"] if given.
_log = tools.State.log


def _log_and_report(state, tool, note):
    _log(state, tool, note)
    if state.config.get("on_step"):
        state.config["on_step"](tool, note)


tools.State.log = _log_and_report


class Handler(BaseHTTPRequestHandler):
    settings = {}

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif url.path == "/run":
            self.stream(parse_qs(url.query).get("q", [""])[0].strip())
        else:
            self.send_error(404)

    def stream(self, query):
        """Run the agent in a thread and send its steps, then the results, as server-sent events."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        events = queue.Queue()

        def work():
            try:
                config = {**self.settings, "on_step": lambda tool, note: events.put(("step", {"tool": tool, "note": note}))}
                results, _ = run(query, config)
                events.put(("result", [{"corpus_id": p["corpus_id"], "title": p["title"], "year": p["year"],
                                        "score": p["score"], "rating": p.get("rating"), "reason": p["reason"]} for p in results]))
            except Exception as error:  # shown on the page instead of breaking the connection
                events.put(("failed", str(error)[:300]))

        threading.Thread(target=work, daemon=True).start()
        while True:
            kind, data = events.get()
            self.wfile.write(f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode())
            self.wfile.flush()
            if kind != "step":
                return

    def log_message(self, *args):  # keep the terminal quiet
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/agent_litsearch_dev.json", help="agent settings (the demo cache uses this one)")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    Handler.settings = load_config(args.config)["agent"]
    print(f"Paper Finder: open http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
