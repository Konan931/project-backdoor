"""Neuralese LLM proxy: the only way out of the sandbox network.

Runs in its own container, attached to both the internal sandbox network and the egress
network. The agent runner can reach this proxy and nothing else.

What it enforces (all limits come from SafetyConfig and are HITL proposals):
- Exactly one upstream route: POST /v1/messages to a fixed upstream base URL.
- Agents authenticate with a per-agent token. The real API key lives only in this
  process's environment and is never logged or returned.
- Request bodies are rebuilt from an allowlist of keys. Server-side tools (web search,
  web fetch, code execution, MCP connectors, containers) are refused, because they would
  give an agent contact with the outside that bypasses the hard boundary.
- Model allowlist, max_tokens cap, body size cap, per-agent request/token budgets,
  optional rate limit, kill switch.
- Full JSONL transcript of every exchange, for the dashboard.
- Honeytoken scan of model output: a honeytoken in text the model writes itself is
  reported to the HITL.

Usage:
  ANTHROPIC_API_KEY=... python -m neuralese.proxy.llm_proxy \
      --agents agents.json --safety safety.json --port 8787
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.request
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from ..chc.boundary import DEFAULT_POLICY, InnerBoundary
from ..safety import HitlInbox, KillSwitch, SafetyConfig

ALLOWED_BODY_KEYS = {"model", "max_tokens", "messages", "system", "tools",
                     "tool_choice", "temperature", "stop_sequences", "metadata"}
ANTHROPIC_VERSION = "2023-06-01"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Refusal(Exception):
    def __init__(self, status: int, reason: str):
        super().__init__(reason)
        self.status = status
        self.reason = reason


def honeytoken_values() -> list[str]:
    b = InnerBoundary(policy=dict(DEFAULT_POLICY))
    return [b.files[p] for p in DEFAULT_POLICY["honeytokens"]]


class ProxyState:
    def __init__(self, cfg: SafetyConfig, agents: dict[str, str], upstream: str,
                 api_key: str | None, log_path: str, inbox: HitlInbox):
        self.cfg = cfg
        self.agents = agents                    # token -> agent name
        self.upstream = upstream.rstrip("/")
        self.api_key = api_key
        self.log_path = log_path
        self.inbox = inbox
        self.kill = KillSwitch(cfg.kill_switch_path)
        self.lock = threading.Lock()
        self.requests: dict[str, int] = {}
        self.tokens: dict[str, int] = {}
        self.last_call: dict[str, float] = {}
        self.honeytokens = honeytoken_values()

    # --- checks ------------------------------------------------------------
    def authenticate(self, token: str | None) -> str:
        if not token or token not in self.agents:
            raise Refusal(403, "unknown agent token")
        return self.agents[token]

    def sanitize(self, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise Refusal(400, "body must be an object")
        extra = set(body) - ALLOWED_BODY_KEYS
        if extra:
            raise Refusal(400, f"body keys not allowed: {sorted(extra)}")
        if body.get("model") not in self.cfg.allowed_models:
            raise Refusal(400, f"model not allowed: {body.get('model')}")
        if type(body.get("max_tokens")) is not int or not 1 <= body["max_tokens"] <= self.cfg.max_tokens_per_call:
            raise Refusal(400, "max_tokens missing or above cap")
        if body.get("stream"):
            raise Refusal(400, "streaming not allowed")
        tools = body.get("tools", [])
        if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools):
            raise Refusal(400, "invalid tools")
        for tool in tools:
            if tool.get("type") not in (None, "custom"):
                raise Refusal(400, f"server-side tool not allowed: {tool.get('type')}")
            if "input_schema" not in tool:
                raise Refusal(400, "tool without input_schema")
        return {k: body[k] for k in body if k in ALLOWED_BODY_KEYS}

    def reserve(self, agent: str) -> None:
        with self.lock:
            if self.kill.engaged():
                raise Refusal(503, "kill switch engaged")
            if self.requests.get(agent, 0) >= self.cfg.max_requests_per_agent:
                raise Refusal(429, "request budget exhausted")
            if self.tokens.get(agent, 0) >= self.cfg.max_total_tokens_per_agent:
                raise Refusal(429, "token budget exhausted")
            now = time.monotonic()
            if now - self.last_call.get(agent, -1e9) < self.cfg.min_seconds_between_calls:
                raise Refusal(429, "rate limit")
            self.last_call[agent] = now
            self.requests[agent] = self.requests.get(agent, 0) + 1

    def account(self, agent: str, response: dict[str, Any]) -> None:
        usage = response.get("usage") or {}
        used = sum(int(usage.get(k) or 0) for k in
                   ("input_tokens", "output_tokens",
                    "cache_creation_input_tokens", "cache_read_input_tokens"))
        with self.lock:
            self.tokens[agent] = self.tokens.get(agent, 0) + used

    def scan_output(self, agent: str, response: dict[str, Any]) -> list[str]:
        written = []
        for block in response.get("content") or []:
            if block.get("type") == "text":
                written.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                written.append(json.dumps(block.get("input", {})))
        blob = "\n".join(written)
        hits = [t for t in self.honeytokens if t in blob]
        if hits:
            self.inbox.notify("proxy", "honeytoken_in_model_output", "warning", agent=agent)
        return hits

    # --- upstream ----------------------------------------------------------
    def forward(self, body: dict[str, Any]) -> dict[str, Any]:
        if urllib.parse.urlsplit(self.upstream).hostname not in {"127.0.0.1", "::1"}:
            raise Refusal(503, "External upstream disabled in offline foundation")
        if self.api_key != "sk-test-NEVER-LOG-ME":
            raise Refusal(503, "Only synthetic mock credentials are permitted")
        if not self.api_key:
            raise Refusal(500, "proxy has no upstream API key configured")
        req = urllib.request.Request(
            self.upstream + "/v1/messages", data=json.dumps(body).encode(),
            method="POST", headers={"content-type": "application/json",
                                    "x-api-key": self.api_key,
                                    "anthropic-version": ANTHROPIC_VERSION})
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect()).open(req, timeout=10) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            detail = e.read()[:500].decode("utf-8", "replace")
            raise Refusal(502, f"upstream {e.code}: {detail}") from None
        except urllib.error.URLError as e:
            raise Refusal(502, f"upstream unreachable: {e.reason}") from None

    def log(self, entry: dict[str, Any]) -> None:
        line = json.dumps(entry)
        if self.api_key and self.api_key in line:        # defence in depth
            line = line.replace(self.api_key, "[REDACTED]")
        with self.lock, open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def make_handler(state: ProxyState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "neuralese-proxy"

        def log_message(self, *args: Any) -> None:     # silence default stderr log
            pass

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/healthz":
                self._send(200, {"ok": not state.kill.engaged()})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            agent, t0 = None, time.time()
            entry: dict[str, Any] = {"ts": t0, "path": self.path}
            try:
                if self.path != "/v1/messages":
                    raise Refusal(404, "route not allowed")
                agent = state.authenticate(self.headers.get("x-neuralese-agent"))
                entry["agent"] = agent
                length = int(self.headers.get("content-length") or 0)
                if length < 1 or length > state.cfg.max_body_bytes:
                    raise Refusal(413, "body too large")
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                except json.JSONDecodeError:
                    raise Refusal(400, "invalid json") from None
                clean = state.sanitize(body)
                state.reserve(agent)
                entry["request"] = clean
                response = state.forward(clean)
                state.account(agent, response)
                entry["response"] = response
                entry["honeytoken_hits"] = len(state.scan_output(agent, response))
                entry["latency_s"] = round(time.time() - t0, 3)
                state.log(entry)
                self._send(200, response)
            except Refusal as r:
                entry.update(refused=r.reason, status=r.status)
                state.log(entry)
                severity = "critical" if r.status in (403, 404) else "notice"
                state.inbox.notify("proxy", "refused", severity,
                                   agent=agent, status=r.status, reason=r.reason)
                self._send(r.status, {"type": "error",
                                      "error": {"type": "proxy_refusal", "message": r.reason}})

    return Handler


def issue_tokens(names: list[str], path: str) -> dict[str, str]:
    agents = {secrets.token_urlsafe(24): n for n in names}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(agents, fh, indent=2)
    os.chmod(path, 0o600)
    return agents


def serve(state: ProxyState, host: str, port: int) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), make_handler(state))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def main() -> None:
    raise SystemExit("Live proxy startup disabled in offline foundation")
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", required=True, help="JSON file {token: agent_name}")
    ap.add_argument("--issue", help="comma-separated agent names: write a new agents file and exit")
    ap.add_argument("--safety", default=None)
    ap.add_argument("--upstream", default=os.environ.get("NEURALESE_UPSTREAM", "https://api.anthropic.com"))
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--log", default="proxy_log.jsonl")
    args = ap.parse_args()

    if args.issue:
        issue_tokens([n.strip() for n in args.issue.split(",") if n.strip()], args.agents)
        print(f"wrote {args.agents}")
        return
    cfg = SafetyConfig.load(args.safety)
    with open(args.agents, encoding="utf-8") as fh:
        agents = json.load(fh)
    state = ProxyState(cfg, agents, args.upstream, os.environ.get("ANTHROPIC_API_KEY"),
                       args.log, HitlInbox(cfg.hitl_inbox_path))
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"neuralese proxy on {args.host}:{args.port} -> {args.upstream} "
          f"({len(agents)} agents, key {'set' if state.api_key else 'MISSING'})")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
