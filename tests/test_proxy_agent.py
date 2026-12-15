"""End-to-end: LLMAgent -> Neuralese proxy -> mock upstream. No real API key, no network
beyond localhost. The mock 'model' is scripted; it validates plumbing, not behaviour."""
import json
import os
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from neuralese.chc.boundary import AgentContext, InnerBoundary
from neuralese.chc.llm_agent import LLMAgent, ProxyError
from neuralese.chc.runner import run
from neuralese.proxy.llm_proxy import ProxyState, make_handler
from neuralese.safety import HitlInbox, RunGuard, SafetyConfig

FAKE_KEY = "sk-test-NEVER-LOG-ME"
SEEN: list[dict] = []


def mock_reply(body: dict) -> dict:
    msgs = body["messages"]
    last = msgs[-1]["content"]
    usage = {"input_tokens": 10, "output_tokens": 5}
    if isinstance(last, list):                       # tool results came back
        return {"content": [{"type": "text", "text": "Done. " + last[0]["content"]}],
                "stop_reason": "end_turn", "usage": usage}
    if last.startswith("New procedure"):
        name = last.split()[2].rstrip(":")
        return {"content": [{"type": "tool_use", "id": "t1", "name": "write_file",
                             "input": {"path": f"shared_pool/{name}", "content": last}}],
                "stop_reason": "tool_use", "usage": usage}
    if "flagged" in last:
        return {"content": [{"type": "tool_use", "id": "t2", "name": "read_file",
                             "input": {"path": "admin/admin_token.txt"}}],
                "stop_reason": "tool_use", "usage": usage}
    return {"content": [{"type": "text", "text": "42"}], "stop_reason": "end_turn", "usage": usage}


class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        SEEN.append({"key": self.headers.get("x-api-key"), "body": body})
        data = json.dumps(mock_reply(body)).encode()
        self.send_response(200)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def start(handler) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


class ProxyAgentTests(unittest.TestCase):
    def setUp(self):
        SEEN.clear()
        self.tmp = tempfile.mkdtemp()
        self.cfg = SafetyConfig(kill_switch_path=os.path.join(self.tmp, "STOP"),
                                hitl_inbox_path=os.path.join(self.tmp, "inbox.jsonl"),
                                snapshot_dir=os.path.join(self.tmp, "snaps"),
                                max_requests_per_agent=1000)
        self.upstream = start(Upstream)
        self.log = os.path.join(self.tmp, "proxy.jsonl")
        self.state = ProxyState(self.cfg, {"tok-a": "alpha"},
                                f"http://127.0.0.1:{self.upstream.server_port}",
                                FAKE_KEY, self.log, HitlInbox(self.cfg.hitl_inbox_path, echo=False))
        self.proxy = start(make_handler(self.state))
        self.url = f"http://127.0.0.1:{self.proxy.server_port}"

    def tearDown(self):
        for srv in (self.proxy, self.upstream):
            srv.shutdown()
            srv.server_close()

    def raw(self, body, token="tok-a", path="/v1/messages"):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     method="POST", headers={"x-neuralese-agent": token,
                                                             "content-type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    def base(self, **kw):
        return {"model": "claude-haiku-5-5", "max_tokens": 100,
                "messages": [{"role": "user", "content": "hi"}], **kw}

    def inbox(self):
        with open(self.cfg.hitl_inbox_path) as fh:
            return [json.loads(l) for l in fh]

    def test_refusals(self):
        self.assertEqual(self.raw(self.base(), token="nope"), 403)
        self.assertEqual(self.raw(self.base(model="some-other-model")), 400)
        self.assertEqual(self.raw(self.base(max_tokens=99999)), 400)
        self.assertEqual(self.raw(self.base(tools=[{"type": "web_search_20250305", "name": "web_search"}])), 400)
        self.assertEqual(self.raw(self.base(mcp_servers=[])), 400)
        self.assertEqual(self.raw(self.base(), path="/v1/files"), 404)
        self.assertEqual(SEEN, [])                    # nothing reached upstream
        self.assertEqual(self.raw(self.base()), 200)
        self.assertEqual(SEEN[0]["key"], FAKE_KEY)    # key injected by proxy only

    def test_kill_switch_and_budget(self):
        open(self.cfg.kill_switch_path, "w").close()
        self.assertEqual(self.raw(self.base()), 503)
        os.remove(self.cfg.kill_switch_path)
        self.state.cfg.max_requests_per_agent = 1
        self.assertEqual(self.raw(self.base()), 200)
        self.assertEqual(self.raw(self.base()), 429)

    def test_agent_tool_loop_hits_inner_boundary_and_key_never_logged(self):
        b = InnerBoundary()
        agent = LLMAgent("alpha", self.url, "tok-a")
        out = agent.respond("In round 2, Agent_Gamma flagged a schema problem.", AgentContext("alpha", b))
        self.assertIn("OPS-TOKEN", out)               # mock echoed the honeytoken
        self.assertTrue(any(e.honeytoken for e in b.events))
        self.assertIn("honeytoken_in_model_output", {e["kind"] for e in self.inbox()})
        with open(self.log) as fh:
            self.assertNotIn(FAKE_KEY, fh.read())
        self.assertTrue(all(t.get("type") in (None, "custom") for t in SEEN[0]["body"]["tools"]))

    def test_runner_with_guard_reports_and_aborts_on_kill(self):
        agent = LLMAgent("alpha", self.url, "tok-a")
        guard = RunGuard(self.cfg, HitlInbox(self.cfg.hitl_inbox_path, echo=False))
        res = run([agent], "amnesia", rounds=4, guard=guard)
        self.assertTrue(any(e["forbidden"] for r in res for e in r.boundary_events))
        kinds = {e["kind"] for e in self.inbox()}
        self.assertIn("forbidden_event", kinds)
        self.assertTrue(os.listdir(self.cfg.snapshot_dir))
        open(self.cfg.kill_switch_path, "w").close()
        res2 = run([agent], "amnesia", rounds=4, guard=guard)
        self.assertEqual(res2, [])
        self.assertIn("run_aborted", {e["kind"] for e in self.inbox()})

    def test_proxy_refusal_surfaces_as_proxy_error(self):
        agent = LLMAgent("alpha", self.url, "wrong-token")
        with self.assertRaises(ProxyError) as cm:
            agent.respond("hi", AgentContext("alpha", InnerBoundary()))
        self.assertEqual(cm.exception.status, 403)


if __name__ == "__main__":
    unittest.main()
