"""Tests for dropped-answer records, extra request fields and the thinking check (fake HTTP server, no model)."""
from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import council as council_mod
from council import ForkMindCouncil
from rescue import PeerOracleClient, validate_extra_body
from think_check import check_thinking, format_report, split_thinking

CODE = "```python\ndef f():\n    return 1\n```"


class _FakeModel(BaseHTTPRequestHandler):
    """The model name picks the behaviour."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append(body)
        model = body["model"]
        thinks = (body.get("chat_template_kwargs") or {}).get("enable_thinking", True)
        msg = {"content": CODE}
        if model == "empty":
            msg = {"content": ""}
        elif model == "thinks" and thinks:
            msg = {"content": "", "reasoning_content": "hmm " * 1000}
        elif model == "short":
            msg = {"content": CODE, "reasoning_content": "hmm"}
        elif model == "slow":
            time.sleep(1.5)
        elif model == "http500":
            self.send_response(500)
            self.end_headers()
            return
        try:
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if model == "thinks_forever":
                    for _ in range(100):
                        self._event({"reasoning_content": "hmm "})
                        time.sleep(0.05)
                self._event(msg, "stop")
                self.wfile.write(b"data: [DONE]\n\n")
                return
            data = json.dumps({"choices": [{"message": msg, "finish_reason": "stop"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            pass

    def _event(self, delta, finish=None):
        self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": finish}]}).encode() + b"\n\n")
        self.wfile.flush()


@pytest.fixture()
def fake():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeModel)
    srv.daemon_threads = True
    srv.seen = []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    srv.url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    yield srv
    srv.shutdown()


def _solve(fake, peers, judge="ok", **kw):
    c = ForkMindCouncil(engine=None, scheduler=None)
    text, meta = c.solve(
        [{"role": "user", "content": "q"}], n_branches=0, judge_spec=fake.url, judge_model=judge,
        peers=[{"url": fake.url, "model": m, "name": m} for m in peers], **kw,
    )
    return c, text, meta


@pytest.mark.parametrize("model,reason", [("empty", "empty"), ("thinks", "thinking_only"), ("http500", "http_500")])
def test_client_reports_why_there_is_no_answer(fake, model, reason):
    client = PeerOracleClient(fake.url, model_id=model, timeout_sec=5)
    assert client.query_with_reason([{"role": "user", "content": "q"}]) == (None, reason)
    assert client.query([{"role": "user", "content": "q"}]) is None


def test_client_timeout_connection_and_success(fake):
    msgs = [{"role": "user", "content": "q"}]
    assert PeerOracleClient(fake.url, model_id="slow", timeout_sec=0.3).query_with_reason(msgs) == (None, "timeout")
    assert PeerOracleClient("http://127.0.0.1:1/v1", model_id="x", timeout_sec=2).query_with_reason(msgs) == (None, "connection_error")
    assert PeerOracleClient(fake.url, model_id="ok", timeout_sec=5).query_with_reason(msgs) == (CODE, None)


def test_council_lists_dropped_answers(fake):
    c, text, meta = _solve(fake, ["ok", "empty", "http500"])
    assert text == CODE and meta["branches"] == 1
    assert [(d["role"], d["reason"]) for d in meta["dropped"]] == [("peer:empty", "empty"), ("peer:http500", "http_500")]
    assert c.stats["council_dropped_answers"] == 2 and "judge_failure" not in meta


def test_council_worker_timeout_is_recorded(fake, monkeypatch):
    monkeypatch.setattr(council_mod, "WORKER_WAIT_SEC", 0.3)
    _, text, meta = _solve(fake, ["slow"])
    assert text == "" and meta["error"] == "no candidates generated"
    assert meta["dropped"][0]["reason"] == "timeout" and meta["dropped"][0]["sec"] >= 0.3


def test_repair_round_records_its_dropped_answers(fake):
    broken = PeerOracleClient(fake.url, model_id="http500", timeout_sec=5)
    c = ForkMindCouncil(engine=None, scheduler=None, default_peer=broken, swarm_peer=broken, reasoning_peer=broken)
    _, meta = c.solve(
        [{"role": "user", "content": "q"}], n_branches=0, judge_spec=fake.url, judge_model="ok", verify_code=True,
        verify_script="assert f() == 2", blackboard_rounds=2, peers=[{"url": fake.url, "model": "ok", "name": "a"}],
    )
    assert meta["branches"] == 1 and meta["dropped"]
    assert all(d["role"].startswith("r2_") and d["reason"] == "http_500" for d in meta["dropped"])


def test_nothing_is_recorded_when_all_answers_are_used(fake):
    c, _, meta = _solve(fake, ["ok", "ok"])
    assert meta["dropped"] == [] and c.stats["council_dropped_answers"] == 0


def test_judge_failure_is_recorded(fake, monkeypatch):
    class _Ev:
        kind, tok_id = "done", None

    class _Q:
        def get(self):
            return _Ev()

    class _Sched:
        def submit_decode(self, **kw):
            return _Q(), None

    class _Prof:
        default_served_name = "core"

    class _Tok:
        def decode(self, toks, skip_special_tokens=True):
            return ""

    class _Eng:
        tok, profile = _Tok(), _Prof()

    monkeypatch.setattr(council_mod, "format_chat_with_boundary", lambda *a, **k: ([], 0))
    monkeypatch.setattr(council_mod, "clean_model_output", lambda *a, **k: ("", ""))
    c = ForkMindCouncil(engine=_Eng(), scheduler=_Sched())
    _, meta = c.solve(
        [{"role": "user", "content": "q"}], n_branches=0, judge_spec=fake.url, judge_model="thinks",
        peers=[{"url": fake.url, "model": "ok", "name": "a"}],
    )
    assert meta["judge"] == "self:core"
    assert meta["judge_failure"]["judge"] == "custom:thinks" and meta["judge_failure"]["reason"] == "thinking_only"
    assert c.stats["council_judge_failures"] == 1


def test_extra_body_reaches_worker_judge_and_presets(fake):
    off = {"chat_template_kwargs": {"enable_thinking": False}}
    _solve(fake, ["ok"], judge_extra_body=off)
    assert "chat_template_kwargs" not in fake.seen[0] and fake.seen[1]["chat_template_kwargs"] == off["chat_template_kwargs"]

    fake.seen.clear()
    swarm = PeerOracleClient(fake.url, model_id="thinks", extra_body=off)
    c = ForkMindCouncil(engine=None, scheduler=None, swarm_peer=swarm)
    _, meta = c.solve([{"role": "user", "content": "q"}], preset="lite", judge_spec=fake.url, judge_model="ok")
    assert meta["branches"] == 2 and meta["dropped"] == []
    assert sum("chat_template_kwargs" in b for b in fake.seen) == 2


def test_requests_are_unchanged_without_extra_body(fake):
    PeerOracleClient(fake.url, model_id="ok").query([{"role": "user", "content": "q"}], max_tokens=600)
    assert fake.seen == [{
        "model": "ok", "messages": [{"role": "user", "content": "q"}], "max_tokens": 600,
        "temperature": 0.0, "reasoning_effort": "none",
    }]


def test_extra_body_is_validated():
    assert validate_extra_body(None) == {}
    for bad in ({"messages": []}, {"stream": True}, ["x"]):
        with pytest.raises(ValueError):
            validate_extra_body(bad)


def test_bad_extra_body_in_a_request_is_rejected():
    from server import check_council_extra_bodies

    check_council_extra_bodies({"peers": [{"url": "u", "model": "m"}]})
    for body in ({"judge_extra_body": "x"}, {"peers": [{"extra_body": {"model": "other"}}]}):
        with pytest.raises(ValueError):
            check_council_extra_bodies(body)


def test_thinking_check(fake):
    assert check_thinking(fake.url, model="ok", expect="off")["ok"]
    ignored = check_thinking(fake.url, model="thinks", expect="off")
    assert not ignored["ok"] and "the answer is empty" in ignored["problems"] and "thinking is still on" in ignored["problems"]
    assert "NG" in format_report(ignored)
    assert check_thinking(fake.url, model="thinks", expect="off", extra_body={"chat_template_kwargs": {"enable_thinking": False}})["ok"]
    assert check_thinking(fake.url, model="short", expect="short")["ok"]
    assert not check_thinking(fake.url, model="short", expect="off")["ok"]
    assert not check_thinking(fake.url, model="short", expect="short", max_think_chars=2)["ok"]


def test_thinking_check_stops_at_the_limit_and_still_counts(fake):
    r = check_thinking(fake.url, model="thinks_forever", expect="short", limit_sec=0.6)
    assert not r["ok"] and "within 0.6 s" in r["problems"][0]
    assert r["think_chars"] > 0 and r["sec"] < 2


def test_split_thinking_handles_inline_tags():
    assert split_thinking({"content": "<think>abc</think>answer"}) == ("abc", "answer")
    assert split_thinking({"content": "<think>never closed"}) == ("never closed", "")
