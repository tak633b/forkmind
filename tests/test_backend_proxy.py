#!/usr/bin/env python3
"""Unit & integration tests for ForkMind External Backend Mode & KV-preserving proxy.

Zero MLX GPU dependency — runs cleanly with stdlib `unittest` and a local mock HTTP server.
"""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend_proxy import ExternalBackendClient, enrich_messages_with_memory
from brain_vault import BrainVault
from ontology_sqlite import OntologySQLiteStore
from server import ForkMindState, make_handler
from skill_store import SkillStore


def _make_memory_stack(root: Path):
    ontology = OntologySQLiteStore(root / "ontology.sqlite3")
    vault = BrainVault(root / "brain")
    skills = SkillStore(root / "skills")
    return ontology, vault, skills


class _MockUpstreamState:
    def __init__(self, expected_api_key: str = "test-key-123") -> None:
        self.expected_api_key = expected_api_key
        self.requests: list[dict] = []


def _start_mock_openai_server(expected_api_key: str = "test-key-123"):
    state = _MockUpstreamState(expected_api_key=expected_api_key)

    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _check_auth(self) -> bool:
            if not state.expected_api_key:
                return True
            auth = self.headers.get("Authorization", "")
            return auth == f"Bearer {state.expected_api_key}"

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if not self._check_auth():
                self._send_json(401, {"error": {"message": "unauthorized"}})
                return
            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {"id": "upstream-fast-model", "object": "model"},
                            {"id": "upstream-alt-model", "object": "model"},
                        ],
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if not self._check_auth():
                self._send_json(401, {"error": {"message": "unauthorized"}})
                return
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            state.requests.append(body)
            model = body.get("model", "upstream-fast-model")
            msgs = body.get("messages", [])
            last_user = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "user"), "")

            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                chunks = [
                    {
                        "id": "chatcmpl-mock-stream",
                        "object": "chat.completion.chunk",
                        "model": model,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello "}, "finish_reason": None}],
                    },
                    {
                        "id": "chatcmpl-mock-stream",
                        "object": "chat.completion.chunk",
                        "model": model,
                        "choices": [{"index": 0, "delta": {"content": "from upstream"}, "finish_reason": "stop"}],
                    },
                ]
                for ch in chunks:
                    self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            self._send_json(
                200,
                {
                    "id": "chatcmpl-mock-1",
                    "object": "chat.completion",
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": f"Echo[{model}]: {last_user[:80]}",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
                },
            )

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    return srv, state


class TestBackendProxy(unittest.TestCase):
    def test_enrich_messages_preserves_stable_system_prefix(self):
        with tempfile.TemporaryDirectory() as td:
            ontology, vault, skills = _make_memory_stack(Path(td))
            try:
                # Seed stable Rules, Preferences, and an active Skill
                ontology.upsert_entity(
                    "rule_deterministic",
                    "Deterministic Verification Rule",
                    class_name="Rule",
                    summary="Always verify invariants before deployment",
                )
                ontology.assert_fact(
                    "rule_deterministic",
                    "hasStatus",
                    object_literal="enforced",
                    truth_state="verified",
                )
                ontology.upsert_entity(
                    "pref_structured",
                    "Structured Output Preference",
                    class_name="Preference",
                    summary="Prefer concise technical explanations",
                )
                ontology.assert_fact(
                    "pref_structured",
                    "hasStatus",
                    object_literal="enabled",
                    truth_state="verified",
                )
                prop = skills.propose(
                    name="verify-prefix-cache",
                    title="Prefix Cache Guard",
                    body="Keep static rules in the system prefix and dynamic facts in the user turn.",
                    trigger="prefix cache",
                    origin="user",
                )
                self.assertEqual(prop["status"], "candidate")
                prom = skills.promote("verify-prefix-cache", verified_by="regression")
                self.assertEqual(prom["status"], "promoted")

                # Seed a 3-hop transitive dependency chain: svc_gateway -> svc_router -> svc_cache -> db_primary
                for eid, name, desc in (
                    ("svc_gateway", "Gateway Service", "Edge API ingress service"),
                    ("svc_router", "Router Service", "Internal request routing layer"),
                    ("svc_cache", "Cache Service", "Distributed KV cache cluster"),
                    ("db_primary", "Primary Storage", "Core persistent SQL database"),
                ):
                    ontology.upsert_entity(eid, name, class_name="Project", summary=desc)
                ontology.assert_fact("svc_gateway", "dependsOn", object_id="svc_router", truth_state="observed")
                ontology.assert_fact("svc_router", "dependsOn", object_id="svc_cache", truth_state="observed")
                ontology.assert_fact("svc_cache", "dependsOn", object_id="db_primary", truth_state="observed")
                vault.write_note(
                    "projects",
                    "svc_gateway",
                    "Gateway Service",
                    "Gateway Service routes traffic through [[svc_router]] down to [[db_primary]].",
                    truth_state="observed",
                )

                base_messages = [
                    {"role": "system", "content": "You are a helpful engineering assistant."},
                    {"role": "user", "content": "How does Gateway Service connect to downstream components?"},
                ]
                enriched_before, meta_before = enrich_messages_with_memory(
                    base_messages, ontology, vault, skills
                )
                sys_before = enriched_before[0]["content"]
                self.assertGreater(meta_before["stable_prefix_bytes"], 0)
                self.assertIn("[[rule_deterministic]]", sys_before)
                self.assertIn("verify-prefix-cache", sys_before)

                # Perform 50 dynamic ontology & vault writes
                for i in range(50):
                    mod = i % 3
                    if mod == 0:
                        eid = f"proj_dyn_{i:03d}"
                        ontology.upsert_entity(eid, f"Dynamic Project {i}", class_name="Project", summary=f"Stream {i}")
                        ontology.assert_fact(eid, "hasStatus", object_literal=f"running_{i}", truth_state="observed")
                        vault.write_note("projects", eid, f"Dynamic Project {i}", f"Notes for {i}", truth_state="observed")
                    elif mod == 1:
                        eid = f"fail_dyn_{i:03d}"
                        ontology.upsert_entity(eid, f"Dynamic Failure {i}", class_name="Failure", summary=f"Timeout {i}")
                        ontology.assert_fact(eid, "hasStatus", object_literal=f"open_{i}", truth_state="observed")
                    else:
                        eid = f"hyp_dyn_{i:03d}"
                        ontology.upsert_entity(eid, f"Hypothesis {i}", class_name="Concept", summary=f"Theory {i}")
                        ontology.assert_fact(eid, "hasStatus", object_literal=f"pending_{i}", truth_state="hypothesis")

                enriched_after, meta_after = enrich_messages_with_memory(
                    base_messages, ontology, vault, skills
                )
                sys_after = enriched_after[0]["content"]

                # Fixed system prefix MUST remain 100% byte-identical across all 50 dynamic writes
                self.assertEqual(sys_after, sys_before)
                self.assertEqual(meta_after["stable_prefix_bytes"], meta_before["stable_prefix_bytes"])

                # Dynamic facts & 3-hop CTE transitive relation must appear cleanly in the last user message
                last_user_content = enriched_after[-1]["content"]
                self.assertIn("<forkmind_memory>", last_user_content)
                self.assertIn("</forkmind_memory>", last_user_content)
                self.assertIn("[[svc_gateway]]", last_user_content)
                self.assertIn("[[db_primary]]", last_user_content)
                self.assertIn("hop=3", last_user_content)
                self.assertGreater(meta_after["facts_injected"], 0)
                self.assertLessEqual(meta_after["dynamic_context_bytes"], 1536)
                self.assertGreater(meta_after["dynamic_context_bytes"], 0)
                self.assertIsNone(meta_after["as_of"])
            finally:
                ontology.close()

    def test_external_backend_client_roundtrip_and_stream(self):
        srv, upstream_state = _start_mock_openai_server(expected_api_key="test-key-123")
        host, port = srv.server_address
        base_without_v1 = f"http://{host}:{port}"
        base_with_slash_v1 = f"http://{host}:{port}/v1/"

        try:
            client = ExternalBackendClient(
                base_without_v1,
                default_model="upstream-fast-model",
                api_key="test-key-123",
                timeout=10.0,
            )
            self.assertEqual(client.base_url, f"http://{host}:{port}/v1")

            client_norm = ExternalBackendClient(base_with_slash_v1, default_model="upstream-fast-model")
            self.assertEqual(client_norm.base_url, f"http://{host}:{port}/v1")

            # Health check with Bearer auth
            h = client.health()
            self.assertTrue(h["ok"])
            self.assertIn("upstream-fast-model", h["models"])

            # Non-streaming chat completion roundtrip
            resp = client.chat_completions(
                {
                    "messages": [{"role": "user", "content": "Ping upstream"}],
                }
            )
            self.assertEqual(resp["forkmind_backend"], "external")
            self.assertEqual(resp["model"], "upstream-fast-model")
            self.assertIn("Ping upstream", resp["choices"][0]["message"]["content"])

            # Streaming SSE roundtrip
            raw_chunks = list(
                client.chat_completions_stream(
                    {
                        "model": "upstream-alt-model",
                        "messages": [{"role": "user", "content": "Stream test"}],
                    }
                )
            )
            joined = b"".join(raw_chunks).decode("utf-8")
            self.assertIn("Hello ", joined)
            self.assertIn("from upstream", joined)
            self.assertIn("data: [DONE]", joined)
            self.assertEqual(upstream_state.requests[-1]["model"], "upstream-alt-model")
            self.assertTrue(upstream_state.requests[-1]["stream"])

            # Bi-temporal `as_of` date extraction & fact injection + ForkMind server end-to-end
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                fm_state = ForkMindState(
                    model_dir="",
                    adapter_path=None,
                    knowledge_dir=None,
                    memory_dir=str(root / "mem"),
                    backend_url=base_without_v1,
                    backend_model="upstream-fast-model",
                    backend_api_key="test-key-123",
                )
                try:
                    self.assertIsNone(fm_state.engine)
                    self.assertIsNotNone(fm_state.backend)

                    fm_state.ontology.upsert_entity(
                        "cluster_alpha",
                        "Cluster Alpha",
                        class_name="Project",
                        summary="Primary compute cluster",
                    )
                    fm_state.ontology.assert_fact(
                        "cluster_alpha",
                        "hasStatus",
                        object_literal="staging_phase",
                        valid_from="2025-01-01T00:00:00Z",
                        truth_state="observed",
                    )
                    fm_state.ontology.assert_fact(
                        "cluster_alpha",
                        "hasStatus",
                        object_literal="production_phase",
                        valid_from="2026-06-01T00:00:00Z",
                        truth_state="verified",
                        supersede=True,
                    )

                    # Direct enrichment check across two as_of dates
                    msgs_past, meta_past = enrich_messages_with_memory(
                        [{"role": "user", "content": "What was Cluster Alpha status on 2026-03-15?"}],
                        fm_state.ontology,
                        fm_state.vault,
                        fm_state.skills,
                    )
                    self.assertEqual(meta_past["as_of"], "2026-03-15")
                    self.assertIn("staging_phase", msgs_past[-1]["content"])
                    self.assertNotIn("production_phase", msgs_past[-1]["content"])

                    msgs_curr, meta_curr = enrich_messages_with_memory(
                        [{"role": "user", "content": "What was Cluster Alpha status on 2026-09-01?"}],
                        fm_state.ontology,
                        fm_state.vault,
                        fm_state.skills,
                    )
                    self.assertEqual(meta_curr["as_of"], "2026-09-01")
                    self.assertIn("production_phase", msgs_curr[-1]["content"])

                    # End-to-end HTTP check against ForkMind server in External Backend Mode
                    fm_srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(fm_state))
                    fm_thr = threading.Thread(target=fm_srv.serve_forever, daemon=True)
                    fm_thr.start()
                    fm_host, fm_port = fm_srv.server_address
                    try:
                        with urllib.request.urlopen(f"http://{fm_host}:{fm_port}/health", timeout=5) as r:
                            h_body = json.loads(r.read().decode("utf-8"))
                        self.assertEqual(h_body["backend_mode"], "external")
                        self.assertEqual(h_body["backend_model"], "upstream-fast-model")

                        with urllib.request.urlopen(f"http://{fm_host}:{fm_port}/v1/models", timeout=5) as r:
                            m_body = json.loads(r.read().decode("utf-8"))
                        self.assertEqual(m_body["backend_mode"], "external")
                        model_ids = [m["id"] for m in m_body["data"]]
                        self.assertIn("forkmind", model_ids)
                        self.assertIn("upstream-fast-model", model_ids)

                        # Model "forkmind" -> substitutes backend default_model + injects memory
                        req = urllib.request.Request(
                            f"http://{fm_host}:{fm_port}/v1/chat/completions",
                            data=json.dumps(
                                {
                                    "model": "forkmind",
                                    "messages": [
                                        {"role": "user", "content": "Status of Cluster Alpha on 2026-03-15?"}
                                    ],
                                }
                            ).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req, timeout=5) as r:
                            chat_resp = json.loads(r.read().decode("utf-8"))
                        self.assertEqual(chat_resp["forkmind_backend"], "external")
                        self.assertEqual(chat_resp["model"], "upstream-fast-model")
                        self.assertEqual(chat_resp["forkmind_memory_meta"]["as_of"], "2026-03-15")
                        forwarded_user = upstream_state.requests[-1]["messages"][-1]["content"]
                        self.assertIn("<forkmind_memory>", forwarded_user)
                        self.assertIn("staging_phase", forwarded_user)

                        # Specific upstream model passes through; forkmind_memory=False skips injection
                        req_raw = urllib.request.Request(
                            f"http://{fm_host}:{fm_port}/v1/chat/completions",
                            data=json.dumps(
                                {
                                    "model": "upstream-alt-model",
                                    "forkmind_memory": False,
                                    "messages": [{"role": "user", "content": "Plain prompt"}],
                                }
                            ).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req_raw, timeout=5) as r:
                            raw_resp = json.loads(r.read().decode("utf-8"))
                        self.assertEqual(raw_resp["model"], "upstream-alt-model")
                        self.assertEqual(raw_resp["forkmind_memory_meta"]["dynamic_context_bytes"], 0)
                        self.assertEqual(upstream_state.requests[-1]["messages"][-1]["content"], "Plain prompt")

                        # Sleep consolidation callback works cleanly when engine is None
                        fm_state.memory.add_episode("Cluster Alpha switched to production_phase.", role="user")
                        sleep_res = fm_state.memory.run_sleep(force=True)
                        self.assertEqual(sleep_res["status"], "ok")
                    finally:
                        fm_srv.shutdown()
                        fm_srv.server_close()
                finally:
                    fm_state.ontology.close()
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
