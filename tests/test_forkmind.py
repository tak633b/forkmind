#!/usr/bin/env python3
"""Unit test suite for ForkMind v1.5 (runs fast with zero GPU requirement)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from compat_api import (
    anthropic_to_openai_request,
    openai_to_anthropic_response,
    openai_to_responses_response,
    responses_to_openai_request,
)
from council import _check_python_syntax, build_judge_messages
from dashboard import DASHBOARD_HTML
from embeddings import ForkMindEmbedder
from profiles import ModelProfile, clean_model_output
from rescue import SearXNGClient, has_repetition_loop
from structured import (
    extract_and_validate_json,
    parse_tool_calls,
    prepare_messages_for_tools_and_schema,
)
from vision import extract_vision_prompt_and_images, message_has_images


def test_repetition_loop_detector():
    assert not has_repetition_loop([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert has_repetition_loop([10, 20, 30, 40] * 3)
    assert has_repetition_loop([1, 2] + [7, 8, 9, 10] * 3 + [99])


def test_searxng_query_cleaner():
    sc = SearXNGClient("http://127.0.0.1:8888")
    assert sc._clean_query("日本で最初にノーベル化学賞を受賞した科学者は誰ですか？人名のみ簡潔に答えて。") == "日本で最初にノーベル化学賞を受賞した科学者は誰ですか？"
    assert sc._clean_query("Who discovered penicillin? Answer concisely.") == "Who discovered penicillin?"


def test_tools_prepare_and_parse():
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather lookup",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }]
    msgs = prepare_messages_for_tools_and_schema([{"role": "user", "content": "Weather in Tokyo?"}], tools=tools, tool_choice="auto")
    assert msgs[0]["role"] == "system"
    assert "get_weather" in msgs[0]["content"]

    raw = '<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call>'
    calls, rem = parse_tool_calls(raw, tools)
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Tokyo"}
    assert rem == ""


def test_json_schema_validation():
    rf = {
        "type": "json_schema",
        "json_schema": {
            "name": "city",
            "schema": {"type": "object", "required": ["city", "country"]},
        },
    }
    txt, ok = extract_and_validate_json('```json\n{"city": "Kyoto", "country": "Japan"}\n```', rf)
    assert ok is True
    assert json.loads(txt) == {"city": "Kyoto", "country": "Japan"}

    _, ok_bad = extract_and_validate_json('{"city": "Kyoto"}', rf)
    assert ok_bad is False


def test_anthropic_compat_roundtrip():
    req = anthropic_to_openai_request({
        "model": "claude-local",
        "system": "Be concise.",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
        "tools": [{"name": "calc", "description": "math", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "any"},
        "max_tokens": 128,
    }, default_model="forkmind")
    assert req["messages"][0] == {"role": "system", "content": "Be concise."}
    assert req["tool_choice"] == "required"
    assert req["tools"][0]["function"]["name"] == "calc"

    resp = openai_to_anthropic_response(
        "claude-local", None, "thought", [{"id": "call_1", "function": {"name": "calc", "arguments": '{"x": 1}'}}],
        10, 5, 4,
    )
    assert resp["stop_reason"] == "tool_use"
    assert resp["content"][0]["type"] == "thinking"
    assert resp["content"][1]["type"] == "tool_use"
    assert resp["content"][1]["input"] == {"x": 1}
    assert resp["usage"]["cache_read_input_tokens"] == 4


def test_responses_compat_roundtrip():
    req = responses_to_openai_request({
        "model": "forkmind",
        "instructions": "Respond in JSON.",
        "input": "Hello",
        "max_output_tokens": 64,
        "text": {"format": {"type": "json_object"}},
    }, default_model="forkmind")
    assert req["messages"][0]["role"] == "system"
    assert req["response_format"] == {"type": "json_object"}

    resp = openai_to_responses_response("forkmind", '{"ok": true}', [], 12, 4, 8, {"tok_per_sec": 99.0})
    assert resp["object"] == "response"
    assert resp["output_text"] == '{"ok": true}'
    assert resp["usage"]["input_tokens_details"]["cached_tokens"] == 8


def test_clean_model_output_profiles():
    p_gl = ModelProfile("glimmer", "muse_glimmer_text", 6656, 202048, "glimmer", True, True, {1})
    ans, reas = clean_model_output("to=self thinking here to=user Final answer", p_gl, keep_thinking=True)
    assert ans == "Final answer"
    assert reas == "thinking here"

    p_qw = ModelProfile("qwen", "qwen3", 1024, 151936, "qwen3", False, True, {1})
    ans2, reas2 = clean_model_output("<think>step 1</think>42", p_qw, keep_thinking=True)
    assert ans2 == "42"
    assert reas2 == "step 1"


def test_dashboard_html_present():
    assert "ForkMind" in DASHBOARD_HTML
    assert "/v1/chat/completions" in DASHBOARD_HTML
    assert "/v1/messages" in DASHBOARD_HTML
    assert "/v1/responses" in DASHBOARD_HTML
    assert "/v1/embeddings" in DASHBOARD_HTML


def test_vision_message_detection_and_extract():
    assert not message_has_images([{"role": "user", "content": "hello"}])
    msgs = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "What is in this image?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
        ],
    }]
    assert message_has_images(msgs)
    prompt, imgs, tmps = extract_vision_prompt_and_images(msgs)
    assert "What is in this image?" in prompt
    assert len(imgs) == 1
    assert len(tmps) == 1
    import os
    os.unlink(tmps[0])


def test_embedder_pretty_name():
    assert ForkMindEmbedder._pretty_name("/x/models--cl-nagoya--ruri-v3-130m/snapshots/abc") == "cl-nagoya/ruri-v3-130m"
    assert ForkMindEmbedder._pretty_name("/x/models--BAAI--bge-m3/snapshots/abc") == "BAAI/bge-m3"


def test_council_judge_prompt_and_syntax():
    assert _check_python_syntax("```python\ndef f(x): return x + 1\n```") is True
    assert _check_python_syntax("```python\ndef f(x) return x\n```") is False
    msgs = build_judge_messages(
        [{"role": "user", "content": "What is 17*19?"}],
        [
            {"role": "direct", "text": "323", "py_syntax": None},
            {"role": "analytical", "text": "323", "py_syntax": None},
            {"role": "adversarial", "text": "323", "py_syntax": None},
        ],
    )
    assert msgs[0]["role"] == "system"
    assert "Option 1" in msgs[1]["content"] and "3/3 branches" in msgs[1]["content"]


def test_memt_sleep_roundtrip():
    import tempfile
    from memory_sleep import MemTSleepManager

    with tempfile.TemporaryDirectory() as td:
        mgr = MemTSleepManager(td)
        mgr.add_episode("The primary server runs on port 18940 with DFlash-2 enabled.", tags=["infra"])
        mgr.add_episode("The primary server runs on port 18940 with DFlash-2 enabled.", tags=["infra"])
        assert mgr.stats["episodes_pending"] == 2
        res = mgr.run_sleep()
        assert res["status"] == "ok"
        assert res["cards_total"] == 1
        assert mgr.stats["episodes_pending"] == 0
        hits = mgr.recall("What port does the primary server run on?")
        assert len(hits) == 1
        assert "18940" in hits[0]["fact"]
        ctx = mgr.format_memory_context("port 18940")
        assert "[MemT Recalled Memory]" in ctx


def test_verify_python_candidate_fastpath():
    from council import _verify_python_candidate
    ok, msg = _verify_python_candidate("```python\ndef add(a, b): return a + b\n```", verify_script="assert add(2, 3) == 5")
    assert ok is True
    ok2, msg2 = _verify_python_candidate("```python\ndef add(a, b): return a - b\n```", verify_script="assert add(2, 3) == 5")
    assert ok2 is False


def test_memkernel_trust_hierarchy_and_eviction():
    import tempfile
    from memory_sleep import MemTSleepManager

    with tempfile.TemporaryDirectory() as td:
        # 1. Trust hierarchy: User (3) > Tool (2) > Assistant (1)
        mgr = MemTSleepManager(td, max_bytes=4096)
        r1 = mgr.upsert_decision("language", "Always respond in Japanese.", role="user")
        assert r1["status"] == "inserted"
        # Tool cannot overwrite User rule!
        r2 = mgr.upsert_decision("language", "Switch to French.", role="tool")
        assert r2["status"] == "blocked_by_trust_hierarchy"
        assert mgr.stats["trust_blocks"] == 1
        # Assistant cannot overwrite User rule!
        r3 = mgr.upsert_decision("language", "Switch to German.", role="assistant")
        assert r3["status"] == "blocked_by_trust_hierarchy"
        # User CAN overwrite User rule!
        r4 = mgr.upsert_decision("language", "Respond in concise Japanese.", role="user")
        assert r4["status"] == "overwritten"
        assert mgr.cards[0]["fact"] == "Respond in concise Japanese."

        # 2. Fixed-byte cap & OS value-based eviction (low-trust assistant entries evicted first)
        for i in range(40):
            mgr.upsert_decision(f"chatter_{i}", "x" * 180, role="assistant")
        assert mgr.stats["cards_bytes"] <= 4096
        assert mgr.stats["evictions"] > 0
        # High-trust user rule must survive eviction!
        topics = {c["topic"] for c in mgr.cards}
        assert "language" in topics


def test_cow_shared_prefix_and_2pass_sdpa_exact():
    import mlx.core as mx
    from shared_prefix import CoWSharedPrefixCache, shared_prefix_sdpa

    mx.random.seed(42)
    B, H_q, H_kv, L, P, T, D = 8, 16, 4, 2, 256, 32, 64
    scale = D ** -0.5
    q = mx.random.normal((B, H_q, L, D)).astype(mx.float16)
    k_pre = mx.random.normal((1, H_kv, P, D)).astype(mx.float16)
    v_pre = mx.random.normal((1, H_kv, P, D)).astype(mx.float16)
    k_tail = mx.random.normal((B, H_kv, T, D)).astype(mx.float16)
    v_tail = mx.random.normal((B, H_kv, T, D)).astype(mx.float16)

    # 1. Verify CoW memory savings: 8 agents share 1 physical prefix copy!
    cow = CoWSharedPrefixCache(k_pre, v_pre, batch_size=B, tail_k=k_tail, tail_v=v_tail)
    actual_b, naive_b = cow.memory_bytes()
    assert cow.offset == P + T
    assert actual_b < naive_b * 0.35

    # 2. Verify 2-Pass Shared-Prefix SDPA matches standard concatenated SDPA bit-closely!
    out_2pass = shared_prefix_sdpa(q, k_pre, v_pre, k_tail, v_tail, scale=scale)
    k_full = mx.concatenate([mx.broadcast_to(k_pre, (B, H_kv, P, D)), k_tail], axis=2)
    v_full = mx.concatenate([mx.broadcast_to(v_pre, (B, H_kv, P, D)), v_tail], axis=2)
    out_ref = mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=scale)
    mx.eval(out_2pass, out_ref)
    max_diff = float(mx.max(mx.abs(out_2pass.astype(mx.float32) - out_ref.astype(mx.float32))))
    assert max_diff < 5e-3, f"2-pass SDPA mismatch: {max_diff}"


def test_mors_gate_en_ja_activation_and_isolation():
    from gradient_memory import MoRSGate, default_gm_layers

    assert default_gm_layers(24) == [18, 21]
    assert default_gm_layers(52) == [39, 46]

    docs = [
        "In February 2027, the Nordic Polar Directorate commissioned the icebreaker Boreal-9 from Solvikshamn.",
        "2027年3月に設立された青葉量子観測所は、研究拠点を仙台市太白区の秋保西原地区に置いている。",
    ]
    gate = MoRSGate.from_documents(docs)
    reloaded = MoRSGate.from_dict(gate.to_dict())

    act_en, sc_en = reloaded.should_activate("What is the home port of icebreaker Boreal-9 from Nordic Polar Directorate?")
    assert act_en is True and sc_en >= 0.08

    act_ja, sc_ja = reloaded.should_activate("青葉量子観測所が研究拠点を置いている仙台市太白区の地区は？")
    assert act_ja is True and sc_ja >= 0.08

    for unrelated in (
        "How many integers n with 1 <= n <= 1000 are divisible by neither 2, nor 3, nor 5?",
        "Write a Python function `trap_rain_water(height: list[int]) -> int`.",
        "1949年に日本人として初めてノーベル物理学賞を受賞した物理学者は誰ですか？",
    ):
        act_u, sc_u = reloaded.should_activate(unrelated)
        assert act_u is False and sc_u == 0.0


def test_gm_stopword_and_punctuation_filtering():
    from gradient_memory import _is_stop_or_punct, extract_mors_signature

    for sw in ("the", "is", "a", "of", "and", "in", "to", "for", "with", "の", "は", "が", "を", "に", "で", "と", "た", "だ", "。", "、", "  "):
        assert _is_stop_or_punct(sw) is True, f"Expected stopword/punct: {sw!r}"

    for content in ("Solvikshamn", "Boreal-9", "8420", "秋保西原地区", "クロシオ鉱"):
        assert _is_stop_or_punct(content) is False, f"Expected content token: {content!r}"

    sig = extract_mors_signature("The Boreal-9 is in a port of Solvikshamn, and the 青葉量子観測所は仙台市にある。")
    assert "boreal-9" in sig and "solvikshamn" in sig
    assert "the" not in sig and "and" not in sig and "in" not in sig


def test_ontology_bitemporal_overwrite():
    import tempfile
    from ontology_sqlite import OntologySQLiteStore

    with tempfile.TemporaryDirectory() as td:
        store = OntologySQLiteStore(Path(td) / "ontology.sqlite3")
        store.upsert_entity("agent_1", "Agent One", class_name="Agent", summary="Primary assistant")

        r1 = store.assert_fact("agent_1", "hasName", object_literal="うみ", valid_from="2025-10-01", trust=3)
        assert r1["status"] == "asserted"

        # Lower-trust assistant cannot overwrite higher-trust user fact
        r_blk = store.assert_fact("agent_1", "hasName", object_literal="仮名", valid_from="2025-10-10", source="assistant", trust=1)
        assert r_blk["status"] == "blocked_by_trust_hierarchy"

        r2 = store.assert_fact("agent_1", "hasName", object_literal="モル", valid_from="2025-11-01", trust=3)
        assert r2["status"] == "asserted"
        assert r2["superseded"] == 1

        # Point-in-time query at 2025-10-15 returns "うみ"
        past = store.query_facts(subject_id="agent_1", relation="hasName", as_of="2025-10-15", include_inferred=False)
        assert len(past) == 1
        assert past[0]["object_literal"] == "うみ"
        assert past[0]["valid_to"] == "2025-11-01"

        # Current query (as_of=None) returns "モル"
        curr = store.query_facts(subject_id="agent_1", relation="hasName", as_of=None, include_inferred=False)
        assert len(curr) == 1
        assert curr[0]["object_literal"] == "モル"
        assert curr[0]["valid_to"] is None

        # Historical fact is preserved (never deleted)
        all_rows = store._conn.execute(
            "SELECT object_literal, valid_from, valid_to FROM facts WHERE subject_id = 'agent_1' AND relation = 'hasName' ORDER BY id"
        ).fetchall()
        assert len(all_rows) == 2
        assert all_rows[0]["object_literal"] == "うみ"
        assert all_rows[0]["valid_to"] == "2025-11-01"
        assert all_rows[1]["object_literal"] == "モル"
        assert all_rows[1]["valid_to"] is None
        store.close()


def test_ontology_recursive_cte_inference():
    import tempfile
    from ontology_sqlite import OntologySQLiteStore

    with tempfile.TemporaryDirectory() as td:
        store = OntologySQLiteStore(Path(td) / "ontology.sqlite3")
        for eid, cls in [
            ("person_a", "Person"),
            ("proj_x", "Project"),
            ("mod_a", "Tool"),
            ("mod_b", "Tool"),
            ("mod_c", "Tool"),
            ("mod_d", "Tool"),
            ("mod_e", "Tool"),
        ]:
            store.upsert_entity(eid, eid, class_name=cls)

        # Inverse: worksOn -> hasWorker
        store.assert_fact("person_a", "worksOn", object_id="proj_x")
        inv = store.query_facts(subject_id="proj_x", relation="hasWorker", include_inferred=True)
        assert len(inv) == 1
        assert inv[0]["object_id"] == "person_a"
        assert inv[0]["inferred"] is True

        # Symmetric: relatesTo
        store.assert_fact("mod_a", "relatesTo", object_id="mod_b")
        sym = store.query_facts(subject_id="mod_b", relation="relatesTo", include_inferred=True)
        assert len(sym) == 1
        assert sym[0]["object_id"] == "mod_a"
        assert sym[0]["inferred"] is True

        # Transitive chain A->B->C->D->E with max_hops=3 + cycle A->B->A safety
        store.assert_fact("mod_a", "dependsOn", object_id="mod_b")
        store.assert_fact("mod_b", "dependsOn", object_id="mod_c")
        store.assert_fact("mod_c", "dependsOn", object_id="mod_d")
        store.assert_fact("mod_d", "dependsOn", object_id="mod_e")
        store.assert_fact("mod_b", "dependsOn", object_id="mod_a")  # cycle!

        deps = store.query_facts(subject_id="mod_a", relation="dependsOn", include_inferred=True, max_hops=3)
        by_target = {f["object_id"]: f for f in deps}
        assert "mod_b" in by_target and by_target["mod_b"]["hop"] == 1 and by_target["mod_b"]["inferred"] is False
        assert "mod_c" in by_target and by_target["mod_c"]["hop"] == 2 and abs(by_target["mod_c"]["confidence"] - 0.85) < 1e-5
        assert "mod_d" in by_target and by_target["mod_d"]["hop"] == 3 and abs(by_target["mod_d"]["confidence"] - (0.85 ** 2)) < 1e-5
        # Hop 4 excluded by max_hops=3, self-loop prevented by cycle check
        assert "mod_e" not in by_target
        assert "mod_a" not in by_target
        assert store.class_ancestors("Model") == ["Model", "Tool", "Artifact", "Entity"]
        store.close()


def test_ontology_hybrid_fts_svd_search():
    import tempfile
    from ontology_sqlite import OntologySQLiteStore

    with tempfile.TemporaryDirectory() as td:
        store = OntologySQLiteStore(Path(td) / "ontology.sqlite3")
        store.upsert_entity(
            "rule_mem",
            "メモリ圧縮ポリシー",
            class_name="Rule",
            summary="長期記憶のエピソードを睡眠統合で要約圧縮して保持する方針",
            aliases=["メモリ整理", "記憶圧縮"],
        )
        store.upsert_entity(
            "tool_gpu",
            "GPUバッチ推論",
            class_name="Tool",
            summary="複数リクエストを連続バッチ処理で高速推論するスケジューラ",
        )
        store.upsert_entity(
            "doc_net",
            "ネットワーク設定書",
            class_name="Document",
            summary="ローカルHTTPポート番号とTLS設定の一覧",
        )
        store.assert_fact("rule_mem", "hasStatus", object_literal="夜間統合でエピソード要約を実行中")

        svd_info = store.rebuild_svd_index(dim=64)
        assert svd_info["entities"] == 3
        assert svd_info["dims"] >= 1

        # Japanese paraphrase query (no exact full-word FTS match required)
        hits = store.search("エピソードを要約圧縮する記憶の整理", top_k=3)
        assert len(hits) >= 1
        assert hits[0]["id"] == "rule_mem"
        assert hits[0]["svd_score"] > 0.0
        assert len(hits[0]["facts"]) >= 1
        assert "メモリ圧縮ポリシー" in store.render_hot_index(max_lines=10)
        store.close()


def test_ontology_rule_failure_and_memt_ingest():
    import tempfile
    from ontology_sqlite import OntologySQLiteStore

    with tempfile.TemporaryDirectory() as td:
        store = OntologySQLiteStore(Path(td) / "ontology.sqlite3")
        store.upsert_entity("fail_oom", "KVキャッシュ枯渇", class_name="Failure", summary="長時間セッションでのメモリ不足")
        store.upsert_entity("fail_loop", "反復トークンループ", class_name="Failure", summary="同一トークンの無限反復")
        store.upsert_entity("rule_evict", "LRUエビクション規則", class_name="Rule", summary="上限超過時に古いKVを解放する")
        store.assert_fact("fail_oom", "preventedBy", object_id="rule_evict")

        rf = store.rule_failure_stats()
        assert rf["total_failures"] == 2
        assert rf["prevented_failures"] == 1
        assert rf["unmitigated_failures"] == 1
        assert rf["total_rules"] == 1

        # MemT card ingestion + topic superseding
        res1 = store.ingest_memt_cards(
            [{"topic": "response_language", "fact": "日本語で簡潔に回答するルール", "role": "user", "trust": 3}],
            recorded_at="2025-10-01T00:00:00Z",
        )
        assert res1["ingested"] == 1
        res2 = store.ingest_memt_cards(
            [{"topic": "response_language", "fact": "日本語とコード例で回答するルール", "role": "user", "trust": 3}],
            recorded_at="2025-11-01T00:00:00Z",
        )
        assert res2["ingested"] == 1
        assert res2["superseded"] == 1

        curr = store.query_facts(subject_id="memt:response_language", relation="hasStatus", as_of=None)
        assert len(curr) == 1
        assert curr[0]["object_literal"] == "日本語とコード例で回答するルール"

        past = store.query_facts(subject_id="memt:response_language", relation="hasStatus", as_of="2025-10-15T00:00:00Z")
        assert len(past) == 1
        assert past[0]["object_literal"] == "日本語で簡潔に回答するルール"

        st = store.stats()
        assert st["classes"] == 17
        assert st["relations"] == 20
        assert st["active_facts"] >= 2
        assert st["historical_facts"] == 1
        assert st["rule_failure_stats"]["unmitigated_failures"] == 1
        store.close()
