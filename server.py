#!/usr/bin/env python3
"""ForkMind v1.0 OpenAI-Compatible Monolithic MLX Inference Server.

Features:
  - Multi-Model Auto-Detection (Glimmer, Qwen, Llama, Gemma, DeepSeek, Dory, generic MLX)
  - True GPU Continuous Batching (`BatchKVCache` / `BatchRotatingKVCache` with mid-flight admission & eviction)
  - Hybrid Single-User Fast Path: 100% lossless DFlash-2 Speculative Decoding (54-160 tok/s)
  - Cross-Request LRU Prefix KV Cache (0ms re-prefill, ~85ms TTFT)
  - Zero-Copy Static Knowledge Engram (52MB FP16 adapter, entropy-gated Layer-0 injection)
  - Streaming Lookahead & Post-Decode Knowledge Rescue (Tier-1 Local UDR -> Tier-2 Peer Oracle)
  - Priority Request Queue (`priority` JSON field or `X-ForkMind-Priority: high|normal|low` header)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
import urllib.error
from urllib.parse import parse_qs, urlparse

from backend_proxy import ExternalBackendClient, enrich_messages_with_memory
from brain_vault import BrainVault
from compat_api import (
    anthropic_to_openai_request,
    openai_to_anthropic_response,
    openai_to_responses_response,
    responses_to_openai_request,
)
from dashboard import DASHBOARD_HTML
from chat_ui import CHAT_HTML
from settings_ui import SETTINGS_HTML, load_app_config, save_app_config
from easy_mem import EasyMemStore
from harness_zero import HarnessZeroStore
from ja_guard import Qwen4JapaneseGuard, is_qwen4_model
from web_tools import (
    WEB_TOOL_SYSTEM_PROMPT,
    extract_urls,
    fetch_url,
    format_fetched_page,
    format_search_results,
    parse_web_tool_calls,
    strip_tool_calls,
    web_search,
)
from embeddings import ForkMindEmbedder
from memory_sleep import MemTSleepManager
from ontology_sqlite import OntologySQLiteStore
from profiles import clean_model_output, format_chat_with_boundary
from skill_store import SkillStore
from sleep_controller import SleepController
from structured import extract_and_validate_json, parse_tool_calls, prepare_messages_for_tools_and_schema
from vision import ForkMindVision, message_has_images

try:
    import mlx.core as mx
except Exception:
    mx = None  # type: ignore[assignment]

try:
    from batcher import ContinuousBatchScheduler
    from council import ForkMindCouncil
    from engine import DEFAULT_DRAFT_DIR, DEFAULT_ENGRAM_ADAPTER, ForkMindEngine, GLIMMER_DIR, GLIMMER_LORA
    from harness import ForkMindHarness
    from rescue import KnowledgeRescue, PeerOracleClient, SearXNGClient
    from udr import ForkMindUDR, HybridKnowledgeIndex
except Exception:
    ContinuousBatchScheduler = None  # type: ignore[assignment]
    ForkMindCouncil = None  # type: ignore[assignment]
    ForkMindEngine = None  # type: ignore[assignment]
    ForkMindHarness = None  # type: ignore[assignment]
    KnowledgeRescue = None  # type: ignore[assignment]
    PeerOracleClient = None  # type: ignore[assignment]
    SearXNGClient = None  # type: ignore[assignment]
    ForkMindUDR = None  # type: ignore[assignment]
    HybridKnowledgeIndex = None  # type: ignore[assignment]
    GLIMMER_DIR = "/Users/tak633b/projects/glimmer15-upgrade/models/glimmer15-qat-mlx-4bit"
    GLIMMER_LORA = "/Users/tak633b/projects/glimmer15-upgrade/runs/glimmer15_v4_mlx"
    DEFAULT_DRAFT_DIR = "/Users/tak633b/projects/glimmer15-upgrade/models/ja-dflash2-v2-bf16"
    DEFAULT_ENGRAM_ADAPTER = Path("/Users/tak633b/projects/forkmind/adapters/qwen4_ple_glimmer15.safetensors")


_PRIORITY_MAP = {
    "urgent": 0,
    "critical": 0,
    "realtime": 0,
    "high": 1,
    "normal": 5,
    "default": 5,
    "low": 10,
    "background": 10,
    "idle": 15,
}


def parse_priority(body: dict, headers) -> int:
    raw = body.get("priority")
    if raw is None and isinstance(body.get("metadata"), dict):
        raw = body["metadata"].get("priority")
    if raw is None:
        raw = headers.get("X-ForkMind-Priority") or headers.get("X-Priority")
    if raw is None:
        return 5
    if isinstance(raw, (int, float)):
        return int(raw)
    s = str(raw).strip().lower()
    if s in _PRIORITY_MAP:
        return _PRIORITY_MAP[s]
    try:
        return int(s)
    except ValueError:
        return 5


def load_knowledge_dir(folder: Optional[str]) -> list[dict[str, str]]:
    if not folder or not os.path.isdir(folder):
        return []
    docs: list[dict[str, str]] = []
    for ext in ("*.md", "*.txt", "*.py", "*.json"):
        for p in sorted(glob.glob(os.path.join(folder, "**", ext), recursive=True)):
            try:
                txt = Path(p).read_text(encoding="utf-8", errors="ignore").strip()
                if not txt:
                    continue
                rel = os.path.relpath(p, folder)
                for i in range(0, min(len(txt), 12000), 500):
                    chunk = txt[i : i + 650].strip()
                    if len(chunk) >= 40:
                        docs.append({"title": f"{rel}#{i//500}", "text": chunk})
            except Exception:
                continue
    return docs


class ForkMindState:
    def __init__(
        self,
        model_dir: str,
        adapter_path: Optional[str],
        knowledge_dir: Optional[str],
        draft_model_dir: Optional[str] = None,
        draft_block_size: Optional[int] = None,
        dflash_verify_mode: str = "strict",
        engram_adapter_path: Optional[str] = None,
        peer_url: Optional[str] = None,
        peer_model: Optional[str] = None,
        peer_api_key: str = "",
        council_judge_url: Optional[str] = None,
        council_judge_model: Optional[str] = None,
        swarm_url: Optional[str] = None,
        swarm_model: Optional[str] = None,
        search_url: Optional[str] = None,
        cache_dir: Optional[str] = None,
        memory_dir: Optional[str] = None,
        kv_bits: Optional[int] = None,
        embed_model: Optional[str] = None,
        served_model_name: Optional[str] = None,
        max_batch_size: int = 8,
        peer_extra_body: Optional[dict] = None,
        council_judge_extra_body: Optional[dict] = None,
        swarm_extra_body: Optional[dict] = None,
        backend_url: Optional[str] = None,
        backend_model: Optional[str] = None,
        backend_api_key: str = "",
        ja_guard_model: Optional[str] = None,
    ):
        self.docs = load_knowledge_dir(knowledge_dir)
        self.embedder = ForkMindEmbedder(model_path=embed_model)
        mem_path = memory_dir or str(Path(__file__).resolve().parent / "memory_store")
        self._last_gm_sleep: Optional[dict] = None

        if backend_url:
            self.engine = None
            self.scheduler = None
            self.profile = None
            self.harness = None
            self.udr = None
            self.vision = None
            self.council = None
            self.backend = ExternalBackendClient(
                backend_url,
                backend_model or "default",
                api_key=backend_api_key,
            )
            self.served_model_name = served_model_name or backend_model or "forkmind"
            self.index = HybridKnowledgeIndex(self.docs) if HybridKnowledgeIndex is not None else None
            self.search_client = SearXNGClient(search_url) if (search_url and SearXNGClient is not None) else None
            self.peer = (
                PeerOracleClient(peer_url, model_id=peer_model, api_key=peer_api_key, extra_body=peer_extra_body)
                if (peer_url and PeerOracleClient is not None)
                else None
            )
            self.rescue = (
                KnowledgeRescue(self.index, search_client=self.search_client, peer=self.peer)
                if (self.index is not None and KnowledgeRescue is not None)
                else None
            )
            self.council_judge = (
                PeerOracleClient(council_judge_url, model_id=council_judge_model, timeout_sec=60.0, extra_body=council_judge_extra_body)
                if (council_judge_url and PeerOracleClient is not None)
                else self.peer
            )
            self.swarm_peer = (
                PeerOracleClient(swarm_url, model_id=swarm_model, timeout_sec=90.0, extra_body=swarm_extra_body)
                if (swarm_url and PeerOracleClient is not None)
                else None
            )
        else:
            if ForkMindEngine is None:
                from batcher import ContinuousBatchScheduler as _CBS
                from council import ForkMindCouncil as _FMC
                from engine import ForkMindEngine as _FME
                from harness import ForkMindHarness as _FMH
                from rescue import KnowledgeRescue as _KR, PeerOracleClient as _POC, SearXNGClient as _SXC
                from udr import ForkMindUDR as _UDR, HybridKnowledgeIndex as _HKI
            else:
                _CBS = ContinuousBatchScheduler
                _FMC = ForkMindCouncil
                _FME = ForkMindEngine
                _FMH = ForkMindHarness
                _KR = KnowledgeRescue
                _POC = PeerOracleClient
                _SXC = SearXNGClient
                _UDR = ForkMindUDR
                _HKI = HybridKnowledgeIndex

            self.backend = None
            self.engine = _FME(
                model_dir=model_dir,
                adapter_path=adapter_path,
                draft_model_dir=draft_model_dir,
                draft_block_size=draft_block_size,
                dflash_verify_mode=dflash_verify_mode,
                engram_adapter_path=engram_adapter_path,
                cache_dir=cache_dir,
                kv_bits=kv_bits,
            )
            self.profile = self.engine.profile
            self.served_model_name = served_model_name or self.profile.default_served_name
            self.harness = _FMH(self.engine)
            self.index = _HKI(self.docs)
            self.udr = _UDR(self.engine, self.index)
            self.search_client = _SXC(search_url) if search_url else None
            self.peer = _POC(peer_url, model_id=peer_model, api_key=peer_api_key, extra_body=peer_extra_body) if peer_url else None
            self.rescue = _KR(self.index, search_client=self.search_client, peer=self.peer)
            self.vision = ForkMindVision(model_dir=model_dir, profile=self.profile)
            self.scheduler = _CBS(self.engine, max_batch_size=max_batch_size)
            self.council_judge = (
                _POC(council_judge_url, model_id=council_judge_model, timeout_sec=60.0, extra_body=council_judge_extra_body)
                if council_judge_url
                else self.peer
            )
            self.swarm_peer = (
                _POC(swarm_url, model_id=swarm_model, timeout_sec=90.0, extra_body=swarm_extra_body)
                if swarm_url
                else None
            )
            self.council = _FMC(
                self.engine,
                self.scheduler,
                default_peer=self.council_judge,
                reasoning_peer=self.peer,
                swarm_peer=self.swarm_peer,
            )
            self.engine.init_gradient_memory(mem_path)

        self.ontology = OntologySQLiteStore(Path(mem_path) / "ontology.sqlite3")
        self.vault = BrainVault(Path(mem_path) / "brain")
        self.skills = SkillStore(Path(mem_path) / "skills")
        self.easymem = EasyMemStore(Path(mem_path) / "easymem.sqlite3")
        self.harness_zero = HarnessZeroStore(Path(mem_path) / "harness_zero")
        self.ja_guard = Qwen4JapaneseGuard(
            decision_model_path=ja_guard_model,
            decision_api_url=backend_url,
            decision_api_key=backend_api_key,
        )

        def _on_sleep_consolidate(cards: list[dict]) -> None:
            self.add_knowledge_dir(str(Path(mem_path) / "udr_cards"))
            try:
                self.ontology.ingest_memt_cards(cards)
            except Exception:
                pass
            try:
                self.vault.sync_from_ontology(self.ontology)
            except Exception:
                pass
            if self.engine is None or self.scheduler is None:
                return
            try:
                docs = [f"{c['topic']}: {c['fact']}" for c in cards if c.get("fact")]
                if docs:
                    self._last_gm_sleep = self.scheduler.run_exclusive(
                        lambda: self.engine.consolidate_gradient_memory(docs),
                        priority=10,
                    )
            except Exception as e:
                self._last_gm_sleep = {"status": "error", "error": str(e)}

        # Prefer MemT-trained Qwen4 (self.peer) or Judge for Sleep consolidation
        self.memory = MemTSleepManager(
            mem_path,
            sleep_peer=self.peer or self.council_judge,
            on_consolidate=_on_sleep_consolidate,
        )
        self.sleep_ctrl = SleepController(
            self.memory,
            self.ontology,
            self.vault,
            self.skills,
            state_path=Path(mem_path) / "sleep_state.json",
        )
        if (Path(mem_path) / "udr_cards").is_dir():
            self.add_knowledge_dir(str(Path(mem_path) / "udr_cards"))

    def gradient_memory_stats(self) -> dict:
        if self.engine is None:
            return {
                "enabled": False,
                "active": False,
                "num_docs": 0,
                "target_layers": [],
                "entries_per_layer": {},
                "gm_path": None,
                "last_consolidation": self._last_gm_sleep,
            }
        gm = self.engine.gradient_memory
        if gm is None or not gm.banks:
            return {
                "enabled": False,
                "active": False,
                "num_docs": 0,
                "target_layers": [],
                "entries_per_layer": {},
                "gm_path": str(self.engine.gm_path) if self.engine.gm_path else None,
                "last_consolidation": self._last_gm_sleep,
            }
        snap = gm.stats_snapshot()
        return {
            "enabled": True,
            **snap,
            "gm_path": str(self.engine.gm_path) if self.engine.gm_path else None,
            "last_consolidation": self._last_gm_sleep,
        }

    def add_knowledge_dir(self, folder: str) -> int:
        new_docs = load_knowledge_dir(folder)
        def _update():
            self.docs.extend(new_docs)
            if self.index is not None and HybridKnowledgeIndex is not None:
                self.index = HybridKnowledgeIndex(self.docs)
                if self.udr is not None:
                    self.udr.index = self.index
                if self.rescue is not None:
                    self.rescue.index = self.index
        if self.scheduler is not None:
            self.scheduler.run_exclusive(_update, priority=10)
        else:
            _update()
        return len(new_docs)


def classify_prompt(prompt: str) -> str:
    low = prompt.lower()
    if any(k in low for k in ("def ", "python", "function", "bug", "traceback", "```", "実装", "コード", "バグ")):
        return "coding"
    if any(k in low for k in ("json", "稟議", "<sleep_memory>", "箇条書き", "スキーマ")):
        return "ja_schema"
    if any(k in low for k in ("calculate", "compute", "probability", "how many", "求めよ", "計算", "確率")):
        return "math"
    return "general"


def make_handler(state: ForkMindState):
    primary_id = state.served_model_name
    chat_jobs: dict[str, dict] = {}
    chat_jobs_lock = threading.Lock()

    def _run_external_chat_job(job_id: str, body: dict):
        def _is_cancelled() -> bool:
            with chat_jobs_lock:
                job = chat_jobs.get(job_id)
                if not job or job["cancel"]:
                    if job:
                        job["status"] = "cancelled"
                        job["elapsed_sec"] = round(time.perf_counter() - job["t0"], 2)
                    return True
            return False

        def _add_tool_event(tool_name: str, tool_input: str, summary: str) -> int:
            with chat_jobs_lock:
                job = chat_jobs.get(job_id)
                if not job:
                    return -1
                ev = {"tool": tool_name, "input": tool_input, "status": "running", "summary": summary}
                job["tool_events"].append(ev)
                job["status_label"] = summary
                job["elapsed_sec"] = round(time.perf_counter() - job["t0"], 2)
                return len(job["tool_events"]) - 1

        def _update_tool_event(idx: int, status: str, summary: str) -> None:
            if idx < 0:
                return
            with chat_jobs_lock:
                job = chat_jobs.get(job_id)
                if job and idx < len(job["tool_events"]):
                    job["tool_events"][idx]["status"] = status
                    job["tool_events"][idx]["summary"] = summary
                    job["elapsed_sec"] = round(time.perf_counter() - job["t0"], 2)

        try:
            raw_messages = body.get("messages", [])
            include_memory = (body.get("forkmind_memory", True) is not False) and (body.get("use_memory", True) is not False)
            use_web = body.get("use_web", True) is not False
            if include_memory:
                enriched_messages, _ = enrich_messages_with_memory(
                    raw_messages, state.ontology, state.vault, state.skills, easymem=state.easymem, include_memory=True
                )
            else:
                enriched_messages = [dict(m) for m in raw_messages if isinstance(m, dict)]

            raw_last_user_text = ""
            for m in reversed(raw_messages):
                if isinstance(m, dict) and m.get("role") == "user":
                    raw_last_user_text = str(m.get("content") or "").strip()
                    break

            # Step 1: Auto-fetch any URLs directly pasted in the latest user message
            if use_web:
                last_user_idx = None
                for i in range(len(enriched_messages) - 1, -1, -1):
                    if enriched_messages[i].get("role") == "user":
                        last_user_idx = i
                        break
                if last_user_idx is not None:
                    last_text = str(enriched_messages[last_user_idx].get("content") or "")
                    pasted_urls = extract_urls(last_text, max_urls=3)
                    if pasted_urls:
                        fetched_blocks: list[str] = []
                        for u in pasted_urls:
                            if _is_cancelled():
                                return
                            ev_idx = _add_tool_event("fetch_url", u, f"ページ取得中: {u}")
                            res = fetch_url(u, max_chars=6000, timeout=10.0)
                            if res.get("ok"):
                                _update_tool_event(ev_idx, "done", f"取得完了: {res.get('title') or u} ({res.get('chars', 0)}文字)")
                            else:
                                _update_tool_event(ev_idx, "error", f"取得失敗: {res.get('error', 'error')}")
                            fetched_blocks.append(format_fetched_page(res))
                        enriched_messages[last_user_idx] = dict(enriched_messages[last_user_idx])
                        enriched_messages[last_user_idx]["content"] = (
                            last_text + "\n\n[添付URLの自動取得結果]\n" + "\n\n".join(fetched_blocks)
                        )

                # Inject tool-use instructions into system prompt
                if enriched_messages and enriched_messages[0].get("role") == "system":
                    enriched_messages[0] = dict(enriched_messages[0])
                    enriched_messages[0]["content"] = str(enriched_messages[0].get("content") or "") + "\n\n" + WEB_TOOL_SYSTEM_PROMPT
                else:
                    enriched_messages.insert(0, {"role": "system", "content": WEB_TOOL_SYSTEM_PROMPT})

            req_model = body.get("model")
            target_model = state.backend.default_model if (not req_model or req_model in ("forkmind", "default")) else str(req_model)
            max_rounds = 3 if use_web else 1

            for round_idx in range(max_rounds):
                if _is_cancelled():
                    return
                with chat_jobs_lock:
                    job = chat_jobs.get(job_id)
                    if job:
                        job["status_label"] = "回答生成中..." if round_idx > 0 else "生成中..."

                forward_payload = dict(body)
                forward_payload.pop("forkmind_memory", None)
                forward_payload.pop("use_memory", None)
                forward_payload.pop("use_web", None)
                forward_payload["model"] = target_model
                forward_payload["messages"] = enriched_messages
                forward_payload["stream"] = True

                buf = ""
                round_content = ""
                saw_tool_tag = False
                if round_idx > 0:
                    with chat_jobs_lock:
                        job = chat_jobs.get(job_id)
                        if job and job["reasoning"]:
                            job["reasoning"] += "\n---\n"

                for raw_chunk in state.backend.chat_completions_stream(forward_payload):
                    if _is_cancelled():
                        return
                    buf += raw_chunk.decode("utf-8", errors="replace")
                    lines = buf.split("\n")
                    buf = lines.pop()
                    for line in lines:
                        s = line.strip()
                        if not s.startswith("data:"):
                            continue
                        data_str = s[5:].strip()
                        if data_str == "[DONE]":
                            continue
                        try:
                            obj = json.loads(data_str)
                            delta = (obj.get("choices") or [{}])[0].get("delta") or {}
                            r_delta = delta.get("reasoning_content") or ""
                            c_delta = delta.get("content") or ""
                            if r_delta or c_delta:
                                if c_delta:
                                    round_content += c_delta
                                    if use_web and ("[[SEARCH:" in round_content or "[[FETCH:" in round_content or "<tool_call" in round_content or round_content.lstrip().startswith("[[")):
                                        saw_tool_tag = True
                                with chat_jobs_lock:
                                    job = chat_jobs.get(job_id)
                                    if job:
                                        if r_delta:
                                            job["reasoning"] += r_delta
                                            job["chunks"] += 1
                                        if c_delta:
                                            job["chunks"] += 1
                                            if saw_tool_tag:
                                                # Hide raw tool tags while streaming
                                                prefix = re.split(r"\[\[\s*(?:SEARCH|FETCH)|<tool_call", round_content, maxsplit=1)[0].strip()
                                                job["content"] = prefix
                                                job["status_label"] = "ツール呼び出し中..."
                                            else:
                                                job["content"] = round_content
                                        job["elapsed_sec"] = round(time.perf_counter() - job["t0"], 2)
                        except Exception:
                            pass

                # Check if model requested tool execution
                calls = parse_web_tool_calls(round_content) if (use_web and round_idx + 1 < max_rounds) else []
                if calls:
                    with chat_jobs_lock:
                        job = chat_jobs.get(job_id)
                        if job:
                            job["content"] = ""
                    tool_outputs: list[str] = []
                    for tc in calls[:3]:
                        if _is_cancelled():
                            return
                        t_name = tc["name"]
                        t_args = tc.get("arguments") or {}
                        if t_name == "web_search":
                            q = str(t_args.get("query") or "").strip()
                            ev_idx = _add_tool_event("web_search", q, f"Web検索中: {q}")
                            s_res = web_search(q, max_results=5, timeout=10.0)
                            if s_res.get("ok"):
                                _update_tool_event(ev_idx, "done", f"Web検索: {q} ({len(s_res.get('results', []))}件)")
                            else:
                                _update_tool_event(ev_idx, "error", f"Web検索失敗: {q}")
                            tool_outputs.append(format_search_results(s_res))
                        elif t_name == "fetch_url":
                            u = str(t_args.get("url") or "").strip()
                            ev_idx = _add_tool_event("fetch_url", u, f"ページ取得中: {u}")
                            f_res = fetch_url(u, max_chars=6000, timeout=10.0)
                            if f_res.get("ok"):
                                _update_tool_event(ev_idx, "done", f"取得完了: {f_res.get('title') or u}")
                            else:
                                _update_tool_event(ev_idx, "error", f"取得失敗: {f_res.get('error', 'error')}")
                            tool_outputs.append(format_fetched_page(f_res))

                    enriched_messages.append({"role": "assistant", "content": round_content})
                    is_next_final = (round_idx + 2 >= max_rounds)
                    if is_next_final:
                        followup_instr = (
                            "以下はツール実行結果です。これ以上の [[SEARCH:...]] や [[FETCH:...]] コマンドは絶対に出力せず、"
                            "取得済みの情報だけを根拠としてユーザーに日本語で分かりやすく最終回答を書いてください。"
                            "情報源のURLは `[タイトル](URL)` で明記してください。\n\n"
                        )
                    else:
                        followup_instr = (
                            "以下はツール実行結果です。十分な情報があれば追加検索せず、そのままユーザーに日本語で分かりやすく回答してください。"
                            "情報源のURLは `[タイトル](URL)` で明記してください。\n\n"
                        )
                    enriched_messages.append({
                        "role": "user",
                        "content": followup_instr + "\n\n".join(tool_outputs),
                    })
                    continue

                # Final round: strip any stray tool_call tags + Qwen4-only JA purity guard
                final_text = strip_tool_calls(round_content) if use_web else round_content
                if final_text and is_qwen4_model(target_model) and body.get("ja_guard", True) is not False:
                    def _regen_qwen4(fix_instr: str) -> str:
                        regen_msgs = list(enriched_messages) + [
                            {"role": "assistant", "content": final_text},
                            {"role": "user", "content": fix_instr},
                        ]
                        regen_payload = dict(forward_payload)
                        regen_payload["messages"] = regen_msgs
                        regen_payload["stream"] = False
                        regen_payload["temperature"] = 0.2
                        r_obj = state.backend.chat_completions(regen_payload)
                        return str(((r_obj.get("choices") or [{}])[0].get("message") or {}).get("content") or "")

                    guarded_text, g_meta = state.ja_guard.guard_and_regenerate(
                        model_id=target_model,
                        user_prompt=raw_last_user_text,
                        initial_text=final_text,
                        regenerate_fn=_regen_qwen4,
                    )
                    if g_meta.get("retries", 0) > 0:
                        final_text = guarded_text
                        _add_tool_event(
                            "ja_guard",
                            target_model,
                            f"日本語チェック再生成 ({g_meta['retries']}回 / {g_meta['verdict']})",
                        )
                final_reasoning = ""
                final_tools: list[dict] = []
                was_cancelled = False
                with chat_jobs_lock:
                    job = chat_jobs.get(job_id)
                    if job and job["status"] == "running":
                        was_cancelled = bool(job["cancel"])
                        job["content"] = final_text
                        job["status"] = "cancelled" if was_cancelled else "done"
                        job["status_label"] = ""
                        job["elapsed_sec"] = round(time.perf_counter() - job["t0"], 2)
                        final_reasoning = str(job.get("reasoning") or "")
                        final_tools = list(job.get("tool_events") or [])
                if not was_cancelled and raw_last_user_text and final_text:
                    if include_memory:
                        try:
                            state.easymem.add_turn("user", raw_last_user_text, session_id=str(body.get("session_id") or "webui"))
                            state.easymem.add_turn("assistant", final_text, session_id=str(body.get("session_id") or "webui"))
                        except Exception:
                            pass
                    if final_tools or len(final_reasoning) >= 400:
                        try:
                            state.harness_zero.record_trajectory(
                                source_harness="web_tools" if final_tools else "reasoning_chain",
                                user_prompt=raw_last_user_text,
                                teacher_response=final_text,
                                reasoning=final_reasoning,
                                tool_events=final_tools,
                                model_id=target_model,
                            )
                        except Exception:
                            pass
                return

            with chat_jobs_lock:
                job = chat_jobs.get(job_id)
                if job and job["status"] == "running":
                    job["status"] = "cancelled" if job["cancel"] else "done"
                    job["status_label"] = ""
                    job["elapsed_sec"] = round(time.perf_counter() - job["t0"], 2)
        except Exception as e:
            with chat_jobs_lock:
                job = chat_jobs.get(job_id)
                if job:
                    job["status"] = "error"
                    job["error"] = str(e)
                    job["elapsed_sec"] = round(time.perf_counter() - job["t0"], 2)
    model_ids = [primary_id]
    for alias in ("forkmind", "forkmind-fast", "forkmind-engram", "forkmind-udr", "forkmind-deep", "forkmind-council"):
        if alias not in model_ids:
            model_ids.append(alias)
    if state.backend is not None and state.backend.default_model not in model_ids:
        model_ids.append(state.backend.default_model)
    MODELS = [{"id": mid, "object": "model", "owned_by": "forkmind"} for mid in model_ids]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_sse(self, obj: dict):
            self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.flush()

        def _send_html(self, html: str):
            raw = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            if path in ("/", "/chat"):
                self._send_html(CHAT_HTML)
                return
            if path == "/settings":
                self._send_html(SETTINGS_HTML)
                return
            if path == "/v1/config":
                self._send_json(200, load_app_config())
                return
            if path.startswith("/v1/chat/jobs/"):
                job_id = path[len("/v1/chat/jobs/"):].strip("/")
                with chat_jobs_lock:
                    job = chat_jobs.get(job_id)
                    snap = {
                        "id": job["id"],
                        "status": job["status"],
                        "status_label": job.get("status_label", ""),
                        "content": job["content"],
                        "reasoning": job["reasoning"],
                        "tool_events": list(job.get("tool_events") or []),
                        "chunks": job["chunks"],
                        "elapsed_sec": round(time.perf_counter() - job["t0"], 2) if job["status"] == "running" else job["elapsed_sec"],
                        "error": job["error"],
                    } if job else None
                if snap is None:
                    self._send_json(404, {"error": "job not found"})
                else:
                    self._send_json(200, snap)
                return
            if path in ("/ui", "/dashboard"):
                self._send_html(DASHBOARD_HTML)
                return
            if path == "/health":
                if state.backend is not None:
                    self._send_json(200, {
                        "status": "ok",
                        "engine": "ForkMind-v2.0",
                        "backend_mode": "external",
                        "backend_url": state.backend.base_url,
                        "backend_model": state.backend.default_model,
                        "served_model": primary_id,
                        "model_family": "external",
                        "model_type": "external",
                        "hidden_size": 0,
                        "dflash_enabled": False,
                        "engram_enabled": False,
                        "engram_mode": "off",
                        "peer_oracle": state.peer.model_id if state.peer else None,
                        "council_judge": state.council_judge.model_id if state.council_judge else "self",
                        "swarm_peer": state.swarm_peer.model_id if state.swarm_peer else None,
                        "search_url": state.search_client.base_url if state.search_client else None,
                        "cache_dir": None,
                        "kv_bits": None,
                        "embed_model": state.embedder.model_name if state.embedder.available else None,
                        "vision_supported": False,
                        "embed_stats": state.embedder.stats,
                        "memory_stats": state.memory.stats,
                        "gradient_memory": state.gradient_memory_stats(),
                        "ontology": state.ontology.stats(),
                        "easymem": state.easymem.stats(),
                        "harness_zero": state.harness_zero.stats(),
                        "ja_guard": state.ja_guard.stats,
                        "active_batch_size": 0,
                        "queue_depth": 0,
                        "prefix_cache_entries": 0,
                        "udr_docs": state.index.N if state.index else len(state.docs),
                        "rescue_stats": state.rescue.stats if state.rescue else {},
                    })
                    return
                self._send_json(200, {
                    "status": "ok",
                    "engine": "ForkMind-v2.0",
                    "backend_mode": "local",
                    "served_model": primary_id,
                    "model_family": state.profile.family,
                    "model_type": state.profile.model_type,
                    "hidden_size": state.profile.hidden_size,
                    "dflash_enabled": state.engine.draft is not None,
                    "engram_enabled": state.engine.engram is not None,
                    "engram_mode": state.engine.engram.mode if state.engine.engram else "off",
                    "peer_oracle": state.peer.model_id if state.peer else None,
                    "council_judge": state.council_judge.model_id if state.council_judge else "self",
                    "swarm_peer": state.swarm_peer.model_id if state.swarm_peer else None,
                    "search_url": state.search_client.base_url if state.search_client else None,
                    "cache_dir": str(state.engine.cache_dir) if state.engine.cache_dir else None,
                    "kv_bits": state.engine.kv_bits,
                    "embed_model": state.embedder.model_name if state.embedder.available else None,
                    "vision_supported": state.vision.supported,
                    "embed_stats": state.embedder.stats,
                    "vision_stats": state.vision.stats,
                    "council_stats": state.council.stats,
                    "memory_stats": state.memory.stats,
                    "easymem": state.easymem.stats(),
                    "harness_zero": state.harness_zero.stats(),
                    "gradient_memory": state.gradient_memory_stats(),
                    "active_batch_size": state.scheduler.active_batch_size,
                    "queue_depth": state.scheduler.queue_depth,
                    "batch_stats": state.scheduler.stats,
                    "prefix_cache_entries": len(state.engine.prefix_cache),
                    "udr_docs": state.index.N,
                    "stats": state.engine.stats,
                    "engram_stats": state.engine.engram.stats if state.engine.engram else {},
                    "rescue_stats": state.rescue.stats,
                })
            elif path == "/v1/memory/stats":
                self._send_json(200, {
                    "stats": state.memory.stats,
                    "gradient_memory": state.gradient_memory_stats(),
                    "ontology": state.ontology.stats(),
                    "cards": state.memory.cards[-30:],
                })
            elif path == "/v1/memory/ontology/query":
                subj = qs.get("subject", [None])[0]
                rel = qs.get("relation", [None])[0]
                obj = qs.get("object", [None])[0]
                as_of = qs.get("as_of", [None])[0]
                inferred_raw = qs.get("inferred", ["true"])[0]
                include_inferred = str(inferred_raw).strip().lower() not in ("0", "false", "no")
                max_hops = int(qs.get("max_hops", ["3"])[0])
                facts = state.ontology.query_facts(
                    subject_id=subj,
                    relation=rel,
                    object_id=obj,
                    as_of=as_of,
                    include_inferred=include_inferred,
                    max_hops=max_hops,
                )
                self._send_json(200, {"facts": facts, "count": len(facts)})
            elif path == "/v1/memory/ontology/search":
                q = qs.get("q", [""])[0]
                top_k = int(qs.get("top_k", ["5"])[0])
                as_of = qs.get("as_of", [None])[0]
                hits = state.ontology.search(q, top_k=top_k, as_of=as_of)
                self._send_json(200, {"hits": hits, "count": len(hits)})
            elif path == "/v1/memory/ontology/stats":
                self._send_json(200, state.ontology.stats())
            elif path == "/v1/memory/prefix":
                self._send_json(200, {
                    "stable_prefix": state.ontology.render_stable_prefix(),
                    "dynamic_delta": state.ontology.render_dynamic_delta(),
                    "vault_stable_prefix": state.vault.read_stable_prefix(),
                    "vault_dynamic_index": state.vault.read_dynamic_index(),
                    "active_skills_index": state.skills.render_active_index(),
                })
            elif path == "/v1/memory/vault/search":
                q = qs.get("q", [""])[0]
                top_k = int(qs.get("top_k", ["5"])[0])
                hits = state.vault.search_notes(q, top_k=top_k)
                self._send_json(200, {"hits": hits, "count": len(hits)})
            elif path == "/v1/memory/sleep/status":
                self._send_json(200, state.sleep_ctrl.status())
            elif path == "/v1/memory/skills":
                self._send_json(200, {
                    "skills": state.skills.list_skills(),
                    "active_index": state.skills.render_active_index(),
                })
            elif path == "/v1/memory/easymem/stats":
                self._send_json(200, state.easymem.stats())
            elif path == "/v1/memory/easymem/search":
                q = qs.get("q", [""])[0]
                top_k = int(qs.get("top_k", ["4"])[0])
                lines, em_meta = state.easymem.build_memory_lines(q, top_k=top_k)
                hits = state.easymem.retrieve(q, top_k=top_k)
                self._send_json(200, {"hits": hits, "lines": [l[1] for l in lines], "meta": em_meta})
            elif path == "/v1/harness-zero/stats":
                self._send_json(200, state.harness_zero.stats())
            elif path == "/v1/models":
                if state.backend is not None:
                    self._send_json(200, {
                        "object": "list",
                        "data": MODELS,
                        "backend_mode": "external",
                        "backend_url": state.backend.base_url,
                        "backend_model": state.backend.default_model,
                    })
                else:
                    self._send_json(200, {"object": "list", "data": MODELS})
            elif path == "/v1/stats":
                if state.backend is not None:
                    self._send_json(200, {
                        "engine": "ForkMind-v2.0",
                        "backend_mode": "external",
                        "backend_url": state.backend.base_url,
                        "backend_model": state.backend.default_model,
                        "served_model": primary_id,
                        "model_family": "external",
                        "dflash_enabled": False,
                        "engram_enabled": False,
                        "peer_oracle": state.peer.model_id if state.peer else None,
                        "council_judge": state.council_judge.model_id if state.council_judge else "self",
                        "search_url": state.search_client.base_url if state.search_client else None,
                        "active_batch_size": 0,
                        "queue_depth": 0,
                        "prefix_cache_entries": 0,
                        "udr_docs": state.index.N if state.index else len(state.docs),
                    })
                    return
                self._send_json(200, {
                    "engine": "ForkMind-v2.0",
                    "served_model": primary_id,
                    "model_family": state.profile.family,
                    "dflash_enabled": state.engine.draft is not None,
                    "engram_enabled": state.engine.engram is not None,
                    "peer_oracle": state.peer.model_id if state.peer else None,
                    "council_judge": state.council_judge.model_id if state.council_judge else "self",
                    "search_url": state.search_client.base_url if state.search_client else None,
                    "active_batch_size": state.scheduler.active_batch_size,
                    "queue_depth": state.scheduler.queue_depth,
                    "batch_stats": state.scheduler.stats,
                    "engine_stats": state.engine.stats,
                    "engram_stats": state.engine.engram.stats if state.engine.engram else {},
                    "rescue_stats": state.rescue.stats,
                    "prefix_cache_entries": len(state.engine.prefix_cache),
                    "prefix_cache_lens": [len(k[1]) if isinstance(k, tuple) and len(k) == 2 and isinstance(k[0], str) else len(k) for k in state.engine.prefix_cache.keys()],
                    "cartridges": list(state.engine.cartridges.keys()),
                    "udr_docs": state.index.N,
                })
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

            if self.path == "/v1/knowledge/index":
                n = state.add_knowledge_dir(body.get("folder", ""))
                self._send_json(200, {"indexed_chunks": n, "total_docs": state.index.N if state.index else len(state.docs)})
                return

            if self.path == "/v1/memory/add":
                res = state.memory.add_episode(
                    text=str(body.get("text", "")),
                    role=str(body.get("role", "user")),
                    tags=body.get("tags"),
                    topic=body.get("topic"),
                )
                self._send_json(200, res)
                return

            if self.path == "/v1/memory/upsert":
                res = state.memory.upsert_decision(
                    topic=str(body.get("topic", "")),
                    fact=str(body.get("fact") or body.get("text") or ""),
                    role=str(body.get("role", "user")),
                )
                self._send_json(200, res)
                return

            if self.path == "/v1/memory/search":
                hits = state.memory.recall(str(body.get("query", "")), top_k=int(body.get("top_k", 4)))
                self._send_json(200, {"hits": hits, "stats": state.memory.stats})
                return

            if self.path == "/v1/memory/sleep":
                res = state.memory.run_sleep(force=bool(body.get("force", False)))
                res["gradient_memory"] = state.gradient_memory_stats()
                self._send_json(200, res)
                return

            if self.path == "/v1/memory/vault/sync":
                self._send_json(200, state.vault.sync_from_ontology(state.ontology))
                return

            if self.path == "/v1/memory/reflect":
                self._send_json(200, state.sleep_ctrl.reflect(force=bool(body.get("force", False))))
                return

            if self.path == "/v1/memory/ruminate":
                self._send_json(200, state.sleep_ctrl.ruminate())
                return

            if self.path == "/v1/memory/meditate":
                self._send_json(200, state.sleep_ctrl.meditate())
                return

            if self.path == "/v1/memory/dream":
                self._send_json(200, state.sleep_ctrl.dream(max_hypotheses=int(body.get("max_hypotheses", 5))))
                return

            if self.path == "/v1/memory/sleep/start":
                self._send_json(200, state.sleep_ctrl.start_background(poll_interval=float(body.get("poll_interval", 1.0))))
                return

            if self.path == "/v1/memory/sleep/wake":
                self._send_json(200, state.sleep_ctrl.wake())
                return

            if self.path == "/v1/memory/skills/propose":
                try:
                    res = state.skills.propose(
                        name=str(body.get("name", "")),
                        title=str(body.get("title") or body.get("name") or ""),
                        body=str(body.get("body", "")),
                        trigger=str(body.get("trigger", "")),
                        origin=str(body.get("origin", "user")),
                        source_failures=body.get("source_failures"),
                    )
                    self._send_json(200, res)
                except ValueError as e:
                    self._send_json(400, {"error": str(e)})
                return

            if self.path == "/v1/memory/skills/promote":
                try:
                    res = state.skills.promote(
                        name=str(body.get("name", "")),
                        verified_by=str(body.get("verified_by", "regression")),
                    )
                    self._send_json(200, res)
                except ValueError as e:
                    self._send_json(400, {"error": str(e)})
                return

            if self.path == "/v1/memory/skills/rollback":
                try:
                    res = state.skills.rollback(name=str(body.get("name", "")))
                    self._send_json(200, res)
                except ValueError as e:
                    self._send_json(400, {"error": str(e)})
                return

            if self.path == "/v1/memory/ontology/assert":
                try:
                    subj_id = str(body.get("subject_id") or body.get("subject") or "").strip()
                    if subj_id and body.get("subject_name"):
                        state.ontology.upsert_entity(
                            entity_id=subj_id,
                            name=str(body["subject_name"]),
                            class_name=str(body.get("subject_class") or "Entity"),
                            summary=str(body.get("subject_summary") or ""),
                            aliases=body.get("subject_aliases"),
                        )
                    obj_id = body.get("object_id") if body.get("object_id") is not None else body.get("object")
                    if obj_id and body.get("object_name"):
                        state.ontology.upsert_entity(
                            entity_id=str(obj_id),
                            name=str(body["object_name"]),
                            class_name=str(body.get("object_class") or "Entity"),
                            summary=str(body.get("object_summary") or ""),
                            aliases=body.get("object_aliases"),
                        )
                    res = state.ontology.assert_fact(
                        subject_id=subj_id,
                        relation=str(body.get("relation") or "").strip(),
                        object_id=str(obj_id) if obj_id is not None else None,
                        object_literal=body.get("object_literal"),
                        valid_from=body.get("valid_from"),
                        recorded_at=body.get("recorded_at"),
                        source=str(body.get("source") or "user"),
                        trust=int(body.get("trust", 3)),
                        confidence=float(body.get("confidence", 1.0)),
                        supersede=body.get("supersede"),
                    )
                    self._send_json(200, res)
                except ValueError as e:
                    self._send_json(400, {"error": str(e)})
                return

            if self.path == "/v1/embeddings":
                raw_in = body.get("input", [])
                texts = [raw_in] if isinstance(raw_in, str) else [str(x) for x in raw_in]
                dims = body.get("dimensions")
                try:
                    vecs, tok_cnt = state.embedder.embed(texts, dimensions=dims)
                except Exception as e:
                    self._send_json(500, {"error": {"message": str(e), "type": "embedding_error"}})
                    return
                self._send_json(200, {
                    "object": "list",
                    "data": [
                        {"object": "embedding", "index": i, "embedding": v}
                        for i, v in enumerate(vecs)
                    ],
                    "model": body.get("model") or state.embedder.model_name,
                    "usage": {"prompt_tokens": tok_cnt, "total_tokens": tok_cnt},
                })
                return

            if self.path in ("/v1/messages", "/v1/responses"):
                is_anthropic = self.path == "/v1/messages"
                norm = anthropic_to_openai_request(body, primary_id) if is_anthropic else responses_to_openai_request(body, primary_id)
                model_id = norm["model"]
                tools = norm.get("tools")
                tool_choice = norm.get("tool_choice")
                response_format = norm.get("response_format")
                messages = prepare_messages_for_tools_and_schema(
                    norm["messages"], tools=tools, tool_choice=tool_choice, response_format=response_format
                )
                enable_think = str(norm.get("reasoning_effort", "none")).lower() not in ("none", "off", "false", "")
                priority = parse_priority(body, self.headers)
                full_ids, sys_boundary = format_chat_with_boundary(
                    state.engine.tok, state.profile, messages, enable_think=enable_think
                )
                prompt_tokens = len(full_ids)
                t0 = time.perf_counter()
                out_q, _ = state.scheduler.submit_decode(
                    token_ids=full_ids,
                    system_boundary=sys_boundary,
                    max_tokens=norm["max_tokens"],
                    temperature=norm["temperature"],
                    top_p=norm["top_p"],
                    priority=priority,
                    engram_mode="entropy",
                )
                gen_ids: list[int] = []
                meta_info = {"cached_tokens": 0, "new_prefill_tokens": prompt_tokens, "prefill_ms": 0.0}
                decode_sec = 1e-6
                while True:
                    ev = out_q.get()
                    if ev.kind == "meta":
                        meta_info.update(ev.meta)
                    elif ev.kind == "token":
                        gen_ids.append(ev.tok_id)
                    elif ev.kind in ("done", "error"):
                        decode_sec = max(float(ev.meta.get("decode_sec", 1e-6)), 1e-6)
                        break

                raw_text = state.engine.tok.decode(gen_ids, skip_special_tokens=True).strip()
                text, reasoning_text = clean_model_output(raw_text, state.profile, keep_thinking=enable_think)
                parsed_tcs, rem_text = parse_tool_calls(text, tools) if tools else ([], text)
                if parsed_tcs:
                    text = rem_text or None
                elif response_format:
                    text, _ = extract_and_validate_json(text, response_format)

                comp_tokens = len(gen_ids)
                cached_toks = int(meta_info.get("cached_tokens", 0))
                if is_anthropic:
                    resp_obj = openai_to_anthropic_response(
                        model_id, text, reasoning_text, parsed_tcs, prompt_tokens, comp_tokens, cached_toks
                    )
                    if norm.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()
                        msg_start = dict(resp_obj)
                        msg_start["content"] = []
                        self.wfile.write(f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'message': msg_start}, ensure_ascii=False)}\n\n".encode("utf-8"))
                        for idx_b, blk in enumerate(resp_obj["content"]):
                            self.wfile.write(f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': idx_b, 'content_block': blk}, ensure_ascii=False)}\n\n".encode("utf-8"))
                            if blk.get("type") == "text":
                                self.wfile.write(f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': idx_b, 'delta': {'type': 'text_delta', 'text': blk['text']}}, ensure_ascii=False)}\n\n".encode("utf-8"))
                            self.wfile.write(f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': idx_b})}\n\n".encode("utf-8"))
                        self.wfile.write(f"event: message_delta\ndata: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': resp_obj['stop_reason']}, 'usage': {'output_tokens': comp_tokens}})}\n\n".encode("utf-8"))
                        self.wfile.write(b"event: message_stop\ndata: {\"type\": \"message_stop\"}\n\n")
                        self.wfile.flush()
                        return
                    self._send_json(200, resp_obj)
                    return

                fm_meta = {
                    "tok_per_sec": round(comp_tokens / decode_sec, 1),
                    "cached_tokens": cached_toks,
                    "elapsed_sec": round(time.perf_counter() - t0, 3),
                }
                self._send_json(200, openai_to_responses_response(
                    model_id, text, parsed_tcs, prompt_tokens, comp_tokens, cached_toks, fm_meta
                ))
                return

            if self.path == "/v1/config":
                saved = save_app_config(body)
                if state.backend is not None and saved.get("backend_model"):
                    state.backend.default_model = str(saved["backend_model"])
                if saved.get("ja_guard_model") is not None:
                    state.ja_guard.decision_model_path = str(saved["ja_guard_model"]) or None
                self._send_json(200, {"ok": True, "config": saved})
                return

            if self.path == "/v1/config/probe_models":
                probe_url = str(body.get("backend_url") or (state.backend.base_url if state.backend else "")).strip()
                probe_key = str(body.get("backend_api_key") or (state.backend.api_key if state.backend else ""))
                if not probe_url:
                    self._send_json(400, {"ok": False, "error": "backend_url is empty"})
                    return
                probe = ExternalBackendClient(probe_url, "default", api_key=probe_key, timeout=8.0)
                self._send_json(200, probe.health())
                return

            if self.path == "/v1/admin/restart":
                self._send_json(200, {"ok": True, "restarting": True})
                threading.Timer(0.25, lambda: os._exit(42)).start()
                return

            if self.path == "/v1/memory/easymem/add":
                res = state.easymem.add_turn(
                    role=str(body.get("role", "user")),
                    text=str(body.get("text", "")),
                    session_id=str(body.get("session_id", "default")),
                    speaker=str(body.get("speaker", "")),
                    ts_iso=body.get("ts_iso"),
                    origin=str(body.get("origin", "user")),
                    is_anchor=body.get("is_anchor"),
                )
                self._send_json(200, res)
                return

            if self.path == "/v1/harness-zero/record":
                res = state.harness_zero.record_trajectory(
                    source_harness=str(body.get("source_harness", "manual")),
                    user_prompt=str(body.get("user_prompt", "")),
                    teacher_response=str(body.get("teacher_response", "")),
                    reasoning=str(body.get("reasoning", "")),
                    tool_events=body.get("tool_events") or [],
                    model_id=str(body.get("model_id", primary_id)),
                )
                self._send_json(200, res)
                return

            if self.path == "/v1/harness-zero/export":
                res = state.harness_zero.export_mlx_lora_dataset(
                    out_dir=body.get("out_dir"),
                    min_quality=float(body.get("min_quality", 0.65)),
                    base_model_path=str(body.get("base_model_path") or "<MODEL_DIR>"),
                )
                self._send_json(200, res)
                return

            if self.path == "/v1/chat/jobs":
                if state.backend is None:
                    self._send_json(400, {"error": "background jobs require external backend mode"})
                    return
                job_id = uuid.uuid4().hex[:12]
                with chat_jobs_lock:
                    if len(chat_jobs) >= 50:
                        oldest_key = next(iter(chat_jobs))
                        chat_jobs.pop(oldest_key, None)
                    chat_jobs[job_id] = {
                        "id": job_id,
                        "status": "running",
                        "status_label": "開始中...",
                        "content": "",
                        "reasoning": "",
                        "tool_events": [],
                        "chunks": 0,
                        "error": None,
                        "cancel": False,
                        "t0": time.perf_counter(),
                        "elapsed_sec": 0.0,
                    }
                threading.Thread(target=_run_external_chat_job, args=(job_id, body), daemon=True).start()
                self._send_json(200, {"job_id": job_id})
                return

            if self.path.startswith("/v1/chat/jobs/") and self.path.endswith("/cancel"):
                job_id = self.path[len("/v1/chat/jobs/"):-len("/cancel")].strip("/")
                with chat_jobs_lock:
                    job = chat_jobs.get(job_id)
                    if job:
                        job["cancel"] = True
                self._send_json(200, {"ok": True, "job_id": job_id})
                return

            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return

            with state.sleep_ctrl.user_request_guard():
                self._handle_chat_completions(body)
            return

        def _handle_external_chat_completions(self, body: dict):
            raw_messages = body.get("messages", [])
            include_memory = body.get("forkmind_memory", True) is not False
            if include_memory:
                enriched_messages, mem_meta = enrich_messages_with_memory(
                    raw_messages,
                    state.ontology,
                    state.vault,
                    state.skills,
                    easymem=state.easymem,
                    include_memory=True,
                )
            else:
                enriched_messages = [dict(m) for m in raw_messages if isinstance(m, dict)]
                mem_meta = {
                    "stable_prefix_bytes": 0,
                    "dynamic_context_bytes": 0,
                    "facts_injected": 0,
                    "vault_hits": 0,
                    "as_of": None,
                }

            req_model = body.get("model")
            if not req_model or req_model in ("forkmind", "default"):
                target_model = state.backend.default_model
            else:
                target_model = str(req_model)

            forward_payload = dict(body)
            forward_payload.pop("forkmind_memory", None)
            forward_payload["model"] = target_model
            forward_payload["messages"] = enriched_messages

            stream = bool(body.get("stream", False))
            try:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    for chunk in state.backend.chat_completions_stream(forward_payload):
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    return

                resp = state.backend.chat_completions(forward_payload)
                if isinstance(resp, dict):
                    resp["forkmind_memory_meta"] = mem_meta
                self._send_json(200, resp)
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace") if e.fp else str(e)
                try:
                    err_obj = json.loads(err_body)
                except Exception:
                    err_obj = {"error": {"message": err_body, "type": "external_backend_http_error"}}
                self._send_json(e.code, err_obj)
            except Exception as e:
                self._send_json(502, {"error": {"message": str(e), "type": "external_backend_error"}})

        def _handle_chat_completions(self, body: dict):
            if state.backend is not None:
                self._handle_external_chat_completions(body)
                return
            model_id = body.get("model", primary_id)
            raw_messages = body.get("messages", [])
            tools = body.get("tools")
            tool_choice = body.get("tool_choice")
            response_format = body.get("response_format")

            # Multimodal Vision Fast-Route (`image_url` / base64 image blocks)
            if message_has_images(raw_messages):
                max_tokens = int(body.get("max_tokens", 512))
                temperature = float(body.get("temperature", 0.0))
                stream = bool(body.get("stream", False))
                effort = str(body.get("reasoning_effort", "none")).lower()
                enable_think = effort not in ("none", "off", "false", "")
                priority = parse_priority(body, self.headers)
                cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                created = int(time.time())
                try:
                    ans, reas, comp_toks, dt_v = state.scheduler.run_exclusive(
                        lambda: state.vision.generate(
                            raw_messages, max_tokens=max_tokens, temperature=temperature, enable_think=enable_think
                        ),
                        priority=priority,
                    )
                except Exception as e:
                    self._send_json(500, {"error": {"message": str(e), "type": "vision_error"}})
                    return
                usage_v = {"prompt_tokens": 0, "completion_tokens": comp_toks, "total_tokens": comp_toks}
                meta_v = {"mode": "vision", "elapsed_sec": dt_v}
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    self._send_sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ans}, "finish_reason": "stop"}], "usage": usage_v, "forkmind_meta": meta_v})
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                msg_v: dict = {"role": "assistant", "content": ans}
                if reas:
                    msg_v["reasoning_content"] = reas
                self._send_json(200, {
                    "id": cid, "object": "chat.completion", "created": created, "model": model_id,
                    "choices": [{"index": 0, "message": msg_v, "finish_reason": "stop"}],
                    "usage": usage_v, "forkmind_meta": meta_v,
                })
                return

            messages = prepare_messages_for_tools_and_schema(
                raw_messages, tools=tools, tool_choice=tool_choice, response_format=response_format
            )
            use_memory = bool(body.get("use_memory", False))
            if use_memory:
                last_u = next((str(m.get("content", "")) for m in reversed(messages) if m.get("role") == "user"), "")
                mem_ctx = state.memory.format_memory_context(last_u, top_k=int(body.get("memory_top_k", 4)))
                if mem_ctx:
                    if messages and messages[0].get("role") == "system":
                        messages[0] = {"role": "system", "content": messages[0]["content"] + "\n\n" + mem_ctx}
                    else:
                        messages.insert(0, {"role": "system", "content": mem_ctx})
            has_gm = state.engine.gradient_memory is not None and bool(state.engine.gradient_memory.banks)
            gm_req = body.get("gradient_memory")
            if gm_req is None:
                gm_mode = "mors" if (use_memory and has_gm) else "off"
            elif isinstance(gm_req, bool):
                gm_mode = "mors" if (gm_req and has_gm) else "off"
            else:
                s_gm = str(gm_req).strip().lower()
                gm_mode = s_gm if s_gm in ("mors", "always", "off") else "off"
            max_tokens = int(body.get("max_tokens", 1024))
            temperature = float(body.get("temperature", 0.0))
            top_p = float(body.get("top_p", 0.95))
            stream = bool(body.get("stream", False))
            effort = str(body.get("reasoning_effort", "none")).lower()
            enable_think = effort not in ("none", "off", "false", "")
            priority = parse_priority(body, self.headers)

            engram_req = body.get("engram")
            if engram_req is None:
                engram_mode = "always" if model_id == "forkmind-engram" else "entropy"
            elif isinstance(engram_req, bool):
                engram_mode = "entropy" if engram_req else "off"
            else:
                engram_mode = str(engram_req).lower() if str(engram_req).lower() in ("off", "entropy", "always") else "entropy"

            rescue_req = body.get("rescue")
            if rescue_req is None:
                rescue_mode = "off" if model_id == "forkmind-fast" else "auto"
            elif isinstance(rescue_req, bool):
                rescue_mode = "on" if rescue_req else "off"
            else:
                rescue_mode = str(rescue_req).lower() if str(rescue_req).lower() in ("auto", "on", "off") else "auto"

            user_prompt = ""
            sys_prompt = None
            for m in messages:
                if m.get("role") == "system":
                    sys_prompt = m.get("content", "")
                elif m.get("role") == "user":
                    user_prompt = m.get("content", "")
            gm_active = state.engine.should_activate_gradient_memory(user_prompt, mode=gm_mode)

            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            t0 = time.perf_counter()

            if model_id == "forkmind-council":
                judge_spec = str(body.get("judge_url") or body.get("judge") or "peer")
                judge_model = body.get("judge_model")
                n_branches = int(body.get("n_branches", 3))
                peers = body.get("peers")
                verify_code = bool(body.get("verify_code", False))
                verify_script = body.get("verify_script")
                preset = body.get("preset")
                blackboard_rounds = int(body.get("blackboard_rounds", 1))
                try:
                    check_council_extra_bodies(body)
                except ValueError as e:
                    self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                    return
                text, c_meta = state.council.solve(
                    messages=messages,
                    max_tokens=max_tokens,
                    n_branches=n_branches,
                    judge_spec=judge_spec,
                    judge_model=judge_model,
                    peers=peers,
                    verify_code=verify_code,
                    verify_script=verify_script,
                    preset=preset,
                    blackboard_rounds=blackboard_rounds,
                    priority=priority,
                    judge_extra_body=body.get("judge_extra_body"),
                )
                comp_tokens = len(state.engine.tok.encode(text, add_special_tokens=False))
                prompt_tokens = len(format_chat_with_boundary(state.engine.tok, state.profile, messages, enable_think=False)[0])
                usage_c = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": comp_tokens,
                    "total_tokens": prompt_tokens + comp_tokens,
                    "prompt_tokens_details": {"cached_tokens": 0},
                }
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    self._send_sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id, "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": "stop"}], "usage": usage_c, "forkmind_meta": c_meta})
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                self._send_json(200, {
                    "id": cid, "object": "chat.completion", "created": created, "model": model_id,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    "usage": usage_c,
                    "forkmind_meta": c_meta,
                })
                return

            # Direct batched/speculative path (Continuous Batching + Prefix KV + DFlash-2 + Streaming Lookahead Rescue)
            use_direct_fast = (
                bool(tools)
                or bool(response_format)
                or model_id in ("forkmind-fast", "forkmind-engram")
                or len(messages) > 2
                or (sys_prompt is not None and len(sys_prompt) > 250)
                or (model_id in (primary_id, "forkmind") and (enable_think or classify_prompt(user_prompt) == "general"))
            )

            if use_direct_fast:
                full_ids, sys_boundary = format_chat_with_boundary(
                    state.engine.tok, state.profile, messages, enable_think=enable_think
                )
                prompt_tokens = len(full_ids)
                out_q, cancel_ev = state.scheduler.submit_decode(
                    token_ids=full_ids,
                    system_boundary=sys_boundary,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    priority=priority,
                    engram_mode=engram_mode,
                    gm_active=gm_active,
                )

                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()

                    comp_tokens = 0
                    ttft_ms = 0.0
                    in_user_channel = not (enable_think and state.profile.uses_glimmer_channels)
                    buf_for_split = ""
                    meta_info = {"cached_tokens": 0, "new_prefill_tokens": prompt_tokens, "prefill_ms": 0.0, "queue_wait_ms": 0.0}
                    decode_sec = 1e-6
                    was_batched = False
                    rescue_source = "none"
                    rescue_reason = "confident"
                    early_max_H = 0.0

                    # Streaming Lookahead Rescue: buffer first 8 tokens ONLY on short/medium general queries
                    allow_lookahead = (
                        rescue_mode != "off"
                        and not enable_think
                        and ((rescue_mode == "on") or (len(sys_prompt or "") <= 800 and len(messages) <= 4))
                    )
                    lookahead_cap = 10 if allow_lookahead else 0
                    lookahead_buf: list[tuple[int, str, float]] = []
                    lookahead_flushed = not allow_lookahead
                    rescued_done = False

                    def _emit_delta(delta: str):
                        nonlocal in_user_channel, buf_for_split, ttft_ms
                        if not delta:
                            return
                        if ttft_ms == 0.0:
                            ttft_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        if not in_user_channel:
                            buf_for_split += delta
                            if "to=user" in buf_for_split:
                                r_part, u_part = buf_for_split.split("to=user", 1)
                                r_part = re.sub(r"assistant\s*$", "", r_part)
                                if r_part:
                                    self._send_sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id, "choices": [{"index": 0, "delta": {"reasoning_content": r_part}, "finish_reason": None}]})
                                in_user_channel = True
                                buf_for_split = ""
                                if u_part:
                                    self._send_sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id, "choices": [{"index": 0, "delta": {"content": u_part}, "finish_reason": None}]})
                            elif len(buf_for_split) > 16:
                                flush_r = buf_for_split[:-12]
                                buf_for_split = buf_for_split[-12:]
                                self._send_sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id, "choices": [{"index": 0, "delta": {"reasoning_content": flush_r}, "finish_reason": None}]})
                        else:
                            self._send_sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id, "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}]})

                    while True:
                        ev = out_q.get()
                        if ev.kind == "meta":
                            meta_info.update(ev.meta)
                        elif ev.kind == "token":
                            comp_tokens += 1
                            if not lookahead_flushed:
                                lookahead_buf.append((ev.tok_id, ev.delta, ev.entropy))
                                if len(lookahead_buf) >= lookahead_cap:
                                    e_hs = [x[2] for x in lookahead_buf]
                                    e_ids = [x[0] for x in lookahead_buf]
                                    trig, rescue_reason, early_max_H = state.rescue.detect_uncertainty(
                                        e_hs, e_ids, allow_entropy_trigger=True
                                    )
                                    if trig:
                                        cancel_ev.set()
                                        rescued, rescue_source, _ = state.scheduler.run_exclusive(
                                            lambda: state.rescue.execute(
                                                state.engine, messages, user_prompt,
                                                max_tokens=max_tokens, temperature=temperature, top_p=top_p,
                                            ),
                                            priority=priority,
                                        )
                                        if rescued:
                                            _emit_delta(rescued)
                                            rescued_done = True
                                            break
                                    for _, d_txt, _ in lookahead_buf:
                                        _emit_delta(d_txt)
                                    lookahead_buf.clear()
                                    lookahead_flushed = True
                            else:
                                _emit_delta(ev.delta)
                        elif ev.kind == "done":
                            decode_sec = max(float(ev.meta.get("decode_sec", 1e-6)), 1e-6)
                            was_batched = bool(ev.meta.get("batched", False))
                            if not lookahead_flushed and lookahead_buf:
                                e_hs = [x[2] for x in lookahead_buf]
                                e_ids = [x[0] for x in lookahead_buf]
                                trig, rescue_reason, early_max_H = state.rescue.detect_uncertainty(
                                    e_hs, e_ids, allow_entropy_trigger=True
                                )
                                if trig:
                                    rescued, rescue_source, _ = state.scheduler.run_exclusive(
                                        lambda: state.rescue.execute(
                                            state.engine, messages, user_prompt,
                                            max_tokens=max_tokens, temperature=temperature, top_p=top_p,
                                        ),
                                        priority=priority,
                                    )
                                    if rescued:
                                        _emit_delta(rescued)
                                        rescued_done = True
                                        break
                                for _, d_txt, _ in lookahead_buf:
                                    _emit_delta(d_txt)
                                lookahead_buf.clear()
                                lookahead_flushed = True
                            break
                        elif ev.kind == "error":
                            break

                    if not rescued_done and not in_user_channel and buf_for_split:
                        self._send_sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id, "choices": [{"index": 0, "delta": {"reasoning_content": buf_for_split}, "finish_reason": None}]})

                    usage_obj = {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": comp_tokens,
                        "total_tokens": prompt_tokens + comp_tokens,
                        "prompt_tokens_details": {"cached_tokens": meta_info["cached_tokens"]},
                    }
                    self._send_sse({
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": usage_obj,
                        "forkmind_meta": {
                            "mode": model_id, "priority": priority, "batched": was_batched,
                            "queue_wait_ms": meta_info["queue_wait_ms"],
                            "dflash": state.engine.draft is not None and not was_batched,
                            "engram": engram_mode if state.engine.engram else "off",
                            "gradient_memory": gm_mode,
                            "gradient_memory_active": gm_active,
                            "rescue_source": rescue_source, "rescue_reason": rescue_reason, "early_max_H": early_max_H,
                            "cached_tokens": meta_info["cached_tokens"],
                            "new_prefill_tokens": meta_info["new_prefill_tokens"],
                            "prefill_ms": meta_info["prefill_ms"], "ttft_ms": ttft_ms,
                            "tok_per_sec": round(comp_tokens / decode_sec, 1),
                            "elapsed_sec": round(time.perf_counter() - t0, 3),
                        },
                    })
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                # Non-streaming direct path (runs through the exact same ContinuousBatchScheduler!)
                gen_ids: list[int] = []
                entropies: list[float] = []
                meta_info = {"cached_tokens": 0, "new_prefill_tokens": prompt_tokens, "prefill_ms": 0.0, "queue_wait_ms": 0.0}
                decode_sec = 1e-6
                was_batched = False
                while True:
                    ev = out_q.get()
                    if ev.kind == "meta":
                        meta_info.update(ev.meta)
                    elif ev.kind == "token":
                        gen_ids.append(ev.tok_id)
                        entropies.append(ev.entropy)
                    elif ev.kind in ("done", "error"):
                        decode_sec = max(float(ev.meta.get("decode_sec", 1e-6)), 1e-6)
                        was_batched = bool(ev.meta.get("batched", False))
                        break

                raw_text = state.engine.tok.decode(gen_ids, skip_special_tokens=True).strip()
                text, reasoning_text = clean_model_output(raw_text, state.profile, keep_thinking=enable_think)

                # Tool calls & Structured JSON extraction
                parsed_tool_calls, rem_text = parse_tool_calls(text, tools) if tools else ([], text)
                finish_reason = "tool_calls" if parsed_tool_calls else "stop"
                if parsed_tool_calls:
                    text = rem_text or None
                elif response_format:
                    text, json_ok = extract_and_validate_json(text, response_format)
                    if not json_ok:
                        # Fast 1-shot schema repair via primary engine
                        repair_msgs = messages + [
                            {"role": "assistant", "content": raw_text},
                            {"role": "user", "content": "Your previous output was not valid JSON matching the required schema. Output ONLY the corrected valid JSON object."},
                        ]
                        r_ids, r_sb = format_chat_with_boundary(state.engine.tok, state.profile, repair_msgs, enable_think=False)
                        rq, _ = state.scheduler.submit_decode(r_ids, system_boundary=r_sb, max_tokens=max_tokens, temperature=0.0, priority=priority, engram_mode="off")
                        r_toks = []
                        while True:
                            rev = rq.get()
                            if rev.kind == "token":
                                r_toks.append(rev.tok_id)
                            elif rev.kind in ("done", "error"):
                                break
                        repaired, _ = clean_model_output(state.engine.tok.decode(r_toks, skip_special_tokens=True), state.profile, keep_thinking=False)
                        text, _ = extract_and_validate_json(repaired, response_format)

                rescue_source = "none"
                rescue_reason = "confident"
                early_max_H = round(max(entropies[:10]), 4) if entropies else 0.0
                if rescue_mode != "off" and not enable_think and not tools and not response_format:
                    allow_ent = (rescue_mode == "on") or (len(sys_prompt or "") <= 800 and len(messages) <= 4)
                    trig, rescue_reason, early_max_H = state.rescue.detect_uncertainty(
                        entropies, gen_ids, allow_entropy_trigger=allow_ent
                    )
                    if trig:
                        rescued, rescue_source, _ = state.scheduler.run_exclusive(
                            lambda: state.rescue.execute(
                                state.engine, messages, user_prompt,
                                max_tokens=max_tokens, temperature=temperature, top_p=top_p,
                            ),
                            priority=priority,
                        )
                        if rescued:
                            text = rescued

                msg_obj: dict = {"role": "assistant", "content": text}
                if parsed_tool_calls:
                    msg_obj["tool_calls"] = parsed_tool_calls
                if reasoning_text:
                    msg_obj["reasoning_content"] = reasoning_text
                comp_tokens = len(gen_ids)
                mean_h = round(sum(entropies) / len(entropies), 4) if entropies else 0.0
                max_h = round(max(entropies), 4) if entropies else 0.0
                self._send_json(200, {
                    "id": cid, "object": "chat.completion", "created": created, "model": model_id,
                    "choices": [{"index": 0, "message": msg_obj, "finish_reason": finish_reason}],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": comp_tokens,
                        "total_tokens": prompt_tokens + comp_tokens,
                        "prompt_tokens_details": {"cached_tokens": meta_info["cached_tokens"]},
                    },
                    "forkmind_meta": {
                        "mode": model_id, "priority": priority, "batched": was_batched,
                        "queue_wait_ms": meta_info["queue_wait_ms"],
                        "dflash": state.engine.draft is not None and not was_batched,
                        "engram": engram_mode if state.engine.engram else "off",
                        "gradient_memory": gm_mode,
                        "gradient_memory_active": gm_active,
                        "rescue_source": rescue_source, "rescue_reason": rescue_reason, "early_max_H": early_max_H,
                        "cached_tokens": meta_info["cached_tokens"],
                        "new_prefill_tokens": meta_info["new_prefill_tokens"],
                        "prefill_ms": meta_info["prefill_ms"], "mean_H": mean_h, "max_H": max_h,
                        "tok_per_sec": round(comp_tokens / decode_sec, 1),
                        "elapsed_sec": round(time.perf_counter() - t0, 3),
                    },
                })
                return

            # Specialized Harness paths: `forkmind-udr`, `forkmind-deep`, or short auto coding/math/ja_schema
            full_ids, _ = format_chat_with_boundary(state.engine.tok, state.profile, messages, enable_think=enable_think)
            prompt_tokens = len(full_ids)
            meta = {"mode": model_id, "priority": priority, "gradient_memory": gm_mode, "gradient_memory_active": gm_active}
            reasoning_text = ""

            def _run_harness():
                activated = state.engine.set_gradient_memory_active(user_prompt, mode=gm_mode)
                try:
                    if model_id == "forkmind-udr":
                        res = state.udr.answer_udr(user_prompt, max_tokens=min(max_tokens, 256))
                        ans, reas = clean_model_output(res.answer, state.profile, keep_thinking=False)
                        return ans, reas, {"triggered_retrieval": res.triggered_retrieval, "early_max_H": res.early_max_entropy, "top_score": res.top_retrieval_score, "notes": res.notes}
                    cat = classify_prompt(user_prompt)
                    tr = state.harness.solve(user_prompt, cat)
                    ans, reas = clean_model_output(tr.answer, state.profile, keep_thinking=enable_think)
                    return ans, reas, {"category": cat, "gear_shifted": tr.gear_shifted, "branches": tr.branches_run, "rollbacks": tr.rollbacks, "notes": tr.notes}
                finally:
                    if activated:
                        state.engine.set_gradient_memory_active(None, mode="off")

            text, reasoning_text, extra_meta = state.scheduler.run_exclusive(_run_harness, priority=priority)
            meta.update(extra_meta)
            comp_tokens = len(state.engine.tok.encode(text, add_special_tokens=False))
            meta["elapsed_sec"] = round(time.perf_counter() - t0, 3)
            usage_obj = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": comp_tokens,
                "total_tokens": prompt_tokens + comp_tokens,
                "prompt_tokens_details": {"cached_tokens": 0},
            }

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                if reasoning_text:
                    self._send_sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id, "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": reasoning_text}, "finish_reason": None}]})
                self._send_sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id, "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": "stop"}], "usage": usage_obj, "forkmind_meta": meta})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            msg_obj = {"role": "assistant", "content": text}
            if reasoning_text:
                msg_obj["reasoning_content"] = reasoning_text
            self._send_json(200, {
                "id": cid, "object": "chat.completion", "created": created, "model": model_id,
                "choices": [{"index": 0, "message": msg_obj, "finish_reason": "stop"}],
                "usage": usage_obj,
                "forkmind_meta": meta,
            })

    return Handler


def check_council_extra_bodies(body: dict) -> None:
    """Reject a bad `judge_extra_body` / `peers[].extra_body` before any model is asked."""
    from rescue import validate_extra_body

    validate_extra_body(body.get("judge_extra_body"))
    for spec in body.get("peers") or []:
        validate_extra_body(spec.get("extra_body"))


def apply_mlx_memory_limit(limit_gb: Optional[float]) -> Optional[int]:
    """Cap MLX memory for this process. Returns the buffer-cache cap in bytes, or None when no limit is asked for."""
    if limit_gb is None:
        return None
    if not limit_gb >= 1.0:
        raise SystemExit(f"--mlx-memory-limit-gb must be at least 1, got {limit_gb}")
    if mx is None:
        raise SystemExit("--mlx-memory-limit-gb needs mlx, which could not be imported")
    gib = 1024**3
    mx.set_memory_limit(int(limit_gb * gib))
    mx.set_wired_limit(int((limit_gb - 0.5) * gib))
    return gib // 4


def main() -> None:
    ap = argparse.ArgumentParser(description="ForkMind v1.0 OpenAI-Compatible Monolithic MLX Inference Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18945)
    ap.add_argument("--model-dir", default=GLIMMER_DIR)
    ap.add_argument("--served-model-name", default=None, help="Custom OpenAI model ID (auto-detected if omitted)")
    ap.add_argument("--adapter-path", default=None, help="Optional LoRA adapter path (auto-fused in memory)")
    ap.add_argument("--draft-model-dir", default=None, help="Optional DFlash-2 draft model directory")
    ap.add_argument("--draft-block-size", type=int, default=None, help="Optional DFlash-2 draft block size (e.g. 8 or 12)")
    ap.add_argument("--dflash-verify-mode", default="strict", choices=["strict", "pend"], help="DFlash-2 verification mode (strict or pend)")
    ap.add_argument("--no-draft", action="store_true", help="Disable DFlash-2 speculative decoding")
    ap.add_argument("--engram-adapter", default=None, help="Optional Zero-Copy Engram adapter .safetensors")
    ap.add_argument("--no-engram", action="store_true", help="Disable Zero-Copy Engram")
    ap.add_argument("--peer-url", default=None, help="Optional OpenAI-compatible Peer Oracle URL for uncertainty rescue")
    ap.add_argument("--peer-model", default=None, help="Optional Peer Oracle model ID (auto-detected if omitted)")
    ap.add_argument("--peer-api-key", default="")
    ap.add_argument("--council-judge-url", default=None, help="Optional dedicated Judge URL for forkmind-council (defaults to --peer-url)")
    ap.add_argument("--council-judge-model", default=None, help="Optional dedicated Judge model ID for forkmind-council")
    ap.add_argument("--swarm-url", default=None, help="Optional collaborative swarm peer URL (e.g. SmolSwarm-9B on llama-server --parallel 4)")
    ap.add_argument("--swarm-model", default=None, help="Optional swarm peer model ID")
    for name in ("peer", "council-judge", "swarm"):
        ap.add_argument(
            f"--{name}-extra-body", type=json.loads, default=None, metavar="JSON",
            help=f"Extra JSON fields sent with every --{name}-url request, e.g. '{{\"chat_template_kwargs\": {{\"enable_thinking\": false}}}}'",
        )
    ap.add_argument("--search-url", default=None, help="Optional local SearXNG URL for Tier-1.5 live web search rescue")
    ap.add_argument("--cache-dir", default=None, help="Optional SSD directory for persistent Prefix KV Cache across restarts")
    ap.add_argument("--memory-dir", default=None, help="Directory for persistent MemT episodic memory & Sleep consolidated cards")
    ap.add_argument("--kv-bits", type=int, default=None, choices=[4, 8], help="Optional KV cache quantization bits (4 or 8)")
    ap.add_argument("--embed-model", default=None, help="Optional local embedding model path for /v1/embeddings")
    ap.add_argument("--max-batch-size", type=int, default=12, help="Max concurrent GPU batch size (Continuous Batching)")
    ap.add_argument("--knowledge-dir", default=None)
    ap.add_argument("--mlx-memory-limit-gb", type=float, default=None, help="Optional cap on MLX memory for this process (for 16 GB Macs)")
    ap.add_argument(
        "--backend-url",
        default=os.environ.get("FORKMIND_BACKEND_URL"),
        help="Optional external OpenAI-compatible backend URL (e.g. oMLX or Splash) for External Backend Mode",
    )
    ap.add_argument(
        "--backend-model",
        default=os.environ.get("FORKMIND_BACKEND_MODEL"),
        help="Default upstream model ID when running in External Backend Mode",
    )
    ap.add_argument(
        "--backend-api-key",
        default=os.environ.get("FORKMIND_BACKEND_API_KEY", ""),
        help="Optional Bearer API key for the external backend",
    )
    ap.add_argument(
        "--ja-guard-model",
        default=os.environ.get("FORKMIND_JA_GUARD_MODEL"),
        help="Optional 0.8B MLX decision model path for Qwen4-only JA foreign-leak guard",
    )
    ap.add_argument(
        "--use-app-config",
        action="store_true",
        help="Load defaults from ~/.forkmind/config.json (used by ForkMind.app menubar app)",
    )
    args = ap.parse_args()
    if args.use_app_config:
        cfg = load_app_config()
        args.host = str(cfg.get("host") or args.host)
        args.port = int(cfg.get("port") or args.port)
        if cfg.get("backend_url"):
            args.backend_url = str(cfg["backend_url"])
        if cfg.get("backend_model"):
            args.backend_model = str(cfg["backend_model"])
            args.served_model_name = str(cfg.get("served_model_name") or cfg["backend_model"])
        if cfg.get("backend_api_key"):
            args.backend_api_key = str(cfg["backend_api_key"])
        if cfg.get("memory_dir"):
            args.memory_dir = str(cfg["memory_dir"])
        if cfg.get("ja_guard_enabled", True) and cfg.get("ja_guard_model"):
            args.ja_guard_model = str(cfg["ja_guard_model"])
    mlx_cache_cap = apply_mlx_memory_limit(args.mlx_memory_limit_gb)

    # Smart defaults when running the bundled Glimmer 1.5 path without overriding flags
    adapter = args.adapter_path
    if adapter is None and args.model_dir == GLIMMER_DIR and os.path.exists(GLIMMER_LORA):
        adapter = GLIMMER_LORA
    elif adapter and not os.path.exists(adapter):
        adapter = None

    draft_dir = None
    if not args.no_draft:
        cand = args.draft_model_dir or (DEFAULT_DRAFT_DIR if args.model_dir == GLIMMER_DIR else None)
        if cand and os.path.isdir(cand):
            draft_dir = cand

    engram_path = None
    if not args.no_engram:
        cand = args.engram_adapter or (str(DEFAULT_ENGRAM_ADAPTER) if args.model_dir == GLIMMER_DIR else None)
        if cand and os.path.isfile(cand):
            engram_path = cand

    if args.backend_url:
        print(
            f"[ForkMind v2.0] Starting External Backend Mode -> {args.backend_url} "
            f"(model={args.backend_model or 'default'})...",
            flush=True,
        )
    else:
        print(
            f"[ForkMind v1.0] Loading ({args.model_dir}) | DFlash-2={draft_dir or 'OFF'} "
            f"| Engram={engram_path or 'OFF'} | Peer={args.peer_url or 'OFF'} | MaxBatch={args.max_batch_size}...",
            flush=True,
        )
    state = ForkMindState(
        args.model_dir, adapter, args.knowledge_dir,
        draft_model_dir=draft_dir,
        draft_block_size=args.draft_block_size,
        dflash_verify_mode=args.dflash_verify_mode,
        engram_adapter_path=engram_path,
        peer_url=args.peer_url, peer_model=args.peer_model, peer_api_key=args.peer_api_key,
        council_judge_url=args.council_judge_url, council_judge_model=args.council_judge_model,
        swarm_url=args.swarm_url, swarm_model=args.swarm_model,
        search_url=args.search_url, cache_dir=args.cache_dir, memory_dir=args.memory_dir, kv_bits=args.kv_bits,
        embed_model=args.embed_model,
        served_model_name=args.served_model_name, max_batch_size=args.max_batch_size,
        peer_extra_body=args.peer_extra_body, council_judge_extra_body=args.council_judge_extra_body,
        swarm_extra_body=args.swarm_extra_body,
        backend_url=args.backend_url, backend_model=args.backend_model, backend_api_key=args.backend_api_key,
        ja_guard_model=args.ja_guard_model,
    )
    if mlx_cache_cap is not None:  # the engine sets its own, larger cache limit while loading
        mx.set_cache_limit(mlx_cache_cap)
    if state.backend is not None:
        print(
            f"[ForkMind v2.0] External Backend Ready | Served={state.served_model_name} "
            f"| Backend={state.backend.base_url} (default_model={state.backend.default_model}) "
            f"| Ontology={state.ontology.stats()['entities']} entities",
            flush=True,
        )
    else:
        print(
            f"[ForkMind v1.0] Ready in {state.engine.load_sec:.2f}s | Model={state.served_model_name} "
            f"(family={state.profile.family}, H={state.profile.hidden_size}) "
            f"| Batching={'ON(max=' + str(args.max_batch_size) + ')' if state.scheduler.stats['batching_supported'] else 'OFF'} "
            f"| DFlash-2={'ON' if state.engine.draft else 'OFF'} "
            f"| Engram={'ON' if state.engine.engram else 'OFF'} "
            f"| Peer={state.peer.model_id if state.peer else 'OFF'}",
            flush=True,
        )
    print(f"[ForkMind v2.0] Listening on http://{args.host}:{args.port}/v1", flush=True)

    class _ForkMindHTTPServer(ThreadingHTTPServer):
        request_queue_size = 64

    _ForkMindHTTPServer((args.host, args.port), make_handler(state)).serve_forever()


if __name__ == "__main__":
    main()
