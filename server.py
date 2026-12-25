#!/usr/bin/env python3
"""ForkMind v0.6 OpenAI-Compatible Monolithic Inference Server (Zero-Dependency HTTP + True SSE).

Features:
  - DFlash-2 Block-Parallel Speculative Decoding (100% lossless 2-3x decode speedup!)
  - Cross-Request LRU Prefix KV Cache (automatically caches shared system prompts & multi-turn prefixes)
  - Priority Request Queue (`priority` JSON field or `X-ForkMind-Priority: high|normal|low` header)
  - True Token-by-Token SSE Streaming (`stream: true` flushes every token live -> ultra-low TTFT!)
  - Exact OpenAI `usage` + `prompt_tokens_details.cached_tokens` telemetry
  - 5 modes backed by ONE loaded model:
      * `muse-glimmer-1.5-30b` / `forkmind` : Default Auto mode
      * `forkmind-fast`                     : Single-pass low-latency decode with Prefix KV Cache
      * `forkmind-udr`                      : GPU Entropy-Triggered Uncertainty-Driven Retrieval
      * `forkmind-deep`                     : Multi-branch Gorilla-vs-5 + Python execution verification
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import glob
import heapq
import json
import os
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

from engine import DEFAULT_DRAFT_DIR, DEFAULT_ENGRAM_ADAPTER, ForkMindEngine, GLIMMER_DIR, GLIMMER_LORA
from harness import ForkMindHarness, strip_thinking
from rescue import KnowledgeRescue, PeerOracleClient
from udr import ForkMindUDR, HybridKnowledgeIndex


class PriorityLock:
    """Thread-safe priority mutex: lower priority number jumps ahead of queued higher numbers (FIFO on ties)."""

    def __init__(self):
        self._cond = threading.Condition()
        self._held = False
        self._seq = 0
        self._waiters: list[tuple[int, int, threading.Event]] = []
        self.priority_jumps = 0

    @property
    def queue_depth(self) -> int:
        with self._cond:
            return len(self._waiters)

    @contextmanager
    def hold(self, priority: int = 5):
        ev = threading.Event()
        with self._cond:
            if not self._held and not self._waiters:
                self._held = True
                wait_ms = 0.0
            else:
                t_q = time.perf_counter()
                self._seq += 1
                item = (int(priority), self._seq, ev)
                if self._waiters and int(priority) < self._waiters[-1][0]:
                    self.priority_jumps += 1
                heapq.heappush(self._waiters, item)
                while True:
                    if not self._held and self._waiters[0] is item:
                        heapq.heappop(self._waiters)
                        self._held = True
                        wait_ms = (time.perf_counter() - t_q) * 1000.0
                        break
                    self._cond.wait()
        try:
            yield wait_ms
        finally:
            with self._cond:
                self._held = False
                self._cond.notify_all()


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
        engram_adapter_path: Optional[str] = None,
        peer_url: Optional[str] = None,
        peer_model: Optional[str] = None,
        peer_api_key: str = "",
    ):
        self.lock = PriorityLock()
        self.engine = ForkMindEngine(
            model_dir=model_dir,
            adapter_path=adapter_path,
            draft_model_dir=draft_model_dir,
            engram_adapter_path=engram_adapter_path,
        )
        self.harness = ForkMindHarness(self.engine)
        self.docs = load_knowledge_dir(knowledge_dir)
        self.index = HybridKnowledgeIndex(self.docs)
        self.udr = ForkMindUDR(self.engine, self.index)
        self.peer = PeerOracleClient(peer_url, model_id=peer_model, api_key=peer_api_key) if peer_url else None
        self.rescue = KnowledgeRescue(self.index, peer=self.peer)

    def add_knowledge_dir(self, folder: str) -> int:
        new_docs = load_knowledge_dir(folder)
        with self.lock.hold(priority=10):
            self.docs.extend(new_docs)
            self.index = HybridKnowledgeIndex(self.docs)
            self.udr.index = self.index
            self.rescue.index = self.index
        return len(new_docs)

    def format_messages_with_boundary(self, messages: list[dict], enable_think: bool) -> tuple[list[int], int]:
        """Format chat messages into token IDs and compute exact token boundary after system prompt."""
        tok = self.engine.tok
        try:
            full = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_think)
        except TypeError:
            full = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if full.endswith("<|start|>assistant"):
            full += " to=self<|message|>" if enable_think else " to=user<|message|>"
        full_ids = list(tok.encode(full, add_special_tokens=False))

        sys_boundary = 0
        if messages and messages[0].get("role") == "system":
            dummy_msgs = [messages[0], {"role": "user", "content": "__FORKMIND_SPLIT__"}]
            try:
                dummy = tok.apply_chat_template(dummy_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_think)
            except TypeError:
                dummy = tok.apply_chat_template(dummy_msgs, tokenize=False, add_generation_prompt=True)
            idx = dummy.find("__FORKMIND_SPLIT__")
            if idx > 0 and full.startswith(dummy[:idx]):
                sys_boundary = len(tok.encode(full[:idx], add_special_tokens=False))
        return full_ids, sys_boundary


def classify_prompt(prompt: str) -> str:
    low = prompt.lower()
    if any(k in low for k in ("def ", "python", "function", "bug", "traceback", "```", "実装", "コード", "バグ")):
        return "coding"
    if any(k in low for k in ("json", "稟議", "<sleep_memory>", "箇条書き", "スキーマ")):
        return "ja_schema"
    if any(k in low for k in ("calculate", "compute", "probability", "how many", "求めよ", "計算", "確率")):
        return "math"
    return "general"


def clean_glimmer_output(text: str, keep_thinking: bool = False) -> tuple[str, str]:
    reasoning = ""
    if keep_thinking and "to=user" in text:
        parts = text.split("to=user", 1)
        reasoning = re.sub(r"^(?:to=self\s*)", "", parts[0]).strip()
        ans = parts[1].strip()
    else:
        m = re.search(r"<think>(.*?)</think>", text, flags=re.S)
        if m:
            reasoning = m.group(1).strip()
        ans = strip_thinking(text)
        ans = re.sub(r"^(?:to=\w+\s*|<\|[^|]+\|>\s*)+", "", ans).strip()
    return ans, reasoning if keep_thinking else ""


def make_handler(state: ForkMindState):
    MODELS = [
        {"id": "muse-glimmer-1.5-30b", "object": "model", "owned_by": "forkmind"},
        {"id": "forkmind", "object": "model", "owned_by": "forkmind"},
        {"id": "forkmind-fast", "object": "model", "owned_by": "forkmind"},
        {"id": "forkmind-engram", "object": "model", "owned_by": "forkmind"},
        {"id": "forkmind-udr", "object": "model", "owned_by": "forkmind"},
        {"id": "forkmind-deep", "object": "model", "owned_by": "forkmind"},
    ]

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

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "engine": "ForkMind-v0.8",
                    "dflash_enabled": state.engine.draft is not None,
                    "engram_enabled": state.engine.engram is not None,
                    "engram_mode": state.engine.engram.mode if state.engine.engram else "off",
                    "peer_oracle": state.peer.model_id if state.peer else None,
                    "queue_depth": state.lock.queue_depth,
                    "priority_jumps": state.lock.priority_jumps,
                    "prefix_cache_entries": len(state.engine.prefix_cache),
                    "udr_docs": state.index.N,
                    "stats": state.engine.stats,
                    "engram_stats": state.engine.engram.stats if state.engine.engram else {},
                    "rescue_stats": state.rescue.stats,
                })
            elif self.path == "/v1/models":
                self._send_json(200, {"object": "list", "data": MODELS})
            elif self.path == "/v1/stats":
                self._send_json(200, {
                    "engine": "ForkMind-v0.8",
                    "dflash_enabled": state.engine.draft is not None,
                    "engram_enabled": state.engine.engram is not None,
                    "engram_mode": state.engine.engram.mode if state.engine.engram else "off",
                    "peer_oracle": state.peer.model_id if state.peer else None,
                    "queue_depth": state.lock.queue_depth,
                    "priority_jumps": state.lock.priority_jumps,
                    "engine_stats": state.engine.stats,
                    "engram_stats": state.engine.engram.stats if state.engine.engram else {},
                    "rescue_stats": state.rescue.stats,
                    "prefix_cache_entries": len(state.engine.prefix_cache),
                    "prefix_cache_lens": [len(k) for k in state.engine.prefix_cache.keys()],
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
                self._send_json(200, {"indexed_chunks": n, "total_docs": state.index.N})
                return

            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return

            model_id = body.get("model", "forkmind")
            messages = body.get("messages", [])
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

            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            t0 = time.perf_counter()

            # Fast direct path (Cross-Request Prefix KV Cache + TRUE Token-by-Token SSE Streaming!)
            use_direct_fast = (
                model_id in ("forkmind-fast", "forkmind-engram")
                or len(messages) > 2
                or (sys_prompt is not None and len(sys_prompt) > 250)
                or (model_id in ("muse-glimmer-1.5-30b", "forkmind") and (enable_think or classify_prompt(user_prompt) == "general"))
            )

            if use_direct_fast:
                full_ids, sys_boundary = state.format_messages_with_boundary(messages, enable_think=enable_think)
                prompt_tokens = len(full_ids)

                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()

                    comp_tokens = 0
                    ttft_ms = 0.0
                    in_user_channel = not enable_think
                    buf_for_split = ""

                    with state.lock.hold(priority=priority) as queue_wait_ms:
                        if state.engine.engram is not None:
                            state.engine.engram.mode = engram_mode
                        snap, cached_toks, new_toks, pf_sec = state.engine.prefill_with_prefix_cache(full_ids, system_boundary=sys_boundary)
                        t_dec0 = time.perf_counter()
                        for tok_id, delta, h_f in state.engine.decode_stream_from_snapshot(snap, max_tokens=max_tokens, temperature=temperature, top_p=top_p):
                            comp_tokens += 1
                            if comp_tokens == 1:
                                ttft_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                            if not delta:
                                continue
                            if not in_user_channel:
                                # Streaming inside Glimmer's `self` (reasoning) channel until `to=user` appears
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
                                    # Flush safe prefix (keep trailing 12 chars to catch split `to=user`)
                                    flush_r = buf_for_split[:-12]
                                    buf_for_split = buf_for_split[-12:]
                                    self._send_sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id, "choices": [{"index": 0, "delta": {"reasoning_content": flush_r}, "finish_reason": None}]})
                            else:
                                self._send_sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id, "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}]})

                        if not in_user_channel and buf_for_split:
                            self._send_sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id, "choices": [{"index": 0, "delta": {"reasoning_content": buf_for_split}, "finish_reason": None}]})
                        dec_sec = max(time.perf_counter() - t_dec0, 1e-6)

                    # Final stop + exact usage chunk
                    usage_obj = {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": comp_tokens,
                        "total_tokens": prompt_tokens + comp_tokens,
                        "prompt_tokens_details": {"cached_tokens": cached_toks},
                    }
                    self._send_sse({
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": usage_obj,
                        "forkmind_meta": {
                            "mode": model_id, "priority": priority, "queue_wait_ms": round(queue_wait_ms, 1),
                            "dflash": state.engine.draft is not None,
                            "cached_tokens": cached_toks, "new_prefill_tokens": new_toks,
                            "prefill_ms": round(pf_sec * 1000.0, 1), "ttft_ms": ttft_ms,
                            "tok_per_sec": round(comp_tokens / dec_sec, 1),
                            "elapsed_sec": round(time.perf_counter() - t0, 3),
                        },
                    })
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                # Non-streaming direct fast path with Prefix KV Cache + Entropy-Triggered Knowledge Rescue
                rescue_source = "none"
                rescue_reason = "confident"
                early_max_H = 0.0
                with state.lock.hold(priority=priority) as queue_wait_ms:
                    if state.engine.engram is not None:
                        state.engine.engram.mode = engram_mode
                    snap, cached_toks, new_toks, pf_sec = state.engine.prefill_with_prefix_cache(full_ids, system_boundary=sys_boundary)
                    r = state.engine.decode_from_snapshot(snap, max_tokens=max_tokens, temperature=temperature, top_p=top_p)
                    text, reasoning_text = clean_glimmer_output(r.text, keep_thinking=enable_think)

                    # Entropy & Repetition-Loop Knowledge Rescue (zero overhead when confident!)
                    if rescue_mode != "off" and not enable_think:
                        allow_ent = (rescue_mode == "on") or (len(sys_prompt or "") <= 800 and len(messages) <= 4)
                        trig, rescue_reason, early_max_H = state.rescue.detect_uncertainty(
                            r.entropies, r.token_ids, allow_entropy_trigger=allow_ent
                        )
                        if trig:
                            rescued, rescue_source, _ = state.rescue.execute(
                                state.engine, messages, user_prompt,
                                max_tokens=max_tokens, temperature=temperature, top_p=top_p,
                            )
                            if rescued:
                                text = rescued

                msg_obj = {"role": "assistant", "content": text}
                if reasoning_text:
                    msg_obj["reasoning_content"] = reasoning_text
                comp_tokens = len(r.token_ids)
                self._send_json(200, {
                    "id": cid, "object": "chat.completion", "created": created, "model": model_id,
                    "choices": [{"index": 0, "message": msg_obj, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": comp_tokens,
                        "total_tokens": prompt_tokens + comp_tokens,
                        "prompt_tokens_details": {"cached_tokens": cached_toks},
                    },
                    "forkmind_meta": {
                        "mode": model_id, "priority": priority, "queue_wait_ms": round(queue_wait_ms, 1),
                        "dflash": state.engine.draft is not None,
                        "engram": engram_mode if state.engine.engram else "off",
                        "rescue_source": rescue_source, "rescue_reason": rescue_reason, "early_max_H": early_max_H,
                        "cached_tokens": cached_toks, "new_prefill_tokens": new_toks,
                        "prefill_ms": round(pf_sec * 1000.0, 1), "mean_H": r.mean_entropy, "max_H": r.max_entropy,
                        "tok_per_sec": r.tok_per_sec, "elapsed_sec": round(time.perf_counter() - t0, 3),
                    },
                })
                return

            # Specialized Harness paths: `forkmind-udr`, `forkmind-deep`, or short auto coding/math/ja_schema
            full_ids, _ = state.format_messages_with_boundary(messages, enable_think=enable_think)
            prompt_tokens = len(full_ids)
            meta = {"mode": model_id, "priority": priority}
            reasoning_text = ""
            with state.lock.hold(priority=priority) as queue_wait_ms:
                meta["queue_wait_ms"] = round(queue_wait_ms, 1)
                if model_id == "forkmind-udr":
                    res = state.udr.answer_udr(user_prompt, max_tokens=min(max_tokens, 256))
                    text, reasoning_text = clean_glimmer_output(res.answer, keep_thinking=False)
                    meta.update({"triggered_retrieval": res.triggered_retrieval, "early_max_H": res.early_max_entropy, "top_score": res.top_retrieval_score, "notes": res.notes})
                else:
                    cat = classify_prompt(user_prompt)
                    tr = state.harness.solve(user_prompt, cat)
                    text, reasoning_text = clean_glimmer_output(tr.answer, keep_thinking=enable_think)
                    meta.update({"category": cat, "gear_shifted": tr.gear_shifted, "branches": tr.branches_run, "rollbacks": tr.rollbacks, "notes": tr.notes})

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


def main() -> None:
    ap = argparse.ArgumentParser(description="ForkMind v0.8 OpenAI-Compatible Inference Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18945)
    ap.add_argument("--model-dir", default=GLIMMER_DIR)
    ap.add_argument("--adapter-path", default=GLIMMER_LORA)
    ap.add_argument("--draft-model-dir", default=DEFAULT_DRAFT_DIR)
    ap.add_argument("--no-draft", action="store_true", help="Disable DFlash-2 speculative decoding")
    ap.add_argument("--engram-adapter", default=str(DEFAULT_ENGRAM_ADAPTER))
    ap.add_argument("--no-engram", action="store_true", help="Disable Zero-Copy Qwen4 PLE Engram")
    ap.add_argument("--peer-url", default=None, help="Optional OpenAI-compatible Peer Oracle URL for uncertainty rescue")
    ap.add_argument("--peer-model", default=None, help="Optional Peer Oracle model ID (auto-detected if omitted)")
    ap.add_argument("--peer-api-key", default="")
    ap.add_argument("--knowledge-dir", default=None)
    args = ap.parse_args()

    adapter = args.adapter_path if args.adapter_path and os.path.exists(args.adapter_path) else None
    draft_dir = None if args.no_draft else (args.draft_model_dir if args.draft_model_dir and os.path.isdir(args.draft_model_dir) else None)
    engram_path = None if args.no_engram else (args.engram_adapter if args.engram_adapter and os.path.isfile(args.engram_adapter) else None)
    print(f"[ForkMind v0.8] Loading engine ({args.model_dir}) | DFlash-2={draft_dir or 'OFF'} | Engram={engram_path or 'OFF'} | Peer={args.peer_url or 'OFF'}...", flush=True)
    state = ForkMindState(
        args.model_dir, adapter, args.knowledge_dir,
        draft_model_dir=draft_dir, engram_adapter_path=engram_path,
        peer_url=args.peer_url, peer_model=args.peer_model, peer_api_key=args.peer_api_key,
    )
    print(
        f"[ForkMind v0.8] Ready in {state.engine.load_sec:.2f}s | DFlash-2={'ON' if state.engine.draft else 'OFF'} "
        f"| Engram={'ON (' + state.engine.engram.mode + ')' if state.engine.engram else 'OFF'} "
        f"| Peer={state.peer.model_id if state.peer else 'OFF'} "
        f"| Cartridges={list(state.engine.cartridges.keys())} | UDR docs={state.index.N}",
        flush=True,
    )
    print(f"[ForkMind v0.8] Listening on http://{args.host}:{args.port}/v1", flush=True)
    ThreadingHTTPServer((args.host, args.port), make_handler(state)).serve_forever()


if __name__ == "__main__":
    main()
