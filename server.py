#!/usr/bin/env python3
"""ForkMind OpenAI-Compatible Monolithic Inference Server (Zero-Dependency HTTP + SSE).

Serves a single loaded MLX model (`Glimmer 1.5-30B QAT 4-bit + LoRA v4` by default) with 4 modes:
  - `forkmind`      : Default Auto mode (Forkable KV + GPU Entropy Auto Gear-Shift + KV-Rollback)
  - `forkmind-fast` : Single-pass low-latency decode with pre-baked KV Cartridges
  - `forkmind-udr`  : GPU Entropy-Triggered Uncertainty-Driven Retrieval + Abstention Guard
  - `forkmind-deep` : Multi-branch Gorilla-vs-5 verification + executable Python verification

Compatible with OpenAI Python SDK, `pi`, `OpenCode`, `curl`, and any OpenAI-compatible client.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

from engine import ForkMindEngine, GLIMMER_DIR, GLIMMER_LORA
from harness import ForkMindHarness, strip_thinking
from udr import ForkMindUDR, HybridKnowledgeIndex


def load_knowledge_dir(folder: Optional[str]) -> list[dict[str, str]]:
    """Load markdown/text/python files from `folder` into chunked UDR documents."""
    if not folder or not os.path.isdir(folder):
        return []
    docs: list[dict[str, str]] = []
    exts = ("*.md", "*.txt", "*.py", "*.json")
    for ext in exts:
        for p in sorted(glob.glob(os.path.join(folder, "**", ext), recursive=True)):
            try:
                txt = Path(p).read_text(encoding="utf-8", errors="ignore").strip()
                if not txt:
                    continue
                rel = os.path.relpath(p, folder)
                # Split into ~600-char chunks with overlap
                for i in range(0, min(len(txt), 12000), 500):
                    chunk = txt[i : i + 650].strip()
                    if len(chunk) >= 40:
                        docs.append({"title": f"{rel}#{i//500}", "text": chunk})
            except Exception:
                continue
    return docs


class ForkMindState:
    def __init__(self, model_dir: str, adapter_path: Optional[str], knowledge_dir: Optional[str]):
        self.lock = threading.Lock()
        self.engine = ForkMindEngine(model_dir=model_dir, adapter_path=adapter_path)
        self.harness = ForkMindHarness(self.engine)
        self.docs = load_knowledge_dir(knowledge_dir)
        self.index = HybridKnowledgeIndex(self.docs)
        self.udr = ForkMindUDR(self.engine, self.index)
        self.layer0_facts: list[str] = []

    def add_knowledge_dir(self, folder: str) -> int:
        new_docs = load_knowledge_dir(folder)
        with self.lock:
            self.docs.extend(new_docs)
            self.index = HybridKnowledgeIndex(self.docs)
            self.udr.index = self.index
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


def clean_glimmer_output(text: str, keep_thinking: bool = False) -> tuple[str, str]:
    """Split Glimmer 1.5 self/user channels or <think>...</think> reasoning cleanly."""
    import re
    reasoning = ""
    # Handle Glimmer 1.5 decoded channel format: "...to=user..." when started in self channel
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
        {"id": "forkmind-udr", "object": "model", "owned_by": "forkmind"},
        {"id": "forkmind-deep", "object": "model", "owned_by": "forkmind"},
    ]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass  # clean stdout

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "engine": "ForkMind", "udr_docs": state.index.N, "stats": state.engine.stats})
            elif self.path == "/v1/models":
                self._send_json(200, {"object": "list", "data": MODELS})
            elif self.path == "/v1/stats":
                self._send_json(200, {"engine_stats": state.engine.stats, "cartridges": list(state.engine.cartridges.keys()), "udr_docs": state.index.N})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

            if self.path == "/v1/knowledge/index":
                folder = body.get("folder", "")
                n = state.add_knowledge_dir(folder)
                self._send_json(200, {"indexed_chunks": n, "total_docs": state.index.N})
                return

            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return

            model_id = body.get("model", "forkmind")
            messages = body.get("messages", [])
            max_tokens = int(body.get("max_tokens", 1024))
            temperature = float(body.get("temperature", 0.0))
            stream = bool(body.get("stream", False))
            effort = str(body.get("reasoning_effort", "none")).lower()

            user_prompt = ""
            sys_prompt = None
            for m in messages:
                if m.get("role") == "system":
                    sys_prompt = m.get("content", "")
                elif m.get("role") == "user":
                    user_prompt = m.get("content", "")

            t0 = time.perf_counter()
            meta = {"mode": model_id}
            reasoning_text = ""
            enable_think = effort not in ("none", "off", "false", "")
            with state.lock:
                if model_id == "forkmind-udr":
                    res = state.udr.answer_udr(user_prompt, max_tokens=min(max_tokens, 256))
                    text, reasoning_text = clean_glimmer_output(res.answer, keep_thinking=False)
                    meta.update({"triggered_retrieval": res.triggered_retrieval, "early_max_H": res.early_max_entropy, "top_score": res.top_retrieval_score, "notes": res.notes})
                elif model_id == "forkmind-fast" or (len(messages) > 2) or (sys_prompt and len(sys_prompt) > 400):
                    # Multi-turn or long agent system prompt (e.g. pi): direct Forkable-KV decode with clean effort handling
                    try:
                        full = state.engine.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_think)
                    except TypeError:
                        full = state.engine.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    if full.endswith("<|start|>assistant"):
                        full += "<|recipient|>self<|message|>" if enable_think else "<|recipient|>user<|message|>"
                    snap, _ = state.engine.mount_and_prefill(None, full)
                    r = state.engine.decode_from_snapshot(snap, max_tokens=max_tokens, temperature=temperature)
                    text, reasoning_text = clean_glimmer_output(r.text, keep_thinking=enable_think)
                    meta.update({"mean_H": r.mean_entropy, "max_H": r.max_entropy, "tok_per_sec": r.tok_per_sec})
                elif model_id == "forkmind-deep":
                    cat = classify_prompt(user_prompt)
                    tr = state.harness.solve(user_prompt, cat)
                    text, reasoning_text = clean_glimmer_output(tr.answer, keep_thinking=enable_think)
                    meta.update({"category": cat, "gear_shifted": tr.gear_shifted, "branches": tr.branches_run, "rollbacks": tr.rollbacks, "notes": tr.notes})
                else:
                    # Default `muse-glimmer-1.5-30b` / `forkmind` auto mode
                    cat = classify_prompt(user_prompt)
                    if cat in ("coding", "math", "ja_schema") and not sys_prompt and not enable_think:
                        tr = state.harness.solve(user_prompt, cat)
                        text, reasoning_text = clean_glimmer_output(tr.answer, keep_thinking=False)
                        meta.update({"category": cat, "gear_shifted": tr.gear_shifted, "branches": tr.branches_run, "rollbacks": tr.rollbacks, "notes": tr.notes})
                    else:
                        prefix, suffix = state.engine.build_chat_parts(sys_prompt, user_prompt, enable_thinking=enable_think)
                        snap, _ = state.engine.mount_and_prefill(None, prefix + suffix)
                        r = state.engine.decode_from_snapshot(snap, max_tokens=max_tokens, temperature=temperature)
                        text, reasoning_text = clean_glimmer_output(r.text, keep_thinking=enable_think)
                        meta.update({"mean_H": r.mean_entropy, "max_H": r.max_entropy, "tok_per_sec": r.tok_per_sec})

            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            meta["elapsed_sec"] = round(time.perf_counter() - t0, 3)

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                if reasoning_text:
                    r_chunk = {
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": reasoning_text}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(r_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                chunk = {
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                }
                self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                return

            msg_obj = {"role": "assistant", "content": text}
            if reasoning_text:
                msg_obj["reasoning_content"] = reasoning_text
            resp = {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "message": msg_obj, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": len(text.split()), "total_tokens": len(text.split())},
                "forkmind_meta": meta,
            }
            self._send_json(200, resp)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="ForkMind OpenAI-Compatible Inference Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18945)
    ap.add_argument("--model-dir", default=GLIMMER_DIR)
    ap.add_argument("--adapter-path", default=GLIMMER_LORA)
    ap.add_argument("--knowledge-dir", default=None, help="Optional folder of .md/.txt/.py files for ForkMind UDR")
    args = ap.parse_args()

    adapter = args.adapter_path if args.adapter_path and os.path.exists(args.adapter_path) else None
    print(f"[ForkMind] Loading engine ({args.model_dir})...", flush=True)
    state = ForkMindState(args.model_dir, adapter, args.knowledge_dir)
    print(f"[ForkMind] Ready in {state.engine.load_sec:.2f}s | Cartridges={list(state.engine.cartridges.keys())} | UDR docs={state.index.N}", flush=True)
    print(f"[ForkMind] Listening on http://{args.host}:{args.port}/v1", flush=True)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    srv.serve_forever()


if __name__ == "__main__":
    main()
