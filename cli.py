#!/usr/bin/env python3
"""ForkMind CLI: `python cli.py serve ...` or `python cli.py ask ...`."""
from __future__ import annotations

import argparse
import json
import sys

from engine import ForkMindEngine, GLIMMER_DIR, GLIMMER_LORA
from harness import ForkMindHarness, strip_thinking
from server import ForkMindState, make_handler
from udr import ForkMindUDR, HybridKnowledgeIndex
from http.server import ThreadingHTTPServer


def main() -> None:
    ap = argparse.ArgumentParser(prog="forkmind", description="ForkMind Monolithic Inference Engine & Agent Harness")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_srv = sub.add_parser("serve", help="Start OpenAI-compatible HTTP server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=18945)
    p_srv.add_argument("--model-dir", default=GLIMMER_DIR)
    p_srv.add_argument("--adapter-path", default=GLIMMER_LORA)
    p_srv.add_argument("--knowledge-dir", default=None)

    p_ask = sub.add_parser("ask", help="Run a single query via ForkMind")
    p_ask.add_argument("prompt", help="User prompt")
    p_ask.add_argument("--mode", choices=["auto", "coding", "math", "ja_schema", "udr"], default="auto")
    p_ask.add_argument("--knowledge-dir", default=None)

    args = ap.parse_args()
    if args.cmd == "serve":
        state = ForkMindState(args.model_dir, args.adapter_path, args.knowledge_dir)
        print(f"[ForkMind] Listening on http://{args.host}:{args.port}/v1 (UDR docs={state.index.N})", flush=True)
        ThreadingHTTPServer((args.host, args.port), make_handler(state)).serve_forever()
    else:
        state = ForkMindState(GLIMMER_DIR, GLIMMER_LORA, args.knowledge_dir)
        if args.mode == "udr":
            r = state.udr.answer_udr(args.prompt)
            print(r.answer)
            print(f"\n[ForkMind UDR] triggered={r.triggered_retrieval} H_max={r.early_max_entropy} score={r.top_retrieval_score} notes={r.notes}", file=sys.stderr)
        else:
            cat = args.mode if args.mode != "auto" else "general"
            tr = state.harness.solve(args.prompt, cat)
            print(strip_thinking(tr.answer))
            print(f"\n[ForkMind] gear={tr.gear_shifted} branches={tr.branches_run} rollbacks={tr.rollbacks} notes={tr.notes}", file=sys.stderr)


if __name__ == "__main__":
    main()
