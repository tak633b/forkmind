#!/usr/bin/env python3
"""ForkMind v2.0 CLI:
  - `forkmind up ...`      : Launch entire 4-model ultimate fleet in one command (`--profile full|lite`)
  - `forkmind status ...`  : Show live health & latency of all fleet nodes
  - `forkmind down`        : Stop all managed fleet nodes cleanly
  - `forkmind sleep ...`   : Run MemT/Sleep episodic memory consolidation into UDR
  - `forkmind serve ...`   : Start OpenAI + Anthropic + Responses + `/ui` server directly
  - `forkmind doctor ...`  : Inspect live server health & accelerator status
  - `forkmind bench ...`   : Run quick live throughput & protocol benchmark
  - `forkmind ask ...`     : Run a single local query via ForkMind
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.request


def _cmd_doctor(url: str) -> None:
    base = url.rstrip("/")
    with urllib.request.urlopen(f"{base}/health", timeout=10) as r:
        h = json.loads(r.read().decode("utf-8"))
    print(f"Engine       : {h.get('engine')} ({h.get('status')})")
    print(f"Model        : {h.get('served_model')} (family={h.get('model_family')}, H={h.get('hidden_size')})")
    print(f"DFlash-2     : {'ON' if h.get('dflash_enabled') else 'OFF'}")
    print(f"Batching     : {h.get('batch_stats', {}).get('batching_supported')} (max={h.get('batch_stats', {}).get('max_batch_size')}, peak={h.get('batch_stats', {}).get('peak_batch_size')})")
    print(f"Engram       : {'ON (' + str(h.get('engram_mode')) + ')' if h.get('engram_enabled') else 'OFF'}")
    print(f"SearXNG      : {h.get('search_url') or 'OFF'}")
    print(f"Peer Oracle  : {h.get('peer_oracle') or 'OFF'}")
    print(f"Council Judge: {h.get('council_judge') or 'self'}")
    print(f"Swarm Peer   : {h.get('swarm_peer') or 'OFF'}")
    ms = h.get("memory_stats") or {}
    print(f"MemT / Sleep : cards={ms.get('cards_total', 0)} pending={ms.get('episodes_pending', 0)} sleeps={ms.get('sleep_runs', 0)}")
    print(f"SSD KV Cache : {h.get('cache_dir') or 'OFF'} (kv_bits={h.get('kv_bits') or 'fp16'})")
    print(f"Dashboard UI : {base}/ui")


def _cmd_bench(url: str) -> None:
    base = url.rstrip("/")
    def post(path: str, payload: dict):
        req = urllib.request.Request(
            f"{base}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=120) as r:
            return time.perf_counter() - t0, json.loads(r.read().decode("utf-8"))

    # 1. Solo coding DFlash-2
    dt, r = post("/v1/chat/completions", {
        "model": "forkmind-fast",
        "messages": [{"role": "user", "content": "Write a concise Python binary search function."}],
        "max_tokens": 128, "temperature": 0.0,
    })
    print(f"[1. Solo DFlash-2] {dt:.2f}s | {r['forkmind_meta']['tok_per_sec']} tok/s | comp={r['usage']['completion_tokens']}")

    # 2. 4-way concurrent Batched DFlash-2
    res = {}
    t0 = time.perf_counter()
    prompts = [
        "Explain B-trees in 3 bullet points.",
        "Explain TCP vs UDP in 3 bullet points.",
        "Explain hash collisions in 3 bullet points.",
        "Explain CAP theorem in 3 bullet points.",
    ]
    def _w(i, p):
        _, obj = post("/v1/chat/completions", {"model": "forkmind-fast", "messages": [{"role": "user", "content": p}], "max_tokens": 80, "temperature": 0.0})
        res[i] = obj["usage"]["completion_tokens"]
    ts = [threading.Thread(target=_w, args=(i, p)) for i, p in enumerate(prompts)]
    for t in ts: t.start()
    for t in ts: t.join()
    wall = time.perf_counter() - t0
    tot = sum(res.values())
    print(f"[2. 4-Way Batch  ] {wall:.2f}s | {tot} toks | {tot/wall:.1f} agg tok/s")

    # 3. Anthropic /v1/messages
    dt_a, ra = post("/v1/messages", {
        "model": "forkmind-fast",
        "max_tokens": 32,
        "messages": [{"role": "user", "content": "Reply with one word: Tokyo"}],
    })
    print(f"[3. Anthropic API] {dt_a:.2f}s | stop={ra['stop_reason']} | text={ra['content'][0]['text']!r}")

    # 4. OpenAI /v1/responses
    dt_r, rr = post("/v1/responses", {
        "model": "forkmind-fast",
        "max_output_tokens": 32,
        "input": "Reply with only the number: 12 * 12",
    })
    print(f"[4. Responses API] {dt_r:.2f}s | status={rr['status']} | output_text={rr['output_text']!r}")


def _cmd_sleep(url: str, force: bool = False) -> None:
    base = url.rstrip("/")
    req = urllib.request.Request(
        f"{base}/v1/memory/sleep",
        data=json.dumps({"force": force}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as r:
        res = json.loads(r.read().decode("utf-8"))
    print(json.dumps(res, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(prog="forkmind", description="ForkMind v2.0 All-in-One Apple Silicon MLX AI Fleet CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_up = sub.add_parser("up", help="Launch the entire ForkMind multi-model fleet in one command")
    p_up.add_argument("--profile", choices=["full", "fast", "lite"], default="full")
    p_up.add_argument("--config", default=None)
    p_up.add_argument("--wait", type=int, default=90)

    p_st = sub.add_parser("status", help="Show live status of all fleet nodes")
    p_st.add_argument("--profile", choices=["full", "fast", "lite"], default="full")
    p_st.add_argument("--config", default=None)

    sub.add_parser("down", help="Stop all managed fleet nodes")

    p_sl = sub.add_parser("sleep", help="Run MemT/Sleep episodic memory consolidation into UDR")
    p_sl.add_argument("--url", default="http://127.0.0.1:18940")
    p_sl.add_argument("--force", action="store_true")

    p_srv = sub.add_parser("serve", help="Start ForkMind HTTP/SSE server")
    p_srv.add_argument("extra", nargs=argparse.REMAINDER, help="Arguments forwarded to server.py")

    p_doc = sub.add_parser("doctor", help="Check live ForkMind server health and accelerators")
    p_doc.add_argument("--url", default="http://127.0.0.1:18940")
    p_doc.add_argument("--think-url", default=None, help="Instead, ask one model endpoint (…/v1) one question and check its thinking setting")
    p_doc.add_argument("--think-model", default=None, help="Model ID for --think-url (auto-detected if omitted)")
    p_doc.add_argument("--think-expect", choices=["off", "short", "any"], default="any", help="off: no thinking at all, short: thinking within --think-max-chars")
    p_doc.add_argument("--think-max-chars", type=int, default=2000)
    p_doc.add_argument("--think-limit-sec", type=float, default=70.0, help="Same limit as one council worker")
    p_doc.add_argument("--think-effort", default="none", help="reasoning_effort to send (forkmind-council sends none to workers and low to the judge)")
    p_doc.add_argument("--think-extra-body", type=json.loads, default=None, metavar="JSON", help="Extra request fields to try")

    p_bn = sub.add_parser("bench", help="Run live benchmark against a running ForkMind server")
    p_bn.add_argument("--url", default="http://127.0.0.1:18940")

    p_ask = sub.add_parser("ask", help="Run a single query via local ForkMind engine")
    p_ask.add_argument("prompt", help="User prompt")
    p_ask.add_argument("--mode", choices=["auto", "coding", "math", "ja_schema", "udr"], default="auto")
    p_ask.add_argument("--knowledge-dir", default=None)

    args = ap.parse_args()
    if args.cmd == "up":
        from fleet import fleet_up
        fleet_up(config_path=args.config, profile=args.profile, wait_sec=args.wait)
    elif args.cmd == "status":
        from fleet import fleet_status
        fleet_status(config_path=args.config, profile=args.profile)
    elif args.cmd == "down":
        from fleet import fleet_down
        fleet_down()
    elif args.cmd == "sleep":
        _cmd_sleep(args.url, force=args.force)
    elif args.cmd == "doctor":
        if args.think_url:
            from think_check import check_thinking, format_report
            result = check_thinking(
                args.think_url, model=args.think_model, expect=args.think_expect, max_think_chars=args.think_max_chars,
                limit_sec=args.think_limit_sec, reasoning_effort=args.think_effort, extra_body=args.think_extra_body,
            )
            print(format_report(result))
            sys.exit(0 if result["ok"] else 1)
        _cmd_doctor(args.url)
    elif args.cmd == "bench":
        _cmd_bench(args.url)
    elif args.cmd == "serve":
        import server
        sys.argv = ["server.py"] + list(args.extra)
        server.main()
    else:
        from engine import GLIMMER_DIR, GLIMMER_LORA
        from harness import strip_thinking
        from server import ForkMindState
        state = ForkMindState(GLIMMER_DIR, GLIMMER_LORA, args.knowledge_dir)
        if args.mode == "udr":
            r = state.udr.answer_udr(args.prompt)
            print(r.answer)
            print(f"\n[ForkMind UDR] triggered={r.triggered_retrieval} H_max={r.early_max_entropy} score={r.top_retrieval_score}", file=sys.stderr)
        else:
            cat = args.mode if args.mode != "auto" else "general"
            tr = state.harness.solve(args.prompt, cat)
            print(strip_thinking(tr.answer))
            print(f"\n[ForkMind] gear={tr.gear_shifted} branches={tr.branches_run} rollbacks={tr.rollbacks}", file=sys.stderr)


if __name__ == "__main__":
    main()
