#!/usr/bin/env python3
"""ForkMind v1.9 Unified `preset="auto"` Benchmark across ALL 3 Hard Benchmarks:
  1. HARD_10 (10 tasks)          -> auto-routes to `fast`   (Glimmer×2 -> Neutrino-2)
  2. BigCodeBench-Hard (20)      -> auto-routes to `code`   (Qwen4-35B×2 Auto-Effort 2560 -> Neutrino-2)
  3. ARC-AGI-1 Public Eval (20)  -> auto-routes to `verify` (4-Model Swarm: Glimmer + Qwen4 + Neutrino-2 + SmolSwarm-9B×2 + Round-2 Blackboard Repair)
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_council_scaling import HARD_10, grade  # noqa: E402
from bench_arc_bcb_council_vs_cloud import (  # noqa: E402
    ARC_PATH,
    BCB_PATH,
    eval_arc_program,
    eval_bcb_code,
    extract_python_code,
    format_arc_prompt,
)
from bench_heterogeneous_council import make_arc_train_verify_script  # noqa: E402

FORKMIND_URL = "http://127.0.0.1:18940/v1/chat/completions"


def call_auto_council(prompt: str, max_tokens: int = 1536, verify_script: str | None = None) -> tuple[float, str, dict]:
    payload = {
        "model": "forkmind-council",
        "preset": "auto",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if verify_script:
        payload["verify_script"] = verify_script
    req = urllib.request.Request(
        FORKMIND_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    txt = data["choices"][0]["message"]["content"] or ""
    meta = data.get("forkmind_council") or data.get("forkmind") or {}
    return dt, txt, meta


def main() -> None:
    arc_tasks = json.loads(ARC_PATH.read_text(encoding="utf-8"))
    bcb_tasks = json.loads(BCB_PATH.read_text(encoding="utf-8"))
    out = {}

    # 1. HARD_10 (10)
    print("\n=== [1/3 HARD_10] ForkMind v1.9 preset='auto' ===", flush=True)
    ok_m = ok_c = 0
    dts = []
    for tid, cat, q, kind, exp in HARD_10:
        dt, ans, meta = call_auto_council(q, max_tokens=768)
        ok = grade(kind, exp, ans)
        if cat == "math":
            ok_m += int(ok)
        else:
            ok_c += int(ok)
        dts.append(dt)
        print(f"  [{tid}/{cat}] {'PASS' if ok else 'FAIL'} | {dt:5.2f}s | {ans.replace(chr(10), ' ')[:45]}", flush=True)
    out["hard10"] = {"score": ok_m + ok_c, "math": ok_m, "code": ok_c, "avg_sec": round(sum(dts) / len(dts), 2)}
    print(f"-> HARD_10 (auto): {ok_m+ok_c}/10 (math={ok_m}/5, code={ok_c}/5) | avg={out['hard10']['avg_sec']}s", flush=True)

    # 2. BigCodeBench-Hard (20)
    print("\n=== [2/3 BigCodeBench-Hard / 20] ForkMind v1.9 preset='auto' ===", flush=True)
    bcb_hits = 0
    bcb_dts = []
    bcb_passed = []
    for idx, row in enumerate(bcb_tasks):
        prompt = (
            row["instruct_prompt"]
            + "\n\nReturn ONLY a single self-contained ```python ... ``` code block implementing the requested function with all required imports."
        )
        dt, txt, meta = call_auto_council(prompt, max_tokens=1536)
        ok, err = eval_bcb_code(extract_python_code(txt), row["test"])
        bcb_hits += int(ok)
        bcb_dts.append(dt)
        if ok:
            bcb_passed.append(row["task_id"])
        print(f"  [BCB {idx+1:2d}/20 {row['task_id']:17s}] {dt:5.2f}s | {'PASS' if ok else 'FAIL'} ({err[:42]})", flush=True)
    out["bcb"] = {"hits": bcb_hits, "avg_sec": round(sum(bcb_dts) / len(bcb_dts), 2), "passed": bcb_passed}
    print(f"-> BigCodeBench-Hard (auto): {bcb_hits}/20 ({bcb_hits*5}%) | avg={out['bcb']['avg_sec']}s | passed={bcb_passed}", flush=True)

    # 3. ARC-AGI-1 (20) — 4-Model Heterogeneous Verified Swarm + Round-2 Blackboard Repair!
    print("\n=== [3/3 ARC-AGI-1 / 20] ForkMind v1.9 preset='auto' (4-Model Swarm + R2 Blackboard) ===", flush=True)
    arc_hits = 0
    arc_dts = []
    arc_passed = []
    for idx, task in enumerate(arc_tasks):
        prompt = format_arc_prompt(task)
        vscript = make_arc_train_verify_script(task)
        dt, txt, meta = call_auto_council(prompt, max_tokens=1536, verify_script=vscript)
        ex, ntr, pix, pred, err = eval_arc_program(extract_python_code(txt), task)
        ok = pred == task["test"][0]["output"]
        arc_hits += int(ok)
        arc_dts.append(dt)
        if ok:
            arc_passed.append(task["id"])
        print(f"  [ARC {idx+1:2d}/20 {task['id']}] {dt:5.2f}s | train={ex}/{ntr} (pix={pix:.2f}) | TEST={'PASS' if ok else 'FAIL'}", flush=True)
    out["arc"] = {"hits": arc_hits, "avg_sec": round(sum(arc_dts) / len(arc_dts), 2), "passed": arc_passed}
    print(f"-> ARC-AGI-1 (auto): {arc_hits}/20 ({arc_hits*5}%) | avg={out['arc']['avg_sec']}s | passed={arc_passed}", flush=True)

    Path("/Users/tak633b/.gemini/antigravity-cli/brain/6acb5a45-dadd-4707-9afe-9776dcab4422/scratch/v19_auto_council_results.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print("\n================ FORKMIND v1.9 AUTO-COUNCIL FINAL SUMMARY ================", flush=True)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
