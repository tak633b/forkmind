#!/usr/bin/env python3
"""Benchmark HuggingFaceSwarms/SmolSwarm-9B (Q4_K_M, llama-server --parallel 4)
on HARD_10 (10), BigCodeBench-Hard (20), and ARC-AGI-1 (20):
  1. Solo SmolSwarm-9B (1 agent, 1-shot, Think=OFF)
  2. Team@4 Shared-Blackboard Swarm (4 parallel agents -> Round 1 board -> Round 2 peer-review synthesis, Think=OFF)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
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

SWARM_URL = "http://127.0.0.1:18943/v1/chat/completions"

AGENT_ROLES = [
    ("Agent-1 (Direct)", "Solve directly and concisely. Post your solution and key reasoning to the shared board."),
    ("Agent-2 (Analytical)", "Work step by step from first principles and verify every edge case."),
    ("Agent-3 (Skeptic)", "Look for traps, boundary conditions, or subtle bugs before proposing your solution."),
    ("Agent-4 (Alternative)", "Try an alternative derivation or implementation to cross-check the team."),
]


def call_swarm(messages: list[dict], temperature: float = 0.7, max_tokens: int = 1024) -> str:
    payload = {
        "model": "smolswarm-9b",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 40,
    }
    req = urllib.request.Request(
        SWARM_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode("utf-8"))
    return (d["choices"][0]["message"].get("content") or "").strip()


def run_team4_blackboard(prompt: str, max_tokens: int = 1024, arc_task: dict | None = None) -> tuple[float, str]:
    """SmolSwarm-style 2-Round Shared-Blackboard Swarm (4 parallel agents, no central orchestrator)."""
    t0 = time.perf_counter()

    # Round 1: 4 agents post independent proposals in parallel to the shared board
    def _r1(idx: int) -> tuple[str, str]:
        name, role = AGENT_ROLES[idx]
        temp = 0.0 if idx == 0 else (0.5 + 0.15 * idx)
        txt = call_swarm(
            [
                {"role": "system", "content": f"You are {name} in a 4-agent collaborative swarm. {role}"},
                {"role": "user", "content": prompt},
            ],
            temperature=temp,
            max_tokens=max_tokens,
        )
        return name, txt

    with ThreadPoolExecutor(max_workers=4) as ex:
        r1_posts = list(ex.map(_r1, range(4)))

    # If ARC-AGI, check deterministic train-grid pass right after Round 1!
    if arc_task is not None:
        for _, txt in r1_posts:
            ex_ok, ntr, _, _, _ = eval_arc_program(extract_python_code(txt), arc_task)
            if ex_ok == ntr:
                return time.perf_counter() - t0, txt

    # Build shared blackboard summary
    board = "\n\n".join(
        f"=== {name} ===\n{txt[:1800]}" for name, txt in r1_posts
    )

    # Round 2: Peer-review synthesis reading the shared board (collaborative convergence)
    final = call_swarm(
        [
            {
                "role": "system",
                "content": (
                    "You are collaborating on a shared team blackboard with 4 agents. "
                    "Review all 4 proposals, identify any bugs, edge cases, or calculation errors, "
                    "and output ONLY the single best verified final answer cleanly."
                ),
            },
            {
                "role": "user",
                "content": f"Original Task:\n{prompt}\n\nShared Blackboard (Round 1):\n{board}\n\nProvide the final verified answer:",
            },
        ],
        temperature=0.0,
        max_tokens=max_tokens,
    )
    return time.perf_counter() - t0, final


def main() -> None:
    arc_tasks = json.loads(ARC_PATH.read_text(encoding="utf-8"))
    bcb_tasks = json.loads(BCB_PATH.read_text(encoding="utf-8"))
    out = {}

    # 1. HARD_10: Solo vs Team@4 Blackboard
    for mode in ("solo", "team4"):
        ok_m = ok_c = 0
        dts = []
        print(f"\n=== [HARD_10] SmolSwarm-9B ({mode}) ===", flush=True)
        for tid, cat, q, kind, exp in HARD_10:
            t0 = time.perf_counter()
            if mode == "solo":
                ans = call_swarm([{"role": "user", "content": q}], temperature=0.0, max_tokens=768)
                dt = time.perf_counter() - t0
            else:
                dt, ans = run_team4_blackboard(q, max_tokens=768)
            ok = grade(kind, exp, ans)
            if cat == "math":
                ok_m += int(ok)
            else:
                ok_c += int(ok)
            dts.append(dt)
            print(f"  [{tid}/{cat}] {'PASS' if ok else 'FAIL'} | {dt:5.2f}s | {ans.replace(chr(10), ' ')[:45]}", flush=True)
        out[f"hard10_{mode}"] = {
            "score": ok_m + ok_c, "math": ok_m, "code": ok_c,
            "avg_sec": round(sum(dts) / len(dts), 2),
        }
        print(f"-> HARD_10 {mode}: {ok_m+ok_c}/10 (math={ok_m}/5, code={ok_c}/5) | avg={out[f'hard10_{mode}']['avg_sec']}s", flush=True)

    # 2. BigCodeBench-Hard (20): Team@4 Blackboard
    bcb_hits = 0
    bcb_dts = []
    bcb_passed = []
    print("\n=== [BigCodeBench-Hard / 20] SmolSwarm-9B (Team@4 Blackboard) ===", flush=True)
    for idx, row in enumerate(bcb_tasks):
        prompt = (
            row["instruct_prompt"]
            + "\n\nReturn ONLY a single self-contained ```python ... ``` code block implementing the requested function with all required imports."
        )
        dt, txt = run_team4_blackboard(prompt, max_tokens=1024)
        ok, err = eval_bcb_code(extract_python_code(txt), row["test"])
        bcb_hits += int(ok)
        bcb_dts.append(dt)
        if ok:
            bcb_passed.append(row["task_id"])
        print(f"  [BCB {idx+1:2d}/20 {row['task_id']:17s}] {dt:5.2f}s | {'PASS' if ok else 'FAIL'} ({err[:42]})", flush=True)
    out["bcb_team4"] = {"hits": bcb_hits, "avg_sec": round(sum(bcb_dts) / len(bcb_dts), 2), "passed": bcb_passed}
    print(f"-> BigCodeBench-Hard Team@4: {bcb_hits}/20 ({bcb_hits*5}%) | avg={out['bcb_team4']['avg_sec']}s | passed={bcb_passed}", flush=True)

    # 3. ARC-AGI-1 (20): Team@4 Blackboard + Train-Grid Verify
    arc_hits = 0
    arc_dts = []
    arc_passed = []
    print("\n=== [ARC-AGI-1 / 20] SmolSwarm-9B (Team@4 Blackboard + Verify) ===", flush=True)
    for idx, task in enumerate(arc_tasks):
        prompt = format_arc_prompt(task)
        dt, txt = run_team4_blackboard(prompt, max_tokens=1024, arc_task=task)
        ex, ntr, pix, pred, err = eval_arc_program(extract_python_code(txt), task)
        ok = pred == task["test"][0]["output"]
        arc_hits += int(ok)
        arc_dts.append(dt)
        if ok:
            arc_passed.append(task["id"])
        print(f"  [ARC {idx+1:2d}/20 {task['id']}] {dt:5.2f}s | train={ex}/{ntr} (pix={pix:.2f}) | TEST={'PASS' if ok else 'FAIL'}", flush=True)
    out["arc_team4"] = {"hits": arc_hits, "avg_sec": round(sum(arc_dts) / len(arc_dts), 2), "passed": arc_passed}
    print(f"-> ARC-AGI-1 Team@4: {arc_hits}/20 ({arc_hits*5}%) | avg={out['arc_team4']['avg_sec']}s | passed={arc_passed}", flush=True)

    Path("/Users/tak633b/.gemini/antigravity-cli/brain/6acb5a45-dadd-4707-9afe-9776dcab4422/scratch/smolswarm_9b_results.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print("\n================ SMOLSWARM-9B FINAL SUMMARY ================", flush=True)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
