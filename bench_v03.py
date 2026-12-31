#!/usr/bin/env python3
"""ForkMind v0.3 Benchmark Suite:
  1. ARC-AGI-1 Public Eval (20 tasks):
       - Deterministic Grid Feature Summary (color histograms, shape deltas, changed-cell counts)
       - Two-Mode Forkable KV Search (up to 6 attempts, stops immediately on 100% train match):
           * Mode A (Surgical Refinement when best_pix >= 0.75): shows best near-miss transform() + exact mismatched cells -> Think=ON bugfix
           * Mode B (Fresh Evolutionary Rollback when best_pix < 0.75): clean KV rollback + diverse temp forks (0ms re-prefill!)
  2. BigCodeBench-Hard (20 tasks):
       - Always-on Spec-Based Executable Self-Test (unittest + mock/tempfile) generated on a forked side-channel
       - Real KV-Rollback Self-Healing Loop (up to 2 rollbacks with exact failing traceback)
       - Entropy-Triggered Think=ON Spec Audit (return types, defaults, edge cases)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from engine import ForkMindEngine  # noqa: E402
from harness import ForkMindHarness, extract_python_code, run_python_sandbox  # noqa: E402
from bench_arc_and_bcb import (  # noqa: E402
    ARC_PATH,
    BCB_PATH,
    eval_arc_program,
    eval_bcb_code,
    fmt_grid,
)

OUT_JSON = str(ROOT / "forkmind_v03_results.json")


# ---------------- ARC-AGI v0.3 Enhanced Prompt & Two-Mode Solver ----------------

def summarize_pair_features(pair: dict) -> str:
    gi, go = pair["input"], pair["output"]
    hi, wi = len(gi), len(gi[0])
    ho, wo = len(go), len(go[0])
    ci = dict(sorted(Counter(x for r in gi for x in r).items()))
    co = dict(sorted(Counter(x for r in go for x in r).items()))
    same_shape = (hi == ho and wi == wo)
    if same_shape:
        changed = sum(1 for r in range(hi) for c in range(wi) if gi[r][c] != go[r][c])
        extra = f"same shape, {changed}/{hi*wi} cells changed"
    else:
        extra = f"shape {hi}x{wi} -> {ho}x{wo}"
    return f"Features: {extra} | in_colors={ci} | out_colors={co}"


def format_arc_prompt_v3(task: dict) -> str:
    lines = [
        "Solve this ARC-AGI grid transformation puzzle. Each cell is an integer color 0-9 (0 is usually background).",
        "Carefully compare input -> output across ALL training examples (check objects, connected components, symmetry, tiling, gravity, bounding boxes, color mapping, XOR/overlay, cropping).",
        "Write a clean, general Python function `def transform(grid: list[list[int]]) -> list[list[int]]:` (never hardcode outputs).",
        "Return ONLY a ```python ... ``` code block.\n",
    ]
    for i, pair in enumerate(task["train"]):
        lines.append(f"=== Train {i} | {summarize_pair_features(pair)} ===")
        lines.append("Input:")
        lines.append(fmt_grid(pair["input"]))
        lines.append("Output:")
        lines.append(fmt_grid(pair["output"]))
        lines.append("")
    t_in = task["test"][0]["input"]
    lines.append(f"=== Test Input ({len(t_in)}x{len(t_in[0])}) ===")
    lines.append(fmt_grid(t_in))
    return "\n".join(lines)


def run_arc_v3(eng: ForkMindEngine, harness: ForkMindHarness) -> dict:
    tasks = json.load(open(ARC_PATH))
    print(f"\n================ [BENCH 1/2] ARC-AGI Public Eval — ForkMind v0.3 ({len(tasks)} tasks) ================", flush=True)
    t0 = time.perf_counter()
    hits = 0
    train_full = 0
    total_rbs = 0
    details = []

    for idx, task in enumerate(tasks):
        prompt = format_arc_prompt_v3(task)
        # Attempt 1: Fast Think=OFF pass (catches easy rules in <5s)
        snap_off = harness._prefill_task("coding", prompt, enable_thinking=False)
        r1 = eng.decode_from_snapshot(snap_off, max_tokens=768, temperature=0.0)
        best_code = extract_python_code(r1.text)
        best = eval_arc_program(best_code, task)  # (ex, ntr, pix, pred, err)
        attempts = 1
        rbs = 0

        # Pre-bake clean Think=ON snapshot S_think ONCE if Attempt 1 didn't hit 100% train!
        if best[0] < best[1]:
            snap_think = harness._prefill_task("coding", prompt, enable_thinking=True)

            # Attempt 2: Deep Think=ON from clean S_think (0ms extra prompt pollution)
            r2 = eng.decode_from_snapshot(snap_think, max_tokens=1400, temperature=0.0)
            attempts += 1
            c2 = extract_python_code(r2.text)
            res2 = eval_arc_program(c2, task)
            if (res2[0], res2[2]) > (best[0], best[2]):
                best, best_code = res2, c2

            # Attempts 3..6: Adaptive Two-Mode KV-Rollback Search!
            for round_i in range(4):
                if best[0] == best[1]:
                    break
                eng.stats["total_rollbacks"] += 1
                rbs += 1; total_rbs += 1

                if best[2] >= 0.72 and best_code.strip() and round_i in (0, 2):
                    # Mode A: SURGICAL REFINEMENT of the near-miss transform()!
                    refine_msg = (
                        f"\n\n[SURGICAL FIX — Your best candidate got {best[0]}/{best[1]} exact train grids "
                        f"(pixel accuracy {best[2]*100:.1f}%). Exact mismatch: {best[4]}]\n"
                        f"Near-miss code:\n```python\n{best_code[:1800]}\n```\n"
                        "Find the exact subtle edge case or bug in this logic and output the fixed `def transform(grid)` inside ```python ... ```."
                    )
                    snap_ref = harness._prefill_task("coding", prompt + refine_msg, enable_thinking=True)
                    rr = eng.decode_from_snapshot(snap_ref, max_tokens=1400, temperature=0.15 if round_i == 0 else 0.35, seed=5000 + idx * 10 + round_i)
                else:
                    # Mode B: FRESH DIVERSE HYPOTHESIS directly forked from S_think (0ms re-prefill!)
                    temp = 0.45 if round_i % 2 == 1 else 0.65
                    rr = eng.decode_from_snapshot(snap_think, max_tokens=1400, temperature=temp, seed=7000 + idx * 10 + round_i)

                attempts += 1
                cr = extract_python_code(rr.text)
                res_r = eval_arc_program(cr, task)
                if (res_r[0], res_r[2]) > (best[0], best[2]):
                    best, best_code = res_r, cr

        ex, ntr, pix, test_pred, err = best
        test_ok = test_pred == task["test"][0]["output"]
        hits += int(test_ok)
        train_full += int(ex == ntr)
        details.append({"id": task["id"], "test_ok": test_ok, "train_exact": f"{ex}/{ntr}", "pix": round(pix, 3), "attempts": attempts, "rollbacks": rbs})
        print(f"  [ARC v0.3 {idx+1:2d}/20 {task['id']}] att={attempts} rb={rbs} train={ex}/{ntr} (pix={pix:.2f}) | TEST={'PASS' if test_ok else 'FAIL'}", flush=True)

    sec = time.perf_counter() - t0
    print(f"==> ARC-AGI ForkMind v0.3: TEST {hits}/{len(tasks)} ({hits/len(tasks)*100:.1f}%) | train_full={train_full}/{len(tasks)} | rollbacks={total_rbs} | {sec:.1f}s\n", flush=True)
    return {"hits": hits, "train_full": train_full, "rollbacks": total_rbs, "sec": round(sec, 1), "n": len(tasks), "details": details}


# ---------------- BigCodeBench-Hard v0.3 Spec-Test + Real KV-Rollback Solver ----------------

def solve_bcb_v3(eng: ForkMindEngine, harness: ForkMindHarness, prompt: str, entry_point: str) -> tuple[str, int, int, list[str]]:
    """Spec-Based Executable Self-Test + Real KV-Rollback Self-Healing Loop (100% zero-leak!)."""
    notes: list[str] = []
    # 1. Draft 1 with Think=ON (BigCodeBench-Hard has complex multi-lib specs)
    snap_s0 = harness._prefill_task("coding", prompt, enable_thinking=True)
    r1 = eng.decode_from_snapshot(snap_s0, max_tokens=1024, temperature=0.0)
    code = extract_python_code(r1.text)
    branches = 1
    rbs = 0

    # 2. Generate runnable Spec-Based Self-Tests on a side-channel (uses mocks/tempdir for I/O!)
    test_gen_prompt = (
        f"Given this specification for `{entry_point}`:\n{prompt}\n\n"
        f"Write a short, runnable Python smoke & edge-case test script (NO external uninstalled packages, "
        f"use `unittest.mock` for network/FTP/subprocess and `tempfile.TemporaryDirectory()` for files) "
        f"that calls `{entry_point}(...)` on 2-3 representative inputs and verifies return types, structure, and values with `assert`. "
        f"Assume `{entry_point}` is already defined in the same file. Output ONLY a ```python ... ``` block."
    )
    snap_t = harness._prefill_task("coding", test_gen_prompt, enable_thinking=False)
    rt = eng.decode_from_snapshot(snap_t, max_tokens=512, temperature=0.0)
    self_test_code = extract_python_code(rt.text)

    # 3. Execute Draft 1 + Self-Tests -> KV-Rollback Self-Healing Loop (up to 2 rollbacks!)
    for rb_i in range(2):
        # First check standalone syntax+import
        ok_syn, err_syn = run_python_sandbox(code, timeout=4.0)
        if not ok_syn:
            err_msg = f"Standalone execution error: {err_syn}"
            ok_run = False
        elif entry_point in self_test_code:
            ok_run, err_test = run_python_sandbox(code + "\n\n" + self_test_code, timeout=6.0)
            err_msg = f"Spec self-test failed: {err_test}" if not ok_run else "OK"
        else:
            ok_run, err_msg = True, "syntax_only"

        if ok_run:
            notes.append(f"pass_at_rb{rb_i}:{err_msg}")
            break

        # REAL KV-ROLLBACK to S0 with compact 1-line negative constraint!
        eng.stats["total_rollbacks"] += 1
        rbs += 1
        notes.append(f"rb{rbs}:{err_msg[:70]}")
        neg = (
            f"\n\n[KV-ROLLBACK VERIFIER FEEDBACK: Previous implementation of `{entry_point}` failed execution: {err_msg}. "
            "Check exact imports, function signature, return type, and edge cases, then output the corrected self-contained code inside ```python ... ```.]"
        )
        snap_fix = harness._prefill_task("coding", prompt + neg, enable_thinking=True)
        rf = eng.decode_from_snapshot(snap_fix, max_tokens=1024, temperature=0.15 * rb_i, seed=8000 + rb_i)
        branches += 1
        new_code = extract_python_code(rf.text)
        if new_code.strip():
            code = new_code

    return code, branches, rbs, notes


def run_bcb_v3(eng: ForkMindEngine, harness: ForkMindHarness) -> dict:
    tasks = json.load(open(BCB_PATH))
    print(f"\n================ [BENCH 2/2] BigCodeBench-Hard — ForkMind v0.3 ({len(tasks)} tasks) ================", flush=True)
    t0 = time.perf_counter()
    hits = 0
    total_rbs = 0
    details = []

    for idx, row in enumerate(tasks):
        code, br, rbs, notes = solve_bcb_v3(eng, harness, row["instruct_prompt"], row["entry_point"])
        total_rbs += rbs
        ok, err = eval_bcb_code(code, row["test"])
        hits += int(ok)
        details.append({"task_id": row["task_id"], "ok": ok, "branches": br, "rb": rbs, "notes": notes, "err": err[:80]})
        print(f"  [BCB v0.3 {idx+1:2d}/20 {row['task_id']}] br={br} rb={rbs} | {'PASS' if ok else 'FAIL'} ({err[:45]}) {notes}", flush=True)

    sec = time.perf_counter() - t0
    print(f"==> BigCodeBench-Hard ForkMind v0.3: {hits}/{len(tasks)} ({hits/len(tasks)*100:.1f}%) | rollbacks={total_rbs} | {sec:.1f}s\n", flush=True)
    return {"hits": hits, "rollbacks": total_rbs, "sec": round(sec, 1), "n": len(tasks), "details": details}


def main() -> None:
    t0 = time.perf_counter()
    eng = ForkMindEngine()
    harness = ForkMindHarness(eng)
    print(f"ForkMind v0.3 loaded in {eng.load_sec:.2f}s", flush=True)

    arc_res = run_arc_v3(eng, harness)
    bcb_res = run_bcb_v3(eng, harness)

    summary = {
        "arc_agi_v03": arc_res,
        "bcb_hard_v03": bcb_res,
        "engine_stats": eng.stats,
        "total_sec": round(time.perf_counter() - t0, 1),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n================ FORKMIND v0.3 FINAL SUMMARY ================")
    print(f"  ARC-AGI (20):           Base 3/20 (15%) -> v0.2 5/20 (25%) -> v0.3 {arc_res['hits']}/20 ({arc_res['hits']*5}%)")
    print(f"  BigCodeBench-Hard (20): Base 2/20 (10%) -> v0.2 2/20 (10%) -> v0.3 {bcb_res['hits']}/20 ({bcb_res['hits']*5}%)")
    print(f"  Engine Stats: {json.dumps(eng.stats)}")
    print(f"  Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
