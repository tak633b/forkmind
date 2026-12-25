#!/usr/bin/env python3
"""ForkMind v0.2 Benchmark Suite on Two High-Gap (Cloud vs Local) Public Benchmarks:
  1. ARC-AGI-1 Public Evaluation (20 tasks):
       Glimmer 1.5 v4 Standalone (1-pass) vs ForkMind (Forkable KV + Program Synthesis + Train-Grid Verify + KV-Rollback)
  2. BigCodeBench-Hard (20 tasks):
       Glimmer 1.5 v4 Standalone (1-pass) vs ForkMind (KV Cartridges + Entropy Auto Gear-Shift + KV-Rollback + Self-Test)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Optional

sys.path.insert(0, "/Users/tak633b/projects/forkmind")
from engine import ForkMindEngine  # noqa: E402
from harness import ForkMindHarness, extract_python_code, run_python_sandbox  # noqa: E402

ARC_PATH = "/Users/tak633b/projects/forkmind/benchmarks/arc_eval_20.json"
BCB_PATH = "/Users/tak633b/projects/forkmind/benchmarks/bcb_hard_20.json"
OUT_JSON = "/Users/tak633b/projects/forkmind/forkmind_arc_bcb_results.json"


# ---------------- ARC-AGI Helpers ----------------

def fmt_grid(g: list[list[int]]) -> str:
    return "\n".join(" ".join(str(x) for x in row) for row in g)


def format_arc_prompt(task: dict) -> str:
    lines = [
        "Solve this ARC-AGI grid transformation puzzle. Each cell is an integer color 0-9.",
        "Analyze the input -> output rule across ALL training examples, then write a Python function:",
        "`def transform(grid: list[list[int]]) -> list[list[int]]:`",
        "that implements the exact general rule (do NOT hardcode outputs). Return ONLY a ```python ... ``` code block.\n",
    ]
    for i, pair in enumerate(task["train"]):
        h_in, w_in = len(pair["input"]), len(pair["input"][0])
        h_out, w_out = len(pair["output"]), len(pair["output"][0])
        lines.append(f"=== Train {i} (input {h_in}x{w_in} -> output {h_out}x{w_out}) ===")
        lines.append("Input:")
        lines.append(fmt_grid(pair["input"]))
        lines.append("Output:")
        lines.append(fmt_grid(pair["output"]))
        lines.append("")
    t_in = task["test"][0]["input"]
    lines.append(f"=== Test Input ({len(t_in)}x{len(t_in[0])}) ===")
    lines.append(fmt_grid(t_in))
    return "\n".join(lines)


def eval_arc_program(code: str, task: dict) -> tuple[int, int, float, Optional[list[list[int]]], str]:
    """Run `transform(grid)` in isolated subprocess on ALL train grids (for self-verify) and test input.
    Returns (train_exact_passes, n_train, mean_pixel_acc, pred_test_grid, compact_error_feedback).
    """
    if not code.strip() or "def transform" not in code:
        return 0, len(task["train"]), 0.0, None, "Missing `def transform(grid)` function."

    harness_script = (
        code
        + "\n\nimport json, copy\n"
        + f"TRAIN = {json.dumps(task['train'])}\n"
        + f"TEST_IN = {json.dumps(task['test'][0]['input'])}\n"
        + """
exact = 0
pix_accs = []
errs = []
for i, pair in enumerate(TRAIN):
    try:
        out = transform(copy.deepcopy(pair['input']))
        exp = pair['output']
        if out == exp:
            exact += 1
            pix_accs.append(1.0)
        else:
            if not isinstance(out, list) or not out or not isinstance(out[0], list):
                errs.append(f'Train {i}: invalid grid type')
                pix_accs.append(0.0)
            elif len(out) != len(exp) or len(out[0]) != len(exp[0]):
                errs.append(f'Train {i}: shape got {len(out)}x{len(out[0])} expected {len(exp)}x{len(exp[0])}')
                pix_accs.append(0.0)
            else:
                tot = len(exp) * len(exp[0])
                diffs = []
                matches = 0
                for r in range(len(exp)):
                    for c in range(len(exp[0])):
                        if out[r][c] == exp[r][c]:
                            matches += 1
                        elif len(diffs) < 3:
                            diffs.append(f'({r},{c}):got {out[r][c]} exp {exp[r][c]}')
                pix_accs.append(matches / max(tot, 1))
                errs.append(f'Train {i}: {tot-matches}/{tot} wrong ({", ".join(diffs)})')
    except Exception as e:
        errs.append(f'Train {i}: {type(e).__name__}: {e}')
        pix_accs.append(0.0)

try:
    test_out = transform(copy.deepcopy(TEST_IN))
except Exception:
    test_out = None
print(json.dumps({'exact': exact, 'n': len(TRAIN), 'pix': sum(pix_accs)/max(len(pix_accs),1), 'test_out': test_out, 'err': '; '.join(errs[:2])}))
"""
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(harness_script)
        path = tf.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=4.0)
        if p.returncode != 0:
            err = (p.stderr or p.stdout).strip().splitlines()
            return 0, len(task["train"]), 0.0, None, err[-1] if err else "RuntimeError"
        last_line = p.stdout.strip().splitlines()[-1]
        res = json.loads(last_line)
        return int(res["exact"]), int(res["n"]), float(res["pix"]), res["test_out"], str(res["err"])
    except subprocess.TimeoutExpired:
        return 0, len(task["train"]), 0.0, None, "TimeoutError"
    except Exception as e:
        return 0, len(task["train"]), 0.0, None, str(e)
    finally:
        try:
            os.unlink(path)
        except Exception:
            pass


def run_arc_benchmark(eng: ForkMindEngine, harness: ForkMindHarness) -> dict:
    tasks = json.load(open(ARC_PATH))
    print(f"\n================ [BENCH 1/2] ARC-AGI Public Eval ({len(tasks)} tasks) ================", flush=True)

    # Arm A: Glimmer 1.5 v4 Standalone (1-pass Think=OFF)
    t0 = time.perf_counter()
    base_hits = 0
    base_train_full = 0
    base_details = []
    for idx, task in enumerate(tasks):
        prompt = format_arc_prompt(task)
        snap = harness._prefill_task("coding", prompt, enable_thinking=False)
        r = eng.decode_from_snapshot(snap, max_tokens=768, temperature=0.0)
        code = extract_python_code(r.text)
        ex, ntr, pix, test_pred, err = eval_arc_program(code, task)
        test_ok = test_pred == task["test"][0]["output"]
        base_hits += int(test_ok)
        base_train_full += int(ex == ntr)
        base_details.append({"id": task["id"], "test_ok": test_ok, "train_exact": f"{ex}/{ntr}", "pix": round(pix, 3)})
        print(f"  [Base {idx+1:2d}/20 {task['id']}] train={ex}/{ntr} (pix={pix:.2f}) | TEST={'PASS' if test_ok else 'FAIL'}", flush=True)
    base_sec = time.perf_counter() - t0
    print(f"==> ARC-AGI Base (Standalone 1-pass): TEST {base_hits}/{len(tasks)} ({base_hits/len(tasks)*100:.1f}%) | train_full={base_train_full}/{len(tasks)} | {base_sec:.1f}s\n", flush=True)

    # Arm B: ForkMind (Forkable KV + Train-Grid Deterministic Verifier + KV-Rollback Self-Healing + Diverse Fork!)
    t1 = time.perf_counter()
    fm_hits = 0
    fm_train_full = 0
    fm_rollbacks = 0
    fm_details = []
    for idx, task in enumerate(tasks):
        prompt = format_arc_prompt(task)
        # 1. Prefill ONCE -> S_off (and S_think on demand)
        snap_off = harness._prefill_task("coding", prompt, enable_thinking=False)
        r1 = eng.decode_from_snapshot(snap_off, max_tokens=768, temperature=0.0)
        best = eval_arc_program(extract_python_code(r1.text), task)  # (ex, ntr, pix, pred, err)
        attempts = 1
        rbs = 0

        if best[0] < best[1]:
            # KV-Rollback #1: Think=ON with 1-line negative constraint from Train-Grid Verifier!
            eng.stats["total_rollbacks"] += 1
            rbs += 1; fm_rollbacks += 1
            neg1 = f"\n\n[VERIFIER FEEDBACK: Previous hypothesis failed on training grids: {best[4]}. Rethink the exact general visual rule carefully.]"
            snap_t1 = harness._prefill_task("coding", prompt + neg1, enable_thinking=True)
            r2 = eng.decode_from_snapshot(snap_t1, max_tokens=1152, temperature=0.0)
            attempts += 1
            cand2 = eval_arc_program(extract_python_code(r2.text), task)
            if (cand2[0], cand2[2]) > (best[0], best[2]):
                best = cand2

            # KV-Rollback #2 (if still not 100% train): Fork snap_t1 (0ms prefill!) with temp=0.45 diverse rule search!
            if best[0] < best[1]:
                r3 = eng.decode_from_snapshot(snap_t1, max_tokens=1152, temperature=0.45, seed=2026 + idx)
                attempts += 1
                cand3 = eval_arc_program(extract_python_code(r3.text), task)
                if (cand3[0], cand3[2]) > (best[0], best[2]):
                    best = cand3

            # KV-Rollback #3 (if still not 100% train): Fresh rollback with updated feedback!
            if best[0] < best[1]:
                eng.stats["total_rollbacks"] += 1
                rbs += 1; fm_rollbacks += 1
                neg2 = f"\n\n[VERIFIER FEEDBACK: Still failing training grids: {best[4]}. Try a completely different geometric/color/object hypothesis.]"
                snap_t2 = harness._prefill_task("coding", prompt + neg2, enable_thinking=True)
                r4 = eng.decode_from_snapshot(snap_t2, max_tokens=1152, temperature=0.25, seed=3030 + idx)
                attempts += 1
                cand4 = eval_arc_program(extract_python_code(r4.text), task)
                if (cand4[0], cand4[2]) > (best[0], best[2]):
                    best = cand4

        ex, ntr, pix, test_pred, err = best
        test_ok = test_pred == task["test"][0]["output"]
        fm_hits += int(test_ok)
        fm_train_full += int(ex == ntr)
        fm_details.append({"id": task["id"], "test_ok": test_ok, "train_exact": f"{ex}/{ntr}", "pix": round(pix, 3), "attempts": attempts, "rollbacks": rbs})
        print(f"  [ForkMind {idx+1:2d}/20 {task['id']}] att={attempts} rb={rbs} train={ex}/{ntr} (pix={pix:.2f}) | TEST={'PASS' if test_ok else 'FAIL'}", flush=True)
    fm_sec = time.perf_counter() - t1
    print(f"==> ARC-AGI ForkMind: TEST {fm_hits}/{len(tasks)} ({fm_hits/len(tasks)*100:.1f}%) | train_full={fm_train_full}/{len(tasks)} | rollbacks={fm_rollbacks} | {fm_sec:.1f}s\n", flush=True)

    return {
        "base_hits": base_hits, "base_train_full": base_train_full, "base_sec": round(base_sec, 1),
        "forkmind_hits": fm_hits, "forkmind_train_full": fm_train_full, "forkmind_sec": round(fm_sec, 1),
        "rollbacks": fm_rollbacks, "n": len(tasks),
        "base_details": base_details, "forkmind_details": fm_details,
    }


# ---------------- BigCodeBench-Hard Helpers ----------------

def eval_bcb_code(code: str, test_code: str) -> tuple[bool, str]:
    """Run official BigCodeBench unittest suite in isolated subprocess."""
    if not code.strip():
        return False, "EmptyCode"
    full = code + "\n\n" + test_code + "\n\nif __name__ == '__main__':\n    unittest.main()\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(full)
        path = tf.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=8.0)
        if p.returncode == 0:
            return True, "OK"
        lines = (p.stderr or p.stdout).strip().splitlines()
        return False, lines[-1] if lines else f"exit {p.returncode}"
    except subprocess.TimeoutExpired:
        return False, "TimeoutError"
    except Exception as e:
        return False, str(e)
    finally:
        try:
            os.unlink(path)
        except Exception:
            pass


def run_bcb_benchmark(eng: ForkMindEngine, harness: ForkMindHarness) -> dict:
    tasks = json.load(open(BCB_PATH))
    print(f"\n================ [BENCH 2/2] BigCodeBench-Hard ({len(tasks)} tasks) ================", flush=True)

    # Arm A: Glimmer 1.5 v4 Standalone (1-pass Think=OFF)
    t0 = time.perf_counter()
    base_hits = 0
    base_details = []
    for idx, row in enumerate(tasks):
        prompt = row["instruct_prompt"]
        snap = harness._prefill_task("coding", prompt, enable_thinking=False)
        r = eng.decode_from_snapshot(snap, max_tokens=768, temperature=0.0)
        code = extract_python_code(r.text)
        ok, err = eval_bcb_code(code, row["test"])
        base_hits += int(ok)
        base_details.append({"task_id": row["task_id"], "ok": ok, "err": err[:80]})
        print(f"  [Base {idx+1:2d}/20 {row['task_id']}] {'PASS' if ok else 'FAIL'} ({err[:50]})", flush=True)
    base_sec = time.perf_counter() - t0
    print(f"==> BigCodeBench-Hard Base (Standalone 1-pass): {base_hits}/{len(tasks)} ({base_hits/len(tasks)*100:.1f}%) | {base_sec:.1f}s\n", flush=True)

    # Arm B: ForkMind (KV Cartridge + Entropy Auto Gear-Shift + Self-Verify + KV-Rollback — ZERO hidden test access!)
    t1 = time.perf_counter()
    fm_hits = 0
    fm_details = []
    for idx, row in enumerate(tasks):
        prompt = row["instruct_prompt"]
        tr = harness.solve_coding(prompt, max_tokens=768, is_bugfix=False)
        code = extract_python_code(tr.answer)
        ok, err = eval_bcb_code(code, row["test"])
        fm_hits += int(ok)
        fm_details.append({"task_id": row["task_id"], "ok": ok, "gear": tr.gear_shifted, "rb": tr.rollbacks, "notes": tr.notes, "err": err[:80]})
        print(f"  [ForkMind {idx+1:2d}/20 {row['task_id']}] gear={str(tr.gear_shifted):5s} rb={tr.rollbacks} | {'PASS' if ok else 'FAIL'} ({err[:45]})", flush=True)
    fm_sec = time.perf_counter() - t1
    print(f"==> BigCodeBench-Hard ForkMind: {fm_hits}/{len(tasks)} ({fm_hits/len(tasks)*100:.1f}%) | {fm_sec:.1f}s\n", flush=True)

    return {
        "base_hits": base_hits, "base_sec": round(base_sec, 1),
        "forkmind_hits": fm_hits, "forkmind_sec": round(fm_sec, 1),
        "n": len(tasks),
        "base_details": base_details, "forkmind_details": fm_details,
    }


def main() -> None:
    t0 = time.perf_counter()
    eng = ForkMindEngine()
    harness = ForkMindHarness(eng)
    print(f"ForkMind v0.2 loaded in {eng.load_sec:.2f}s | Cartridges: {list(eng.cartridges.keys())}", flush=True)

    arc_res = run_arc_benchmark(eng, harness)
    bcb_res = run_bcb_benchmark(eng, harness)

    summary = {
        "arc_agi_20": arc_res,
        "bigcodebench_hard_20": bcb_res,
        "engine_stats": eng.stats,
        "total_sec": round(time.perf_counter() - t0, 1),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n================ FORKMIND v0.2 FINAL SUMMARY ================")
    print(f"  ARC-AGI (20):           Base {arc_res['base_hits']}/20 ({arc_res['base_hits']*5}%) -> ForkMind {arc_res['forkmind_hits']}/20 ({arc_res['forkmind_hits']*5}%)")
    print(f"  BigCodeBench-Hard (20): Base {bcb_res['base_hits']}/20 ({bcb_res['base_hits']*5}%) -> ForkMind {bcb_res['forkmind_hits']}/20 ({bcb_res['forkmind_hits']*5}%)")
    print(f"  Engine Stats: {json.dumps(eng.stats)}")
    print(f"  Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
