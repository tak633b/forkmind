#!/usr/bin/env python3
"""Head-to-Head Benchmark on Two Non-Saturated Hard Benchmarks:
  1. ARC-AGI-1 Public Eval (20 tasks, Python program synthesis verified on hidden test grid)
  2. BigCodeBench-Hard (20 tasks, official unittest execution)

Compares:
  - Local: ForkMind Council (N=2 + Neutrino-2 4.84 GB) & (N=2 + Qwen4-35B)
  - Cloud: GLM-5.3-Flash (Go), DeepSeek-V4.1-Flash (Free), Gemini-3-Flash (AI Pro CLI)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bcb_grading import eval_bcb_code  # noqa: E402,F401  (re-exported for the other benchmark scripts)
from bcb_relaxed import eval_relaxed  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ARC_PATH = ROOT / "benchmarks" / "arc_eval_20.json"
BCB_PATH = ROOT / "benchmarks" / "bcb_hard_20.json"


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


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


def call_forkmind_council(
    prompt: str,
    judge_url: str,
    judge_model: str,
    n_branches: int = 2,
    max_tokens: int = 1024,
    base_url: str = "http://127.0.0.1:18940",
) -> tuple[float, str]:
    payload = {
        "model": "forkmind-council",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "n_branches": n_branches,
        "judge_url": judge_url,
        "judge_model": judge_model,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    text = data["choices"][0]["message"]["content"] or ""
    return dt, text


def call_judge_direct(
    prompt: str,
    judge_url: str,
    judge_model: str,
    max_tokens: int = 1024,
) -> tuple[float, str]:
    payload = {
        "model": judge_model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        f"{judge_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    text = data["choices"][0]["message"]["content"] or ""
    return dt, text


def call_opencode(model: str, prompt: str, timeout: int = 120) -> tuple[float, str]:
    t0 = time.perf_counter()
    p = subprocess.run(
        ["opencode", "run", "-m", model, prompt],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    dt = time.perf_counter() - t0
    out = re.sub(r"\x1b\[[0-9;]*m", "", (p.stdout or "")).strip()
    if not out and p.stderr:
        out = "ERR:" + p.stderr.strip()[:80]
    return dt, out


def call_gemini_cli(prompt: str, timeout: int = 120) -> tuple[float, str]:
    t0 = time.perf_counter()
    p = subprocess.run(
        ["gemini", "-p", prompt, "--output-format", "json"],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    dt = time.perf_counter() - t0
    raw = (p.stdout or "").strip()
    try:
        data = json.loads(raw)
        out = data.get("response", raw)
    except Exception:
        out = raw or ("ERR:" + (p.stderr or "").strip()[:80])
    return dt, out


def run_arc_arm(label: str, fn, tasks: list[dict], repair_fn=None) -> dict:
    print(f"\n=== [ARC-AGI-1 / 20] {label} ===", flush=True)
    hits_1shot = 0
    hits_repair = 0
    train_1shot = 0
    dts_1shot = []
    dts_repair = []
    for idx, task in enumerate(tasks):
        prompt = format_arc_prompt(task)
        try:
            dt, text = fn(prompt)
            code = extract_python_code(text)
            ex, ntr, pix, pred, err = eval_arc_program(code, task)
        except Exception as e:
            dt, code, ex, ntr, pix, pred, err = 0.0, "", 0, len(task["train"]), 0.0, None, str(e)
        ok1 = pred == task["test"][0]["output"]
        hits_1shot += int(ok1)
        train_1shot += int(ex == ntr)
        dts_1shot.append(dt)

        ok2 = ok1
        dt2 = dt
        repaired_tag = ""
        if repair_fn is not None and ex < ntr:
            fb_prompt = (
                prompt
                + f"\n\nPrevious attempt failed training grids ({ex}/{ntr} exact, pixel acc {pix:.2f}):\n"
                + f"Error/diff: {err}\n"
                + f"Previous code:\n```python\n{code[:1200]}\n```\n"
                + "Fix the general visual rule and return ONLY the corrected ```python ... ``` block with `def transform(grid)`."
            )
            try:
                rdt, rtext = repair_fn(fb_prompt)
                rcode = extract_python_code(rtext)
                rex, rntr, rpix, rpred, rerr = eval_arc_program(rcode, task)
                dt2 += rdt
                if (rex, rpix) >= (ex, pix):
                    ok2 = rpred == task["test"][0]["output"]
                    repaired_tag = f" -> repair train={rex}/{rntr} {'PASS' if ok2 else 'FAIL'}"
                else:
                    repaired_tag = f" -> repair worse ({rex}/{rntr})"
            except Exception as e:
                repaired_tag = f" -> repair ERR:{str(e)[:30]}"
        hits_repair += int(ok2)
        dts_repair.append(dt2)
        print(
            f"  [{idx+1:2d}/20 {task['id']}] {dt:5.2f}s | train={ex}/{ntr} (pix={pix:.2f}) | TEST={'PASS' if ok1 else 'FAIL'}{repaired_tag}",
            flush=True,
        )

    res = {
        "arm": label,
        "arc_1shot": hits_1shot,
        "arc_train_full": train_1shot,
        "arc_avg_sec": round(sum(dts_1shot) / len(dts_1shot), 2),
        "arc_max_sec": round(max(dts_1shot), 2),
    }
    if repair_fn is not None:
        res["arc_with_repair"] = hits_repair
        res["arc_repair_avg_sec"] = round(sum(dts_repair) / len(dts_repair), 2)
        print(
            f"-> {label} ARC-AGI: 1-shot {hits_1shot}/20 ({hits_1shot*5}%) @ {res['arc_avg_sec']}s | +1-step Verify-Repair {hits_repair}/20 ({hits_repair*5}%) @ {res['arc_repair_avg_sec']}s",
            flush=True,
        )
    else:
        print(
            f"-> {label} ARC-AGI: 1-shot {hits_1shot}/20 ({hits_1shot*5}%) | avg={res['arc_avg_sec']}s | max={res['arc_max_sec']}s",
            flush=True,
        )
    return res


def run_bcb_arm(label: str, fn, tasks: list[dict], relaxed: bool = False) -> dict:
    """`bcb_hits` is always the official score; `relaxed` adds the separate `bcb_relaxed_hits`."""
    print(f"\n=== [BigCodeBench-Hard / 20] {label} ===", flush=True)
    hits = 0
    relaxed_hits = 0
    dts = []
    for idx, row in enumerate(tasks):
        note = ""
        prompt = (
            row["instruct_prompt"]
            + "\n\nReturn ONLY a single self-contained ```python ... ``` code block implementing the requested function with all required imports."
        )
        try:
            dt, text = fn(prompt)
            code = extract_python_code(text)
            ok, err = eval_bcb_code(code, row["test"])
            if relaxed:
                relaxed_ok, _ = eval_relaxed(row["task_id"], code, row["test"], (ok, err))
                relaxed_hits += int(relaxed_ok)
                note = f" | relaxed: {'PASS' if relaxed_ok else 'FAIL'}"
        except Exception as e:
            dt, ok, err = 0.0, False, str(e)
        hits += int(ok)
        dts.append(dt)
        print(
            f"  [{idx+1:2d}/20 {row['task_id']:17s}] {dt:5.2f}s | {'PASS' if ok else 'FAIL'} ({err[:45]}){note}",
            flush=True,
        )
    res = {
        "arm": label,
        "bcb_hits": hits,
        "bcb_avg_sec": round(sum(dts) / len(dts), 2),
        "bcb_max_sec": round(max(dts), 2),
    }
    print(
        f"-> {label} BigCodeBench-Hard: {hits}/20 ({hits*5}%) | avg={res['bcb_avg_sec']}s | max={res['bcb_max_sec']}s",
        flush=True,
    )
    if relaxed:
        res["bcb_relaxed_hits"] = relaxed_hits
        print(f"   relaxed grading (reference only, see docs/bcb-relaxed-grading.md): {relaxed_hits}/20", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["local", "cloud", "all"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--relaxed", action="store_true", help="Add a separate relaxed BigCodeBench column, for reference only")
    args = ap.parse_args()

    arc_tasks = json.loads(ARC_PATH.read_text(encoding="utf-8"))
    bcb_tasks = json.loads(BCB_PATH.read_text(encoding="utf-8"))

    arms = []
    if args.mode in ("local", "all"):
        arms.append((
            "ForkMind Council (N=2 + Neutrino-2 4.84GB)",
            lambda q: call_forkmind_council(q, "http://127.0.0.1:18942/v1", "neutrino-2", n_branches=2, max_tokens=1024),
            lambda q: call_judge_direct(q, "http://127.0.0.1:18942/v1", "neutrino-2", max_tokens=1024),
        ))
        arms.append((
            "ForkMind Council (N=2 + Qwen4-35B)",
            lambda q: call_forkmind_council(q, "http://127.0.0.1:18941/v1", "mlx-community/Qwen4-35B-A3B-4bit-text", n_branches=2, max_tokens=1024),
            lambda q: call_judge_direct(q, "http://127.0.0.1:18941/v1", "mlx-community/Qwen4-35B-A3B-4bit-text", max_tokens=1024),
        ))
    if args.mode in ("cloud", "all"):
        arms.append((
            "GLM-5.3-Flash (Go)",
            lambda q: call_opencode("opencode-go/glm-5.3-flash", q),
            None,
        ))
        arms.append((
            "DeepSeek-V4.1-Flash (Free)",
            lambda q: call_opencode("opencode/deepseek-v4.1-flash-free", q),
            None,
        ))
        arms.append((
            "Gemini-3-Flash (AI Pro CLI)",
            lambda q: call_gemini_cli(q),
            None,
        ))

    summary = []
    for label, fn, repair_fn in arms:
        arc_r = run_arc_arm(label, fn, arc_tasks, repair_fn=repair_fn)
        bcb_r = run_bcb_arm(label, fn, bcb_tasks, relaxed=args.relaxed)
        merged = {**arc_r, **bcb_r}
        summary.append(merged)
        Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n================ FINAL ARC-AGI + BIGCODEBENCH-HARD SUMMARY ================", flush=True)
    for r in summary:
        rep = f" (+repair {r['arc_with_repair']}/20)" if "arc_with_repair" in r else ""
        print(
            f"  {r['arm']:42s} | ARC {r['arc_1shot']:2d}/20{rep:16s} ({r['arc_avg_sec']:5.2f}s) | BCB {r['bcb_hits']:2d}/20 ({r['bcb_avg_sec']:5.2f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
