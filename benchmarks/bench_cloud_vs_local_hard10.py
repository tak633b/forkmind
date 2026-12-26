#!/usr/bin/env python3
"""Head-to-Head HARD_10 Benchmark: Cheap/Free Large Cloud Models (OpenCode / Gemini CLI)
vs Local ForkMind Council (N=2 + Neutrino-2 4.84GB = 10/10 @ 4.07s, N=2 + Qwen4-35B = 10/10 @ 2.42s).
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_council_scaling import HARD_10, grade

OPENCODE_MODELS = [
    ("DeepSeek-V4.1-Flash (Free)", "opencode/deepseek-v4.1-flash-free"),
    ("MiMo-V2.6-Flash (Free)", "opencode/mimo-v2.6-flash-free"),
    ("Nemotron-3.5-Super-VL (Free)", "opencode/nemotron-3.5-super-vl-free"),
    ("Hunyuan-4-Flash (Free)", "opencode/hy4-flash-free"),
    ("GLM-5.3-Flash (Go)", "opencode-go/glm-5.3-flash"),
    ("Kimi-K3.2-Flash (Go)", "opencode-go/kimi-k3.2-flash"),
    ("Gemini-4-Argon (Go)", "opencode-go/gemini-4-argon"),
]


def run_opencode(model: str, prompt: str, timeout: int = 120) -> tuple[float, str]:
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


def run_gemini_cli(prompt: str, model: str | None = None, timeout: int = 120) -> tuple[float, str]:
    cmd = ["gemini"]
    if model:
        cmd += ["-m", model]
    cmd += ["-p", prompt, "--output-format", "json"]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    dt = time.perf_counter() - t0
    raw = (p.stdout or "").strip()
    try:
        data = json.loads(raw)
        out = data.get("response", raw)
    except Exception:
        out = raw or ("ERR:" + (p.stderr or "").strip()[:80])
    return dt, out


def main():
    ap = argparse.ArgumentParser(description="Benchmark cloud models vs local ForkMind Council on HARD_10")
    ap.add_argument("--include-gemini-cli", action="store_true", help="Also evaluate Gemini CLI default model")
    ap.add_argument("--out", default="", help="Optional JSON path to save results")
    args = ap.parse_args()

    runners = [(label, mid, lambda q, m=mid: run_opencode(m, q)) for label, mid in OPENCODE_MODELS]
    if args.include_gemini_cli:
        runners.append(("Gemini-3-Flash (CLI)", "gemini-cli-default", lambda q: run_gemini_cli(q)))

    results = []
    for label, mid, fn in runners:
        ok_m = ok_c = 0
        dts = []
        print(f"\n=== Cloud: {label} ({mid}) ===", flush=True)
        for tid, cat, q, kind, exp in HARD_10:
            try:
                dt, ans = fn(q)
                ok = grade(kind, exp, ans)
            except Exception as e:
                dt, ans, ok = 0.0, f"ERR:{e}", False
            if cat == "math":
                ok_m += int(ok)
            else:
                ok_c += int(ok)
            dts.append(dt)
            print(f"  [{tid}/{cat}] {'PASS' if ok else 'FAIL'} | {dt:5.2f}s | {ans.replace(chr(10), ' ')[:50]}", flush=True)
        tot = ok_m + ok_c
        avg = sum(dts) / len(dts)
        peak = max(dts)
        print(f"-> {label}: {tot}/10 (math={ok_m}/5, code={ok_c}/5) | avg={avg:.2f}s | max={peak:.2f}s", flush=True)
        results.append({
            "model": label, "id": mid, "score": tot, "math": ok_m, "code": ok_c,
            "avg_sec": round(avg, 2), "max_sec": round(peak, 2),
        })

    print("\n================ CLOUD vs LOCAL LEADERBOARD (HARD_10) ================", flush=True)
    for r in results:
        print(f"  {r['model']:30s} | {r['score']:2d}/10 (math {r['math']}/5, code {r['code']}/5) | avg={r['avg_sec']:5.2f}s | max={r['max_sec']:5.2f}s", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
