#!/usr/bin/env python3
"""ForkMind v1.8 Benchmark: Role-Swapping (Qwen4×2 / Neutrino-2×2) &
Heterogeneous 3-Model Verified Council (Glimmer + Qwen4-35B + Neutrino-2)
on BigCodeBench-Hard (20) and ARC-AGI-1 Public Eval (20).
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_arc_bcb_council_vs_cloud import (
    ARC_PATH,
    BCB_PATH,
    eval_arc_program,
    eval_bcb_code,
    extract_python_code,
    format_arc_prompt,
)

FORKMIND_URL = "http://127.0.0.1:18940/v1/chat/completions"
QWEN4_URL = "http://127.0.0.1:18941/v1"
QWEN4_ID = "mlx-community/Qwen4-35B-A3B-4bit-text"
NEUTRINO_URL = "http://127.0.0.1:18942/v1"
NEUTRINO_ID = "neutrino-2"


def call_council(
    prompt: str,
    n_branches: int,
    peers: list[dict],
    judge_url: str,
    judge_model: str,
    verify_code: bool = True,
    verify_script: str | None = None,
    max_tokens: int = 1536,
) -> tuple[float, str, dict]:
    payload = {
        "model": "forkmind-council",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "n_branches": n_branches,
        "peers": peers,
        "judge_url": judge_url,
        "judge_model": judge_model,
        "verify_code": verify_code,
    }
    if verify_script:
        payload["verify_script"] = verify_script
    req = urllib.request.Request(
        FORKMIND_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    txt = data["choices"][0]["message"]["content"] or ""
    meta = data.get("forkmind", {})
    return dt, txt, meta


def make_arc_train_verify_script(task: dict) -> str:
    """Zero-leak verifier script that ONLY checks the public training pairs."""
    return (
        "\nimport copy, sys\n"
        f"_TRAIN = {json.dumps(task['train'])}\n"
        "for _i, _p in enumerate(_TRAIN):\n"
        "    _out = transform(copy.deepcopy(_p['input']))\n"
        "    if _out != _p['output']:\n"
        "        print(f'train {_i} mismatch')\n"
        "        sys.exit(1)\n"
        "print('ALL_TRAIN_PASS')\n"
    )


def run_config(name: str, cfg: dict, arc_tasks: list[dict], bcb_tasks: list[dict]) -> dict:
    print(f"\n================ {name} ================", flush=True)

    # 1. BigCodeBench-Hard (20)
    bcb_hits = 0
    bcb_dts = []
    bcb_passed = []
    for idx, row in enumerate(bcb_tasks):
        prompt = (
            row["instruct_prompt"]
            + "\n\nReturn ONLY a single self-contained ```python ... ``` code block implementing the requested function with all required imports."
        )
        try:
            dt, txt, meta = call_council(
                prompt,
                n_branches=cfg["n_branches"],
                peers=cfg["peers"],
                judge_url=cfg["judge_url"],
                judge_model=cfg["judge_model"],
                verify_code=True,
                max_tokens=1536,
            )
            ok, err = eval_bcb_code(extract_python_code(txt), row["test"])
        except Exception as e:
            dt, ok, err, meta = 0.0, False, str(e), {}
        bcb_hits += int(ok)
        bcb_dts.append(dt)
        if ok:
            bcb_passed.append(row["task_id"])
        print(f"  [BCB {idx+1:2d}/20 {row['task_id']:17s}] {dt:5.2f}s | {'PASS' if ok else 'FAIL'} ({err[:42]})", flush=True)
    bcb_avg = round(sum(bcb_dts) / len(bcb_dts), 2)
    print(f"-> {name} BigCodeBench-Hard: {bcb_hits}/20 ({bcb_hits*5}%) | avg={bcb_avg}s | passed={bcb_passed}", flush=True)

    # 2. ARC-AGI-1 (20) with zero-leak public train-grid verifier!
    arc_hits = 0
    arc_fast = 0
    arc_dts = []
    arc_passed = []
    for idx, task in enumerate(arc_tasks):
        prompt = format_arc_prompt(task)
        vscript = make_arc_train_verify_script(task) if cfg.get("use_arc_verify") else None
        try:
            dt, txt, meta = call_council(
                prompt,
                n_branches=cfg["n_branches"],
                peers=cfg["peers"],
                judge_url=cfg["judge_url"],
                judge_model=cfg["judge_model"],
                verify_code=True,
                verify_script=vscript,
                max_tokens=1536,
            )
            ex, ntr, pix, pred, err = eval_arc_program(extract_python_code(txt), task)
            ok = pred == task["test"][0]["output"]
            fp = bool(meta.get("verified_fastpath"))
        except Exception as e:
            dt, ex, ntr, pix, ok, fp = 0.0, 0, len(task["train"]), 0.0, False, False
        arc_hits += int(ok)
        arc_fast += int(fp)
        arc_dts.append(dt)
        if ok:
            arc_passed.append(task["id"])
        tag = f" [FASTPATH:{meta.get('winner_role')}]" if fp else ""
        print(f"  [ARC {idx+1:2d}/20 {task['id']}] {dt:5.2f}s | train={ex}/{ntr} (pix={pix:.2f}) | TEST={'PASS' if ok else 'FAIL'}{tag}", flush=True)
    arc_avg = round(sum(arc_dts) / len(arc_dts), 2)
    print(f"-> {name} ARC-AGI-1: {arc_hits}/20 ({arc_hits*5}%) | fastpath={arc_fast}/20 | avg={arc_avg}s | passed={arc_passed}", flush=True)

    return {
        "name": name,
        "bcb_hits": bcb_hits,
        "bcb_avg_sec": bcb_avg,
        "bcb_passed": bcb_passed,
        "arc_hits": arc_hits,
        "arc_fastpath": arc_fast,
        "arc_avg_sec": arc_avg,
        "arc_passed": arc_passed,
    }


def main() -> None:
    arc_tasks = json.loads(ARC_PATH.read_text(encoding="utf-8"))
    bcb_tasks = json.loads(BCB_PATH.read_text(encoding="utf-8"))

    configs = [
        (
            "Swap-B: Qwen4-35B×2 -> Neutrino-2 Judge",
            {
                "n_branches": 0,
                "peers": [
                    {"url": QWEN4_URL, "model": QWEN4_ID, "name": "qwen4_t0", "temperature": 0.0, "reasoning_effort": "low"},
                    {"url": QWEN4_URL, "model": QWEN4_ID, "name": "qwen4_t35", "temperature": 0.35, "reasoning_effort": "low", "hint": "Double-check every edge case, import, and return type."},
                ],
                "judge_url": NEUTRINO_URL,
                "judge_model": NEUTRINO_ID,
                "use_arc_verify": True,
            },
        ),
        (
            "Swap-C: Neutrino-2×2 -> Qwen4-35B Judge",
            {
                "n_branches": 0,
                "peers": [
                    {"url": NEUTRINO_URL, "model": NEUTRINO_ID, "name": "neutrino_t0", "temperature": 0.0},
                    {"url": NEUTRINO_URL, "model": NEUTRINO_ID, "name": "neutrino_t35", "temperature": 0.35, "hint": "Double-check every edge case, import, and return type."},
                ],
                "judge_url": QWEN4_URL,
                "judge_model": QWEN4_ID,
                "use_arc_verify": True,
            },
        ),
        (
            "Heterogeneous 3-Model Verified (Glimmer + Qwen4 + Neutrino-2)",
            {
                "n_branches": 1,
                "peers": [
                    {"url": QWEN4_URL, "model": QWEN4_ID, "name": "qwen4", "temperature": 0.0, "reasoning_effort": "low"},
                    {"url": NEUTRINO_URL, "model": NEUTRINO_ID, "name": "neutrino2", "temperature": 0.0},
                ],
                "judge_url": NEUTRINO_URL,
                "judge_model": NEUTRINO_ID,
                "use_arc_verify": True,
            },
        ),
    ]

    results = []
    out_path = Path("/Users/tak633b/.gemini/antigravity-cli/brain/6acb5a45-dadd-4707-9afe-9776dcab4422/scratch/hetero_council_results.json")
    for name, cfg in configs:
        r = run_config(name, cfg, arc_tasks, bcb_tasks)
        results.append(r)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n================ HETEROGENEOUS COUNCIL & ROLE-SWAP SUMMARY ================", flush=True)
    for r in results:
        print(
            f"  {r['name']:58s} | BCB {r['bcb_hits']:2d}/20 ({r['bcb_avg_sec']:5.2f}s) | ARC {r['arc_hits']:2d}/20 (fast={r['arc_fastpath']:2d}, {r['arc_avg_sec']:5.2f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
