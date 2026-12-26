#!/usr/bin/env python3
"""Assumption-Free Combinatorial Matrix across 4 Local Models
(Glimmer 1.5-30B, Qwen4-35B Auto-Effort, Neutrino-2 4.84GB, SmolSwarm-9B 5.68GB)
on BigCodeBench-Hard (20 tasks).
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_arc_bcb_council_vs_cloud import BCB_PATH, eval_bcb_code, extract_python_code  # noqa: E402
from bench_heterogeneous_council import (  # noqa: E402
    FORKMIND_URL,
    NEUTRINO_ID,
    NEUTRINO_URL,
    QWEN4_ID,
    QWEN4_URL,
    call_council,
)

SWARM_URL = "http://127.0.0.1:18943/v1"
SWARM_ID = "smolswarm-9b"

MATRIX = [
    (
        "M1: Qwen4×2 (auto) -> SmolSwarm-9B Judge",
        {
            "n_branches": 0,
            "peers": [
                {"url": QWEN4_URL, "model": QWEN4_ID, "name": "qwen4_0", "temperature": 0.0, "reasoning_effort": "auto", "think_budget": 2560},
                {"url": QWEN4_URL, "model": QWEN4_ID, "name": "qwen4_35", "temperature": 0.35, "reasoning_effort": "auto", "think_budget": 2560, "hint": "Double-check edge cases, imports, and return types."},
            ],
            "judge_url": SWARM_URL,
            "judge_model": SWARM_ID,
        },
    ),
    (
        "M2: Glimmer×2 -> SmolSwarm-9B Judge",
        {
            "n_branches": 2,
            "peers": [],
            "judge_url": SWARM_URL,
            "judge_model": SWARM_ID,
        },
    ),
    (
        "M3: SmolSwarm-9B×2 -> Qwen4-35B Judge",
        {
            "n_branches": 0,
            "peers": [
                {"url": SWARM_URL, "model": SWARM_ID, "name": "swarm_0", "temperature": 0.0},
                {"url": SWARM_URL, "model": SWARM_ID, "name": "swarm_6", "temperature": 0.6, "hint": "Double-check edge cases, imports, and return types."},
            ],
            "judge_url": QWEN4_URL,
            "judge_model": QWEN4_ID,
        },
    ),
    (
        "M4: SmolSwarm-9B×2 -> Neutrino-2 Judge (10.5GB total)",
        {
            "n_branches": 0,
            "peers": [
                {"url": SWARM_URL, "model": SWARM_ID, "name": "swarm_0", "temperature": 0.0},
                {"url": SWARM_URL, "model": SWARM_ID, "name": "swarm_6", "temperature": 0.6, "hint": "Double-check edge cases, imports, and return types."},
            ],
            "judge_url": NEUTRINO_URL,
            "judge_model": NEUTRINO_ID,
        },
    ),
    (
        "M5: (Qwen4 + Neutrino-2) -> SmolSwarm-9B Judge",
        {
            "n_branches": 0,
            "peers": [
                {"url": QWEN4_URL, "model": QWEN4_ID, "name": "qwen4", "temperature": 0.0, "reasoning_effort": "auto", "think_budget": 2560},
                {"url": NEUTRINO_URL, "model": NEUTRINO_ID, "name": "neutrino2", "temperature": 0.0},
            ],
            "judge_url": SWARM_URL,
            "judge_model": SWARM_ID,
        },
    ),
    (
        "M6: (Qwen4 + SmolSwarm-9B) -> Neutrino-2 Judge",
        {
            "n_branches": 0,
            "peers": [
                {"url": QWEN4_URL, "model": QWEN4_ID, "name": "qwen4", "temperature": 0.0, "reasoning_effort": "auto", "think_budget": 2560},
                {"url": SWARM_URL, "model": SWARM_ID, "name": "smolswarm", "temperature": 0.0},
            ],
            "judge_url": NEUTRINO_URL,
            "judge_model": NEUTRINO_ID,
        },
    ),
]


def main() -> None:
    bcb_tasks = json.loads(BCB_PATH.read_text(encoding="utf-8"))
    out_path = Path("/Users/tak633b/.gemini/antigravity-cli/brain/6acb5a45-dadd-4707-9afe-9776dcab4422/scratch/combinatorial_matrix_bcb.json")
    results = []

    for name, cfg in MATRIX:
        print(f"\n================ {name} ================", flush=True)
        hits = 0
        dts = []
        passed = []
        for idx, row in enumerate(bcb_tasks):
            prompt = (
                row["instruct_prompt"]
                + "\n\nReturn ONLY a single self-contained ```python ... ``` code block implementing the requested function with all required imports."
            )
            try:
                dt, txt, _ = call_council(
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
                dt, ok, err = 0.0, False, str(e)
            hits += int(ok)
            dts.append(dt)
            if ok:
                passed.append(row["task_id"])
            print(f"  [BCB {idx+1:2d}/20 {row['task_id']:17s}] {dt:5.2f}s | {'PASS' if ok else 'FAIL'} ({err[:40]})", flush=True)
        avg = round(sum(dts) / len(dts), 2)
        print(f"-> {name}: {hits}/20 ({hits*5}%) | avg={avg}s | passed={passed}", flush=True)
        results.append({"name": name, "hits": hits, "avg_sec": avg, "passed": passed})
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n================ COMBINATORIAL MATRIX SUMMARY (BigCodeBench-Hard / 20) ================", flush=True)
    for r in sorted(results, key=lambda x: (-x["hits"], x["avg_sec"])):
        print(f"  {r['name']:54s} | {r['hits']:2d}/20 ({r['hits']*5:2d}%) | avg={r['avg_sec']:5.2f}s | {r['passed']}", flush=True)


if __name__ == "__main__":
    main()
