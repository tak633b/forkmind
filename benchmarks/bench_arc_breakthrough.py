#!/usr/bin/env python3
"""ForkMind v2.1 ARC-AGI-1 Breakthrough Solver Benchmark (20 Public Eval Tasks, 100% Zero-Leak):
  Stage 0: Deterministic 2D Object/Diff Perception + Local Vision PNG Grid Caption (~4.6s)
  Stage 1: 4-Model Parallel Program Synthesis (Glimmer + Qwen4(auto) + Neutrino-2 + SmolSwarm-9B)
  Stage 2-3: Evolutionary Execution-Guided Refinement (Top-2 Elites + Exact Train-Grid Diffs)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

from arc_perception import analyze_arc_task_2d, render_arc_task_data_url  # noqa: E402
from bench_arc_bcb_council_vs_cloud import (  # noqa: E402
    ARC_PATH,
    eval_arc_program,
    extract_python_code,
    format_arc_prompt,
)
from rescue import PeerOracleClient  # noqa: E402

FORKMIND_URL = "http://127.0.0.1:18940/v1"
QWEN4_URL = "http://127.0.0.1:18941/v1"
QWEN4_ID = "mlx-community/Qwen4-35B-A3B-4bit-text"
NEUTRINO_URL = "http://127.0.0.1:18942/v1"
NEUTRINO_ID = "neutrino-2"
SWARM_URL = "http://127.0.0.1:18943/v1"
SWARM_ID = "smolswarm-9b"


def get_vision_caption(task: dict) -> str:
    """Ask local ForkMind Vision (mlx_vlm) to describe the visual transformation from rendered PNG."""
    try:
        durl = render_arc_task_data_url(task, cell_px=18)
        payload = {
            "model": "muse-glimmer-1.5-30b",
            "max_tokens": 180,
            "temperature": 0.0,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": durl}},
                    {
                        "type": "text",
                        "text": (
                            "This image shows ARC-AGI puzzle training pairs (Input => Output). "
                            "Describe the EXACT geometric visual transformation rule in 3 short bullet points "
                            "(shapes, movement, stacking, overlap, symmetry, tiling, or color mapping)."
                        ),
                    },
                ],
            }],
        }
        req = urllib.request.Request(
            f"{FORKMIND_URL}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=45) as r:
            d = json.loads(r.read().decode("utf-8"))
        return (d["choices"][0]["message"].get("content") or "").strip()
    except Exception:
        return ""


def _call_worker_with_msgs(spec: tuple, task: dict) -> dict:
    name, url, mid, temp, effort, budget, max_toks, messages = spec
    client = PeerOracleClient(url, model_id=mid, timeout_sec=95.0)
    ans = client.query(
        messages,
        max_tokens=max_toks,
        temperature=temp,
        reasoning_effort=effort,
        think_budget=budget,
    ) or ""
    code = extract_python_code(ans)
    ex, ntr, pix, pred, err = eval_arc_program(code, task)
    return {
        "name": name,
        "code": code,
        "exact": ex,
        "n_train": ntr,
        "pix": pix,
        "pred": pred,
        "err": err,
    }


def solve_arc_task(task: dict, max_rounds: int = 3) -> dict:
    t0 = time.perf_counter()
    raw_prompt = format_arc_prompt(task)
    perc_2d = analyze_arc_task_2d(task)
    vis_cap = get_vision_caption(task)

    raw_msgs = [
        {"role": "system", "content": "You are an ARC-AGI grandmaster program synthesizer. Derive the exact general 2D transformation rule and write bug-free Python `def transform(grid)`."},
        {"role": "user", "content": raw_prompt},
    ]

    enriched_prompt = (
        raw_prompt
        + "\n\n" + perc_2d
        + (f"\n\n=== Vision Visual Hypothesis ===\n{vis_cap}" if vis_cap else "")
        + "\n\nUse BOTH the exact grids and the 2D object/diff summary above to derive the EXACT general rule. "
        + "Return ONLY a clean, self-contained ```python ... ``` block implementing `def transform(grid: list[list[int]]) -> list[list[int]]:`."
    )
    vis_msgs = [
        {"role": "system", "content": "You are an ARC-AGI grandmaster program synthesizer. Derive the exact general 2D transformation rule and write bug-free Python `def transform(grid)`."},
        {"role": "user", "content": enriched_prompt},
    ]

    # Dual-View Round 1: half clean raw-grid branches + half Vision+2D perception branches!
    r1_specs = [
        ("raw_glimmer", FORKMIND_URL, "forkmind-fast", 0.0, "none", 1024, 1024, raw_msgs),
        ("raw_qwen4", QWEN4_URL, QWEN4_ID, 0.0, "auto", 3072, 1280, raw_msgs),
        ("raw_neutrino2", NEUTRINO_URL, NEUTRINO_ID, 0.0, "low", 2560, 2048, raw_msgs),
        ("raw_smolswarm", SWARM_URL, SWARM_ID, 0.5, "none", 1024, 1280, raw_msgs),
        ("vis_qwen4", QWEN4_URL, QWEN4_ID, 0.35, "auto", 3072, 1280, vis_msgs),
        ("vis_neutrino2", NEUTRINO_URL, NEUTRINO_ID, 0.0, "low", 2560, 1536, vis_msgs),
        ("vis_smolswarm0", SWARM_URL, SWARM_ID, 0.0, "none", 1024, 1280, vis_msgs),
        ("vis_smolswarm6", SWARM_URL, SWARM_ID, 0.6, "none", 1024, 1280, vis_msgs),
    ]

    all_cands: list[dict] = []
    best: dict | None = None
    solved_round = 0

    for rnd in range(1, max_rounds + 1):
        if rnd == 1:
            specs = r1_specs
        else:
            # Evolutionary Elitism: show Top-2 best parents + exact failing train-grid diffs!
            elites = sorted(all_cands, key=lambda c: (c["exact"], c["pix"]), reverse=True)[:2]
            elite_txt = "\n\n".join(
                f"--- Best Attempt #{i+1} ({c['name']}: train={c['exact']}/{c['n_train']}, pix={c['pix']:.2f}, err={c['err']}) ---\n```python\n{c['code'][:1200]}\n```"
                for i, c in enumerate(elites) if c["code"]
            )
            r2_msgs = [
                {
                    "role": "system",
                    "content": (
                        "You are an ARC-AGI grandmaster debugging failed hypotheses on a Shared Blackboard. "
                        "Inspect the exact training-grid failure diffs below. If an attempt is close (high pixel accuracy), fix its exact bug/offset/condition; "
                        "if it is far off, propose a completely new geometric/object rule. Return ONLY ```python ... ``` with `def transform(grid)`."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"{enriched_prompt}\n\n=== Round {rnd-1} Best Attempts & Exact Failure Diffs ===\n{elite_txt}\n\n"
                        "Write the corrected `def transform(grid)` that passes 100% of ALL training pairs:"
                    ),
                },
            ]
            specs = [
                ("r2_qwen4_0", QWEN4_URL, QWEN4_ID, 0.0, "auto", 3072, 1280, r2_msgs),
                ("r2_qwen4_4", QWEN4_URL, QWEN4_ID, 0.4, "auto", 3072, 1280, r2_msgs),
                ("r2_neutrino2", NEUTRINO_URL, NEUTRINO_ID, 0.0, "low", 2560, 1536, r2_msgs),
                ("r2_smolswarm_3", SWARM_URL, SWARM_ID, 0.3, "none", 1024, 1280, r2_msgs),
                ("r2_smolswarm_8", SWARM_URL, SWARM_ID, 0.8, "none", 1024, 1280, r2_msgs),
            ]

        with ThreadPoolExecutor(max_workers=len(specs)) as pool:
            batch = list(pool.map(lambda s: _call_worker_with_msgs(s, task), specs))

        all_cands.extend(batch)
        best = max(all_cands, key=lambda c: (c["exact"], c["pix"]))
        if best["exact"] == best["n_train"]:
            solved_round = rnd
            break

    dt = round(time.perf_counter() - t0, 2)
    test_ok = best is not None and (best["pred"] == task["test"][0]["output"])
    return {
        "id": task["id"],
        "test_ok": bool(test_ok),
        "train_exact": best["exact"] if best else 0,
        "n_train": len(task["train"]),
        "pix": round(best["pix"], 3) if best else 0.0,
        "winner": best["name"] if best else "",
        "solved_round": solved_round,
        "sec": dt,
    }


def main() -> None:
    tasks = json.loads(ARC_PATH.read_text(encoding="utf-8"))
    out_path = Path("/Users/tak633b/.gemini/antigravity-cli/brain/6acb5a45-dadd-4707-9afe-9776dcab4422/scratch/arc_breakthrough_v21.json")
    results = []
    hits = 0
    train_full = 0

    print(f"\n================ FORKMIND v2.1 ARC-AGI-1 BREAKTHROUGH (20 TASKS) ================", flush=True)
    for idx, task in enumerate(tasks):
        r = solve_arc_task(task, max_rounds=3)
        hits += int(r["test_ok"])
        train_full += int(r["train_exact"] == r["n_train"])
        results.append(r)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(
            f"  [{idx+1:2d}/20 {r['id']}] {r['sec']:5.1f}s | R{r['solved_round'] or 3} | train={r['train_exact']}/{r['n_train']} (pix={r['pix']:.2f}) | TEST={'PASS' if r['test_ok'] else 'FAIL'} | {r['winner']}",
            flush=True,
        )

    avg_s = round(sum(r["sec"] for r in results) / len(results), 2)
    passed = [r["id"] for r in results if r["test_ok"]]
    print(f"\n==> ARC-AGI-1 BREAKTHROUGH FINAL: TEST {hits}/20 ({hits*5}%) | train_full={train_full}/20 | avg={avg_s}s", flush=True)
    print(f"==> Passed IDs: {passed}", flush=True)


if __name__ == "__main__":
    main()
