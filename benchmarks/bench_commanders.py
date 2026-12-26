#!/usr/bin/env python3
"""ForkMind Council Commander (Judge) Model Leaderboard (N=2 Glimmer 1.5 parallel -> Swappable Judge)
on the exact same 10 Hard Competition Math + Tricky Python Exec tasks (HARD_10).

Tested Commanders:
  1. LiquidAI/LFM2.5-1.2B-Instruct-MLX-4bit (~0.7 GB)
  2. mlx-community/Qwen3-1.7B-bf16 (~3.4 GB)
  3. mlx-community/Qwen3.5-4B-MLX-4bit (~2.5 GB)
  4. mlx-community/gemma-4-e4b-it-4bit (~3.0 GB)
  5. Glimmer 1.5 Self-Judge (30B same-family)
  6. Qwen4-35B Judge (35B on :18941)
  (Plus Neutrino-2 4.84 GB on :18942 already verified 10/10 @ 4.07s!)
"""
import glob
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, "/Users/tak633b/.gemini/antigravity-cli/brain/6acb5a45-dadd-4707-9afe-9776dcab4422/scratch")
from bench_council_scaling import HARD_10, grade, post

PY = "/Users/tak633b/projects/qwen4-bench/venv-omlx/bin/python"
SRV = "/Users/tak633b/projects/forkmind/server.py"
HUB = "/Users/tak633b/.cache/huggingface/hub"


def latest_snap(repo_dir_name: str) -> str:
    snaps = sorted(glob.glob(f"{HUB}/{repo_dir_name}/snapshots/*"))
    return snaps[-1] if snaps else ""


def wait_health(port: int, timeout: float = 45.0) -> bool:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def eval_commander(label: str, judge_extra: dict):
    ok_m = ok_c = 0
    tot_s = s1_s = s2_s = 0.0
    print(f"\n=== Commander: {label} ===", flush=True)
    for tid, cat, q, kind, exp in HARD_10:
        payload = {
            "model": "forkmind-council",
            "n_branches": 2,
            "messages": [{"role": "user", "content": q}],
            "max_tokens": 384,
            "temperature": 0.0,
            **judge_extra,
        }
        try:
            dt, ans, meta = post(payload)
            ok = grade(kind, exp, ans)
        except Exception as e:
            dt, ans, meta, ok = 0.0, f"ERR:{e}", {}, False
        if cat == "math":
            ok_m += int(ok)
        else:
            ok_c += int(ok)
        tot_s += dt
        s1_s += float(meta.get("stage1_sec", 0.0))
        s2_s += float(meta.get("stage2_sec", 0.0))
        print(f"  [{tid}/{cat}] {'PASS' if ok else 'FAIL'} | {dt:5.2f}s (s1={meta.get('stage1_sec', 0):.2f}s s2={meta.get('stage2_sec', 0):.2f}s) | j={meta.get('judge', '?')}", flush=True)
    tot = ok_m + ok_c
    print(f"-> {label}: {tot}/10 (math={ok_m}/5, code={ok_c}/5) | avg={tot_s/10:.2f}s (s1={s1_s/10:.2f}s, judge={s2_s/10:.2f}s)", flush=True)
    return {"commander": label, "score": tot, "math": ok_m, "code": ok_c, "avg_sec": round(tot_s / 10, 2), "s1_sec": round(s1_s / 10, 2), "judge_sec": round(s2_s / 10, 2)}


def run_with_temp_server(label: str, model_dir: str, served_name: str, port: int = 18943):
    if not model_dir or not os.path.isdir(model_dir):
        print(f"[SKIP] {label}: directory not found ({model_dir})", flush=True)
        return None
    log_f = open(f"/tmp/forkmind_judge_{served_name}.log", "w")
    proc = subprocess.Popen(
        [PY, SRV, "--host", "127.0.0.1", "--port", str(port), "--model-dir", model_dir, "--served-model-name", served_name, "--no-draft", "--no-engram"],
        stdout=log_f, stderr=subprocess.STDOUT,
    )
    try:
        if not wait_health(port, timeout=45.0):
            print(f"[FAIL] {label} failed to start on :{port}", flush=True)
            return None
        return eval_commander(label, {"judge_url": f"http://127.0.0.1:{port}/v1", "judge_model": served_name})
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        log_f.close()
        time.sleep(1.0)


def main():
    results = []
    # Fair test of all 4 compact MLX commanders (with reasoning_effort=none so no <think> truncation!)
    local_models = [
        ("LFM3-1.7B (4bit)", latest_snap("models--LiquidAI--LFM3-1.7B-MLX-4bit"), "lfm3-1.7b"),
        ("Qwen3-1.7B (bf16)", latest_snap("models--mlx-community--Qwen3-1.7B-bf16"), "qwen3-1.7b"),
        ("Qwen3.5-4B (4bit)", latest_snap("models--mlx-community--Qwen3.5-4B-MLX-4bit"), "qwen3.5-4b"),
        ("Gemma-4-E4B-it (4bit)", latest_snap("models--mlx-community--gemma-4-e4b-it-4bit"), "gemma-4-e4b"),
    ]
    for label, mdir, sname in local_models:
        r = run_with_temp_server(label, mdir, sname, port=18943)
        if r:
            results.append(r)

    print("\n================ COMPACT COMMANDER LEADERBOARD (N=2 on HARD_10) ================", flush=True)
    for r in results:
        print(f"  {r['commander']:30s} | {r['score']:2d}/10 (math {r['math']}/5, code {r['code']}/5) | avg={r['avg_sec']:5.2f}s (judge={r['judge_sec']:5.2f}s)", flush=True)
    with open("/Users/tak633b/.gemini/antigravity-cli/brain/6acb5a45-dadd-4707-9afe-9776dcab4422/scratch/commander_leaderboard_compact.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
