#!/usr/bin/env python3
"""ForkMind v0.4 — Cross-Model Adversarial Verification (`Glimmer 1.5 v4` x `Qwen4-35B-A3B` on :18941)
on BigCodeBench-Hard (20 tasks, 100% zero-leak!):

Breaks the "Same-Model Blind Spot" discovered in v0.3:
  1. Glimmer 1.5 v4 (inside ForkMind) generates Draft 1 (`Think=ON`) from S0.
  2. Independent model Qwen4-35B-A3B (:18941, Think=ON) audits Draft 1 strictly against the
     public specification (`instruct_prompt`) — hunting for subtle spec violations, wrong return
     types/orders, missing exceptions, wrong subprocess/mock semantics — AND writes an adversarial
     runnable test script designed to BREAK Draft 1.
  3. ForkMind executes Draft 1 against Qwen4's adversarial tests.
  4. If Qwen4 breaks Draft 1 OR flags concrete spec bugs -> REAL KV-ROLLBACK to S0 (0 context
     pollution!) + compact Qwen4 critique & failing traceback -> Glimmer generates Draft 2 (`Think=ON`)!
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from engine import ForkMindEngine  # noqa: E402
from harness import ForkMindHarness, extract_python_code, run_python_sandbox, strip_thinking  # noqa: E402
from bench_arc_and_bcb import BCB_PATH, eval_bcb_code  # noqa: E402

QWEN4_URL = "http://127.0.0.1:18941/v1/chat/completions"
QWEN4_MODEL = "mlx-community/Qwen4-35B-A3B-4bit-text"
OUT_JSON = str(ROOT / "forkmind_v04_cross_model_bcb.json")


def ask_qwen4(system_msg: str, user_msg: str, max_tokens: int = 1024, reasoning_effort: str = "medium") -> str:
    payload = {
        "model": QWEN4_MODEL,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
    }
    req = urllib.request.Request(
        QWEN4_URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        res = json.loads(r.read())
    msg = res["choices"][0]["message"]
    return strip_thinking(msg.get("content") or "")


def qwen4_adversarial_audit(spec: str, entry_point: str, draft_code: str) -> tuple[list[str], str]:
    """Ask independent Qwen4-35B-A3B to find concrete spec bugs AND write an adversarial test."""
    sys_msg = (
        "You are an adversarial senior Python code reviewer and QA engineer. "
        "Your job is to BREAK the candidate implementation by finding ANY subtle violation of the specification: "
        "exact function signature & default values, exact return type/structure/order, exact exception types/messages, "
        "exact file/CSV/JSON/subprocess/regex/date formatting, missing imports, or edge cases."
    )
    user_msg = (
        f"=== SPECIFICATION ({entry_point}) ===\n{spec}\n\n"
        f"=== CANDIDATE IMPLEMENTATION ===\n```python\n{draft_code}\n```\n\n"
        "Respond in TWO exact sections:\n"
        "1. `BUGS:` followed by either `NONE` (if 100% compliant with every detail of the spec) "
        "OR 1-4 concise bullet points listing concrete spec mismatches / bugs.\n"
        "2. A short runnable Python adversarial test script inside ```python ... ``` (using ONLY stdlib + `unittest.mock` / `tempfile`, "
        f"assuming `{entry_point}` is already defined above) that specifically tests the trickiest spec requirements and edge cases with `assert`."
    )
    reply = ask_qwen4(sys_msg, user_msg, max_tokens=1024, reasoning_effort="medium")

    # Parse BUGS section
    bugs: list[str] = []
    m_bugs = re.search(r"BUGS\s*:(.*?)(?:```|$)", reply, flags=re.S | re.I)
    if m_bugs:
        raw = m_bugs.group(1).strip()
        if not re.match(r"^none\b", raw, flags=re.I):
            for ln in raw.splitlines():
                ln = ln.strip().lstrip("-*•0123456789.) ").strip()
                if ln and not ln.lower().startswith("none"):
                    bugs.append(ln)
    adv_test = extract_python_code(reply) if "```" in reply else ""
    return bugs[:4], adv_test


def solve_bcb_cross_model(eng: ForkMindEngine, harness: ForkMindHarness, prompt: str, entry_point: str) -> tuple[str, int, int, list[str]]:
    notes: list[str] = []
    # 1. Glimmer 1.5 v4 Draft 1 (Think=ON)
    snap_s0 = harness._prefill_task("coding", prompt, enable_thinking=True)
    r1 = eng.decode_from_snapshot(snap_s0, max_tokens=1024, temperature=0.0)
    code = extract_python_code(r1.text)
    branches = 1
    rbs = 0

    for round_i in range(2):
        # 2. Cross-Model Adversarial Review + Test by Qwen4-35B-A3B!
        try:
            bugs, adv_test = qwen4_adversarial_audit(prompt, entry_point, code)
        except Exception as e:
            notes.append(f"qwen4_err:{e}")
            break

        # 3. Execute candidate against Qwen4's adversarial test!
        ok_syn, err_syn = run_python_sandbox(code, timeout=4.0)
        test_fail = ""
        if not ok_syn:
            test_fail = f"Standalone runtime/syntax error: {err_syn}"
        elif adv_test and entry_point in adv_test:
            ok_t, err_t = run_python_sandbox(code + "\n\n" + adv_test, timeout=6.0)
            if not ok_t and "ModuleNotFoundError" not in err_t:
                test_fail = f"Adversarial test failed: {err_t}"

        if not bugs and not test_fail:
            notes.append(f"qwen4_approved_r{round_i}")
            break

        # 4. REAL KV-ROLLBACK to S0 with Qwen4's concrete critique & failing adversarial test!
        eng.stats["total_rollbacks"] += 1
        rbs += 1
        feedback_parts = []
        if test_fail:
            feedback_parts.append(test_fail)
        if bugs:
            feedback_parts.append("Independent code review found spec issues: " + " | ".join(bugs))
        fb = "; ".join(feedback_parts)
        notes.append(f"rb{rbs}(bugs={len(bugs)},tfail={bool(test_fail)})")

        neg = (
            f"\n\n[CROSS-MODEL REVIEW FEEDBACK: {fb[:700]}]\n"
            f"Fix EVERY listed issue carefully while preserving the exact specification of `{entry_point}`. "
            "Output ONLY the complete corrected self-contained code inside ```python ... ```."
        )
        snap_fix = harness._prefill_task("coding", prompt + neg, enable_thinking=True)
        rf = eng.decode_from_snapshot(snap_fix, max_tokens=1024, temperature=0.0)
        branches += 1
        new_code = extract_python_code(rf.text)
        if new_code.strip():
            code = new_code

    return code, branches, rbs, notes


def main() -> None:
    t0 = time.perf_counter()
    eng = ForkMindEngine()
    harness = ForkMindHarness(eng)
    tasks = json.load(open(BCB_PATH))
    print(f"=== ForkMind v0.4 Cross-Model Adversarial Verification (Glimmer 1.5 v4 x Qwen4-35B) on BigCodeBench-Hard ({len(tasks)}) ===", flush=True)

    hits = 0
    total_rbs = 0
    details = []
    for idx, row in enumerate(tasks):
        code, br, rbs, notes = solve_bcb_cross_model(eng, harness, row["instruct_prompt"], row["entry_point"])
        total_rbs += rbs
        ok, err = eval_bcb_code(code, row["test"])
        hits += int(ok)
        details.append({"task_id": row["task_id"], "ok": ok, "branches": br, "rb": rbs, "notes": notes, "err": err[:80]})
        print(f"  [Cross {idx+1:2d}/20 {row['task_id']}] br={br} rb={rbs} | {'PASS' if ok else 'FAIL'} ({err[:45]}) {notes}", flush=True)

    sec = time.perf_counter() - t0
    out = {
        "hits": hits,
        "n": len(tasks),
        "rollbacks": total_rbs,
        "sec": round(sec, 1),
        "engine_stats": eng.stats,
        "details": details,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n================ FORKMIND v0.4 CROSS-MODEL SUMMARY ================")
    print(f"  BigCodeBench-Hard (20): Base 2/20 (10%) -> Same-Model v0.3 2/20 (10%) -> Cross-Model v0.4 {hits}/20 ({hits*5}%) | rollbacks={total_rbs} | {sec:.1f}s")
    print(f"  Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
