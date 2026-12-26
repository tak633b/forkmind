#!/usr/bin/env python3
"""ForkMind v1.8 Heterogeneous Verified Council (`forkmind-council`):
  Stage 1: GPU-parallel local branches (Batched DFlash-2) + concurrent external peer workers
           (supports role-swapping `n_branches=0` + `peers=[...]` and 3-model heterogeneous councils!)
  Stage 1.5: Optional isolated Python execution verification (`verify_code` / `verify_script`)
             with verified fast-path short-circuit on 100% pass.
  Stage 2: Fast-consensus short-circuit OR swappable Cross-Model Judge
           (`self` | default `--peer-url` | per-request `judge_url` / `judge_model`)
"""
from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Optional

from profiles import clean_model_output, format_chat_with_boundary
from rescue import PeerOracleClient

BRANCH_PROFILES = [
    ("direct", 0.0, "Solve the user's request directly, accurately, and concisely."),
    ("analytical", 0.30, "Solve step by step from first principles and double-check every intermediate calculation or logic step."),
    ("adversarial", 0.50, "Watch out for subtle edge cases, traps, and off-by-one or logical fallacies before giving your final answer."),
    ("algebraic", 0.40, "Formalize the problem with explicit variables, equations, or invariants before computing the answer."),
    ("constructive", 0.55, "Test your reasoning on small concrete examples first, then generalize to the full problem."),
    ("code_minded", 0.35, "Think like a competitive programmer: check boundary conditions, empty/negative cases, and exact complexity."),
    ("backward", 0.60, "Work backward from the target condition and verify that your proposed answer satisfies every constraint."),
    ("minimalist", 0.25, "Eliminate redundant assumptions and derive the cleanest, shortest airtight proof or implementation."),
    ("skeptic", 0.70, "Assume the most obvious intuitive answer is a trap; actively search for a counterexample before answering."),
    ("creative", 0.80, "Use an alternative representation or decomposition that avoids common pitfalls."),
]


def _normalize_short(text: str) -> str:
    s = re.sub(r"\s+", " ", (text or "").strip()).strip("。.!！?？`\"'")
    return s.lower()


def _extract_python_block(text: str) -> Optional[str]:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return None


def _check_python_syntax(text: str) -> Optional[bool]:
    code = _extract_python_block(text)
    if not code:
        return None
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def _verify_python_candidate(
    text: str,
    verify_script: Optional[str] = None,
    timeout_sec: float = 4.0,
) -> tuple[Optional[bool], str]:
    """Run candidate Python code in an isolated subprocess.
    - If `verify_script` is provided, appends it after candidate code; exit 0 => PASS.
    - Otherwise performs import + top-level definition execution check (catches Syntax/Import/Name errors).
    """
    code = _extract_python_block(text)
    if not code:
        return False, "no python code block"
    try:
        ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e.msg}"

    full = code + ("\n\n" + verify_script if verify_script else "\n")
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(full)
        path = tf.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=timeout_sec)
        if p.returncode == 0:
            out_tail = (p.stdout or "").strip().splitlines()
            return True, (out_tail[-1][:80] if out_tail else "OK")
        err_lines = (p.stderr or p.stdout or "").strip().splitlines()
        return False, (err_lines[-1][:100] if err_lines else f"exit {p.returncode}")
    except subprocess.TimeoutExpired:
        return False, "TimeoutError"
    except Exception as e:
        return False, str(e)[:80]
    finally:
        try:
            os.unlink(path)
        except Exception:
            pass


def build_judge_messages(
    user_messages: list[dict],
    candidates: list[dict[str, Any]],
) -> list[dict]:
    """Construct a compact, high-signal verification prompt for any Judge model."""
    user_q = ""
    for m in reversed(user_messages):
        if m.get("role") == "user":
            user_q = str(m.get("content", ""))
            break

    # Vote-grouped deduplication so N=2..10 stays crisp and gives the Judge explicit vote counts + diversity!
    grouped: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for c in candidates:
        key = _normalize_short(c["text"])[:200]
        if key not in grouped:
            grouped[key] = {
                "count": 1,
                "roles": [c["role"]],
                "text": c["text"],
                "py_syntax": c.get("py_syntax"),
                "verify_pass": c.get("verify_pass"),
                "verify_msg": c.get("verify_msg", ""),
            }
            order.append(key)
        else:
            grouped[key]["count"] += 1
            grouped[key]["roles"].append(c["role"])

    order.sort(key=lambda k: (-(1 if grouped[k].get("verify_pass") else 0), -grouped[k]["count"]))
    total_n = len(candidates)
    dossier_lines = []
    for idx, k in enumerate(order[:8], 1):
        g = grouped[k]
        syn = g["py_syntax"]
        syn_tag = "" if syn is None else f" [python_syntax={'OK' if syn else 'ERROR'}]"
        vp = g.get("verify_pass")
        ver_tag = "" if vp is None else f" [exec_verify={'PASS' if vp else 'FAIL'}: {g.get('verify_msg', '')[:60]}]"
        body = g["text"] if len(g["text"]) <= 2400 else g["text"][:2400] + "\n...[truncated]"
        dossier_lines.append(
            f"--- Option {idx} ({g['count']}/{total_n} branches: {', '.join(g['roles'][:3])}){syn_tag}{ver_tag} ---\n{body}"
        )
    dossier = "\n\n".join(dossier_lines)

    return [
        {
            "role": "system",
            "content": (
                "You are an impartial, rigorous verification judge. "
                f"You are given a user's question and {total_n} independent candidate answers generated in parallel (grouped by agreement). "
                "Verify every calculation, logical step, fact, and edge case across the options. "
                "Do NOT blindly trust majority vote if a minority option avoids a trap or edge case. "
                "Output ONLY the final verified answer cleanly in the same language as the user's question — do not mention 'Option 1/2/3'."
            ),
        },
        {
            "role": "user",
            "content": f"Question:\n{user_q}\n\n{dossier}\n\nProvide the single best verified final answer:",
        },
    ]


class ForkMindCouncil:
    """3-Branch Batched DFlash-2 Parallel Generation + Swappable Cross-Model Judge."""

    def __init__(self, engine, scheduler, default_peer: Optional[PeerOracleClient] = None):
        self.engine = engine
        self.scheduler = scheduler
        self.default_peer = default_peer
        self.stats = {
            "council_runs": 0,
            "council_consensus_skips": 0,
            "council_verified_fastpaths": 0,
            "council_peer_judges": 0,
            "council_self_judges": 0,
        }

    def solve(
        self,
        messages: list[dict],
        max_tokens: int = 512,
        n_branches: int = 3,
        judge_spec: str = "peer",
        judge_model: Optional[str] = None,
        peers: Optional[list[dict[str, Any]]] = None,
        verify_code: bool = False,
        verify_script: Optional[str] = None,
        priority: int = 5,
    ) -> tuple[str, dict[str, Any]]:
        self.stats["council_runs"] += 1
        t0 = time.perf_counter()
        peer_list = list(peers or [])
        local_n = max(0, min(int(n_branches), len(BRANCH_PROFILES)))
        if local_n == 0 and not peer_list:
            local_n = 2

        # Stage 1: Launch local GPU branches (Batched DFlash-2) + external peer workers CONCURRENTLY!
        branch_queues = []
        for role_name, temp, hint in BRANCH_PROFILES[:local_n]:
            b_msgs = list(messages)
            if b_msgs and b_msgs[0].get("role") == "system":
                b_msgs[0] = {"role": "system", "content": b_msgs[0]["content"] + "\n" + hint}
            else:
                b_msgs.insert(0, {"role": "system", "content": hint})
            ids, sb = format_chat_with_boundary(self.engine.tok, self.engine.profile, b_msgs, enable_think=False)
            oq, _ = self.scheduler.submit_decode(
                token_ids=ids,
                system_boundary=sb,
                max_tokens=min(max_tokens, 1024),
                temperature=temp,
                top_p=0.95,
                priority=priority,
                engram_mode="entropy",
            )
            branch_queues.append((f"local:{role_name}", oq))

        def _run_peer_worker(idx: int, pspec: dict[str, Any]) -> dict[str, Any]:
            url = str(pspec.get("url", "")).strip()
            mid = pspec.get("model")
            pname = str(pspec.get("name") or mid or f"peer{idx+1}")
            ptemp = float(pspec.get("temperature", 0.0))
            peff = str(pspec.get("reasoning_effort", "none"))
            pbudget = int(pspec.get("think_budget", 2560))
            pmax = int(pspec.get("max_tokens", min(max_tokens, 1024)))
            p_msgs = list(messages)
            phint = pspec.get("hint")
            if phint:
                if p_msgs and p_msgs[0].get("role") == "system":
                    p_msgs[0] = {"role": "system", "content": p_msgs[0]["content"] + "\n" + str(phint)}
                else:
                    p_msgs.insert(0, {"role": "system", "content": str(phint)})
            client = PeerOracleClient(url, model_id=mid, timeout_sec=90.0)
            ans = client.query(p_msgs, max_tokens=pmax, temperature=ptemp, reasoning_effort=peff, think_budget=pbudget) or ""
            return {
                "role": f"peer:{pname}",
                "text": ans,
                "tokens": len(ans) // 4,
                "py_syntax": _check_python_syntax(ans),
            }

        peer_futures = []
        pool = ThreadPoolExecutor(max_workers=max(1, len(peer_list))) if peer_list else None
        if pool is not None:
            for idx, pspec in enumerate(peer_list):
                peer_futures.append(pool.submit(_run_peer_worker, idx, pspec))

        candidates: list[dict[str, Any]] = []
        for role_name, oq in branch_queues:
            toks = []
            while True:
                ev = oq.get()
                if ev.kind == "token":
                    toks.append(ev.tok_id)
                elif ev.kind in ("done", "error"):
                    break
            raw = self.engine.tok.decode(toks, skip_special_tokens=True).strip()
            ans, _ = clean_model_output(raw, self.engine.profile, keep_thinking=False)
            candidates.append({
                "role": role_name,
                "text": ans,
                "tokens": len(toks),
                "py_syntax": _check_python_syntax(ans),
            })

        if pool is not None:
            for fut in peer_futures:
                try:
                    cand = fut.result(timeout=70.0)
                    if cand["text"]:
                        candidates.append(cand)
                except Exception:
                    pass
            pool.shutdown(wait=False)

        if not candidates:
            return "", {"mode": "forkmind-council", "error": "no candidates generated"}

        # Stage 1.5: Optional isolated Python execution verification (with verified fast-path!)
        if verify_code or verify_script:
            for c in candidates:
                vp, vmsg = _verify_python_candidate(c["text"], verify_script=verify_script)
                c["verify_pass"] = vp
                c["verify_msg"] = vmsg
            if verify_script:
                for c in candidates:
                    if c.get("verify_pass") is True:
                        self.stats["council_verified_fastpaths"] += 1
                        t_s1 = round(time.perf_counter() - t0, 3)
                        return c["text"], {
                            "mode": "forkmind-council",
                            "branches": len(candidates),
                            "verified_fastpath": True,
                            "winner_role": c["role"],
                            "judge": "verifier",
                            "stage1_sec": t_s1,
                            "stage2_sec": 0.0,
                            "elapsed_sec": t_s1,
                            "candidate_roles": [x["role"] for x in candidates],
                        }
        t_stage1 = round(time.perf_counter() - t0, 3)

        # Fast-Consensus Short-Circuit: ONLY skip judge when using Self-Judge (never skip a Cross-Model Judge,
        # because same-model branches can unanimously share the same System-1 cognitive bias!).
        norms = [_normalize_short(c["text"]) for c in candidates]
        spec = (judge_spec or "peer").strip()
        is_cross_model = spec.startswith(("http://", "https://")) or (spec == "peer" and self.default_peer is not None)
        if not is_cross_model and norms and len(set(norms)) == 1 and 0 < len(norms[0]) <= 120:
            self.stats["council_consensus_skips"] += 1
            return candidates[0]["text"], {
                "mode": "forkmind-council",
                "branches": len(candidates),
                "consensus_shortcut": True,
                "judge": "consensus",
                "stage1_sec": t_stage1,
                "stage2_sec": 0.0,
                "elapsed_sec": t_stage1,
            }

        # Stage 2: Swappable Judge (custom URL -> default peer -> self)
        t_j0 = time.perf_counter()
        judge_msgs = build_judge_messages(messages, candidates)
        final_ans: Optional[str] = None
        judge_used = "self"

        if spec.startswith(("http://", "https://")):
            custom_peer = PeerOracleClient(spec, model_id=judge_model, timeout_sec=45.0)
            final_ans = custom_peer.query(judge_msgs, max_tokens=max(max_tokens, 512), temperature=0.0)
            if final_ans:
                judge_used = f"custom:{custom_peer.model_id}"
                self.stats["council_peer_judges"] += 1
        elif spec == "peer" and self.default_peer is not None:
            final_ans = self.default_peer.query(judge_msgs, max_tokens=max(max_tokens, 512), temperature=0.0)
            if final_ans:
                judge_used = f"peer:{self.default_peer.model_id}"
                self.stats["council_peer_judges"] += 1

        if not final_ans:
            # Self-Judge via primary ForkMind engine
            j_ids, j_sb = format_chat_with_boundary(self.engine.tok, self.engine.profile, judge_msgs, enable_think=False)
            jq, _ = self.scheduler.submit_decode(
                token_ids=j_ids,
                system_boundary=j_sb,
                max_tokens=max_tokens,
                temperature=0.0,
                priority=priority,
                engram_mode="off",
            )
            j_toks = []
            while True:
                ev = jq.get()
                if ev.kind == "token":
                    j_toks.append(ev.tok_id)
                elif ev.kind in ("done", "error"):
                    break
            raw_j = self.engine.tok.decode(j_toks, skip_special_tokens=True).strip()
            final_ans, _ = clean_model_output(raw_j, self.engine.profile, keep_thinking=False)
            judge_used = f"self:{self.engine.profile.default_served_name}"
            self.stats["council_self_judges"] += 1

        t_stage2 = round(time.perf_counter() - t_j0, 3)
        return final_ans or candidates[0]["text"], {
            "mode": "forkmind-council",
            "branches": len(candidates),
            "consensus_shortcut": False,
            "judge": judge_used,
            "stage1_sec": t_stage1,
            "stage2_sec": t_stage2,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "candidate_lens": [c["tokens"] for c in candidates],
        }
