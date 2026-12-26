#!/usr/bin/env python3
"""ForkMind v1.7 Parallel Council (`forkmind-council`):
  Stage 1: GPU-parallel 3-branch generation via Batched DFlash-2 (0 GB extra VRAM!)
  Stage 2: Fast-consensus short-circuit OR swappable Cross-Model Judge
           (`self` | default `--peer-url` | per-request `judge_url` / `judge_model`)
"""
from __future__ import annotations

import ast
import re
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


def _check_python_syntax(text: str) -> Optional[bool]:
    m = re.search(r"```python\s*(.*?)```", text, flags=re.S)
    if not m:
        return None
    try:
        ast.parse(m.group(1))
        return True
    except SyntaxError:
        return False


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
            grouped[key] = {"count": 1, "roles": [c["role"]], "text": c["text"], "py_syntax": c.get("py_syntax")}
            order.append(key)
        else:
            grouped[key]["count"] += 1
            grouped[key]["roles"].append(c["role"])

    order.sort(key=lambda k: -grouped[k]["count"])
    total_n = len(candidates)
    dossier_lines = []
    for idx, k in enumerate(order[:8], 1):
        g = grouped[k]
        syn = g["py_syntax"]
        syn_tag = "" if syn is None else f" [python_syntax={'OK' if syn else 'ERROR'}]"
        body = g["text"] if len(g["text"]) <= 900 else g["text"][:900] + "\n...[truncated]"
        dossier_lines.append(
            f"--- Option {idx} ({g['count']}/{total_n} branches: {', '.join(g['roles'][:3])}){syn_tag} ---\n{body}"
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
        priority: int = 5,
    ) -> tuple[str, dict[str, Any]]:
        self.stats["council_runs"] += 1
        t0 = time.perf_counter()

        # Stage 1: Submit N diverse branches SIMULTANEOUSLY -> GPU Batched DFlash-2!
        profiles = BRANCH_PROFILES[: max(2, min(int(n_branches), len(BRANCH_PROFILES)))]
        branch_queues = []
        for role_name, temp, hint in profiles:
            b_msgs = list(messages)
            if b_msgs and b_msgs[0].get("role") == "system":
                b_msgs[0] = {"role": "system", "content": b_msgs[0]["content"] + "\n" + hint}
            else:
                b_msgs.insert(0, {"role": "system", "content": hint})
            ids, sb = format_chat_with_boundary(self.engine.tok, self.engine.profile, b_msgs, enable_think=False)
            oq, _ = self.scheduler.submit_decode(
                token_ids=ids,
                system_boundary=sb,
                max_tokens=min(max_tokens, 512),
                temperature=temp,
                top_p=0.95,
                priority=priority,
                engram_mode="entropy",
            )
            branch_queues.append((role_name, oq))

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
