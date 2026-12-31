#!/usr/bin/env python3
"""PEND: Concurrent Verification for Speculative Decoding (arXiv:2612.46503v1, ICLR 2027).

Implements exact Section 4.2-4.4 & Equations (2)-(11) using ONLY the already-computed
target logits from the current verification pass (zero extra forward passes, zero
full-vocabulary softmax needed because q(d)/q(1) = exp(z(d) - z(1)) and
q(2)/q(1) = exp(z(2) - z(1))).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


@dataclass
class PENDConfig:
    """Hyperparameters for PEND concurrent mismatch verification."""

    tau_r: float = 0.85       # Local admission gate: r_m = 1 - q(d)/q(1) <= tau_r
    z0: float = 0.80          # Base continuation evidence mass Z_0
    lambda_z: float = 0.60    # Disagreement scaling: Z_req(m) = z0 + lambda_z * (r_m / tau_r)
    tau_d: float = 0.25       # Continuation disagreement threshold D_m(t) <= tau_d
    w_max: int = 4            # Shared lookahead window W_max after anchoring mismatch
    eps: float = 1e-6         # Numerical stabilizer


def pend_verify_from_stats(
    draft_ids: Sequence[int],
    top1_ids: Sequence[int],
    r_vals: Sequence[float],
    c_vals: Sequence[float],
    cfg: PENDConfig | None = None,
) -> tuple[int, int, dict[str, int]]:
    """Run PEND concurrent verification on V draft tokens using cached target stats.

    Args:
        draft_ids: length V list of drafted token IDs.
        top1_ids: length V+1 list of target argmax token IDs (index V is final bonus).
        r_vals: length V list of local disagreements r_t = 1 - q_t(d_t)/q_t(top1_t) in [0, 1].
        c_vals: length V list of confidence weights c_t = 1 - q_t(top2_t)/q_t(top1_t) in [0, 1].
        cfg: PENDConfig hyperparameters.

    Returns:
        (accepted_count, bonus_token_id, stats)
        where accepted_count is in [0, V] and bonus_token_id = top1_ids[accepted_count].
    """
    if cfg is None:
        cfg = PENDConfig()

    V = len(draft_ids)
    if V == 0:
        return 0, int(top1_ids[0]), {"pend_rescued_mismatches": 0, "pend_concurrent_spans": 0, "pend_early_rejects": 0}

    committed = 0
    rescued = 0
    concurrent_spans = 0
    early_rejects = 0

    pos = 0
    while pos < V:
        # Exact match: commit immediately
        if int(draft_ids[pos]) == int(top1_ids[pos]):
            committed = pos + 1
            pos += 1
            continue

        # Anchoring mismatch at m_anc = pos
        m_anc = pos
        r_anc = float(r_vals[m_anc])
        if r_anc > cfg.tau_r:
            # Gate failure (Eq. 3): reject immediately at m_anc
            break

        # Shared verification boundary B (0-indexed inclusive)
        B = min(m_anc + cfg.w_max, V - 1)
        if B <= m_anc:
            # No continuation positions left inside the block to resolve m_anc
            break

        rho_anc = r_anc / max(cfg.tau_r, cfg.eps)
        z_req_anc = cfg.z0 + cfg.lambda_z * rho_anc
        # pending maps mismatch_pos -> [N_m, Z_m, Z_req]
        pending: dict[int, list[float]] = {m_anc: [0.0, 0.0, z_req_anc]}
        saw_concurrent = False
        segment_committed = False
        commit_end = m_anc

        for t in range(m_anc + 1, B + 1):
            c_t = float(c_vals[t])
            is_match = int(draft_ids[t]) == int(top1_ids[t])
            r_t = 0.0 if is_match else float(r_vals[t])

            # Step 1: Update every active pending mismatch m < t (Eq. 7)
            for st in pending.values():
                st[0] += c_t * r_t
                st[1] += c_t

            # Step 2: If t is itself a mismatch, apply admission gate (Eq. 3) BEFORE completion check
            if not is_match:
                if r_t > cfg.tau_r:
                    # Gate failure rejects the anchored segment
                    break
                rho_t = r_t / max(cfg.tau_r, cfg.eps)
                z_req_t = cfg.z0 + cfg.lambda_z * rho_t
                pending[t] = [0.0, 0.0, z_req_t]
                if len(pending) >= 2:
                    saw_concurrent = True

            # Step 3: Per-mismatch completion (Eq. 9)
            done_ms = [
                m
                for m, st in pending.items()
                if st[1] >= st[2] and (st[0] / (st[1] + cfg.eps)) <= cfg.tau_d
            ]
            for m in done_ms:
                del pending[m]

            # Step 4: Joint commitment (Eq. 10)
            if not pending:
                segment_committed = True
                commit_end = t
                break

            # Step 5: Bounded verification & early rejection (Eq. 11)
            R_t = float(B - t)
            impossible = False
            for st in pending.values():
                z_best = st[1] + R_t
                d_best = st[0] / (z_best + cfg.eps)
                if z_best < st[2] or d_best > cfg.tau_d:
                    impossible = True
                    break
            if impossible:
                early_rejects += 1
                break

        if segment_committed:
            # Count how many mismatches were rescued in [m_anc .. commit_end]
            for k in range(m_anc, commit_end + 1):
                if int(draft_ids[k]) != int(top1_ids[k]):
                    rescued += 1
            if saw_concurrent:
                concurrent_spans += 1
            committed = commit_end + 1
            pos = commit_end + 1
        else:
            # Anchored mismatch unresolved: roll back cleanly to m_anc
            break

    bonus = int(top1_ids[committed])
    return committed, bonus, {
        "pend_rescued_mismatches": rescued,
        "pend_concurrent_spans": concurrent_spans,
        "pend_early_rejects": early_rejects,
    }


_PEND_STATS_COMPILED = None


def _pend_stats_compiled(v_logits: Any, draft_tokens: Any):
    """Compiled MLX array ops for PEND verification statistics."""
    import mlx.core as mx

    global _PEND_STATS_COMPILED
    if _PEND_STATS_COMPILED is None:
        @mx.compile
        def _impl(v_logits, draft_tokens):
            logits = v_logits[0].astype(mx.float32)  # [V+1, vocab]
            V = draft_tokens.shape[1]
            top1_ids = mx.argmax(logits, axis=-1)  # [V+1]

            # Top-2 values on the V draft positions (mx.topk is unsorted, so max/min gives top1/top2)
            draft_logits = logits[:V]  # [V, vocab]
            top2_vals = mx.topk(draft_logits, k=2, axis=-1)  # [V, 2]
            top1_val = mx.max(top2_vals, axis=-1)  # [V]
            top2_val = mx.min(top2_vals, axis=-1)  # [V]

            d_ids = draft_tokens[0]  # [V]
            d_val = mx.take_along_axis(draft_logits, d_ids[:, None], axis=-1)[:, 0]  # [V]

            r_vals = mx.clip(1.0 - mx.exp(d_val - top1_val), 0.0, 1.0)
            r_vals = mx.where(d_ids == top1_ids[:V], mx.zeros_like(r_vals), r_vals)
            c_vals = mx.clip(1.0 - mx.exp(top2_val - top1_val), 0.0, 1.0)
            return top1_ids, r_vals, c_vals

        _PEND_STATS_COMPILED = _impl
    return _PEND_STATS_COMPILED(v_logits, draft_tokens)


def extract_pend_stats_mlx(v_logits: Any, draft_tokens: Any):
    """Build lazy MLX arrays `(top1_ids, r_vals, c_vals)` without full-vocab softmax.

    Uses exact logit-difference identities:
      q(d)/q(1) = exp(logit(d) - logit(top1))
      q(2)/q(1) = exp(logit(top2) - logit(top1))
    """
    return _pend_stats_compiled(v_logits, draft_tokens)
