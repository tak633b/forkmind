#!/usr/bin/env python3
"""ForkMind v2.1 Copy-on-Write (CoW) Shared-Prefix KV Cache + 2-Pass Shared-Prefix Attention.

Inspired by HOUSHO / Cascade Inference for Apple Silicon MLX:
  1. `CoWSharedPrefixCache`:
     - Stores the shared prefix KV (`[1, n_kv, P, D]`) ONCE in unified GPU memory across all B concurrent agents
       (zero physical replication -> saves `(B-1)/B` of Global KV VRAM, e.g. 87.5% at B=8, 98.4% at B=64!).
     - Stores only the diverged private tail tokens (`[B, n_kv, T_tail, D]`) in a compact per-batch tail buffer.
  2. `shared_prefix_sdpa`:
     - Pass 1 (Shared Prefix GEMM): reshapes all B agents' queries `[B, H_q, L, D]` into `[1, H_kv, B*G*L, D]`
       so `K_pre` and `V_pre` are loaded ONCE from GPU memory across the entire batch!
     - Pass 2 (Private Tail): standard masked attention on the small private tail `[B, H_kv, T, D]`.
     - Exact Online-Softmax (LogSumExp) merge: mathematically identical to full concatenated SDPA!
"""
from __future__ import annotations

from typing import Optional

import mlx.core as mx


class CoWSharedPrefixCache:
    """Copy-on-Write KV cache: 1 shared prefix tensor [1, H_kv, P, D] + private tail [B, H_kv, T, D]."""

    def __init__(
        self,
        shared_k: mx.array,
        shared_v: mx.array,
        batch_size: int,
        tail_k: Optional[mx.array] = None,
        tail_v: Optional[mx.array] = None,
        left_padding: Optional[mx.array] = None,
    ):
        # shared_k, shared_v: [1, H_kv, P, D] — shared by reference, NEVER copied per agent!
        self.shared_k = shared_k
        self.shared_v = shared_v
        self.prefix_len = int(shared_k.shape[2])
        self.batch_size = int(batch_size)
        self.tail_k = tail_k  # [B, H_kv, T, D] or None
        self.tail_v = tail_v  # [B, H_kv, T, D] or None
        self.left_padding = left_padding  # [B] int32 or None
        self.tail_len = int(tail_k.shape[2]) if tail_k is not None else 0

    @property
    def offset(self) -> int:
        return self.prefix_len + self.tail_len

    def update_and_fetch(self, k_new: mx.array, v_new: mx.array) -> tuple[mx.array, mx.array]:
        """Append new private tail tokens [B, H_kv, L, D] without touching shared_k/shared_v."""
        if self.tail_k is None:
            self.tail_k = k_new
            self.tail_v = v_new
        else:
            self.tail_k = mx.concatenate([self.tail_k, k_new], axis=2)
            self.tail_v = mx.concatenate([self.tail_v, v_new], axis=2)
        self.tail_len = int(self.tail_k.shape[2])
        return self.tail_k, self.tail_v

    def memory_bytes(self) -> tuple[int, int]:
        """Returns (actual_cow_bytes, naive_replicated_bytes)."""
        pre_bytes = self.shared_k.nbytes + self.shared_v.nbytes
        tail_bytes = (self.tail_k.nbytes + self.tail_v.nbytes) if self.tail_k is not None else 0
        actual = pre_bytes + tail_bytes
        naive = pre_bytes * self.batch_size + tail_bytes
        return actual, naive


def shared_prefix_sdpa(
    q: mx.array,
    k_pre: mx.array,
    v_pre: mx.array,
    k_tail: mx.array,
    v_tail: mx.array,
    scale: float,
    tail_mask: Optional[mx.array] = None,
) -> mx.array:
    """2-Pass Shared-Prefix Scaled Dot-Product Attention with exact Online-Softmax merge.

    Args:
      q      : [B, H_q, L, D]
      k_pre  : [1, H_kv, P, D]  (loaded ONCE for all B agents!)
      v_pre  : [1, H_kv, P, D]  (loaded ONCE for all B agents!)
      k_tail : [B, H_kv, T, D]
      v_tail : [B, H_kv, T, D]
      scale  : float (head_dim ** -0.5)
      tail_mask : optional additive mask [B, 1, L, T] or [1, 1, L, T] (0 for valid, -inf for masked)
    Returns:
      out    : [B, H_q, L, D] (mathematically identical to SDPA over concat([k_pre_b, k_tail]))
    """
    orig_dtype = q.dtype
    B, H_q, L, D = q.shape
    _, H_kv, P, _ = k_pre.shape
    T = int(k_tail.shape[2])
    G = H_q // H_kv

    # --- Pass 1: Shared Prefix GEMM (loads K_pre and V_pre ONCE across all B agents & G GQA heads!) ---
    # Reshape Q: [B, H_kv, G, L, D] -> transpose -> [H_kv, B*G*L, D]
    q_f = q.astype(mx.float32)
    q_g = q_f.reshape(B, H_kv, G, L, D).transpose(1, 0, 2, 3, 4).reshape(H_kv, B * G * L, D)
    kp = k_pre[0].astype(mx.float32)  # [H_kv, P, D]
    vp = v_pre[0].astype(mx.float32)  # [H_kv, P, D]

    # Single batched GEMM: [H_kv, B*G*L, D] @ [H_kv, D, P] -> [H_kv, B*G*L, P]
    s_pre = mx.matmul(q_g, kp.transpose(0, 2, 1)) * scale
    m_pre = mx.max(s_pre, axis=-1, keepdims=True)
    e_pre = mx.exp(s_pre - m_pre)
    l_pre = mx.sum(e_pre, axis=-1, keepdims=True)
    o_pre = mx.matmul(e_pre, vp)  # [H_kv, B*G*L, D]

    # Unflatten back to [B, H_kv, G, L, ...]
    m_pre = m_pre.reshape(H_kv, B, G, L, 1).transpose(1, 0, 2, 3, 4)
    l_pre = l_pre.reshape(H_kv, B, G, L, 1).transpose(1, 0, 2, 3, 4)
    o_pre = o_pre.reshape(H_kv, B, G, L, D).transpose(1, 0, 2, 3, 4)

    # --- Pass 2: Private Tail Attention ---
    q_t = q_f.reshape(B, H_kv, G, L, D)
    kt = k_tail.astype(mx.float32)[:, :, None, :, :]  # [B, H_kv, 1, T, D]
    vt = v_tail.astype(mx.float32)[:, :, None, :, :]  # [B, H_kv, 1, T, D]

    s_tail = mx.matmul(q_t, kt.transpose(0, 1, 2, 4, 3)) * scale  # [B, H_kv, G, L, T]
    if tail_mask is not None:
        tm = tail_mask.astype(mx.float32)
        if tm.ndim == 4:
            tm = tm[:, :, None, :, :]
        s_tail = s_tail + tm

    m_tail = mx.max(s_tail, axis=-1, keepdims=True)
    e_tail = mx.exp(s_tail - m_tail)
    l_tail = mx.sum(e_tail, axis=-1, keepdims=True)
    o_tail = mx.matmul(e_tail, vt)  # [B, H_kv, G, L, D]

    # --- Exact Online-Softmax (LogSumExp) Merge ---
    m_new = mx.maximum(m_pre, m_tail)
    alpha_pre = mx.exp(m_pre - m_new)
    alpha_tail = mx.exp(m_tail - m_new)
    denom = alpha_pre * l_pre + alpha_tail * l_tail
    out = (alpha_pre * o_pre + alpha_tail * o_tail) / denom
    return out.reshape(B, H_q, L, D).astype(orig_dtype)
