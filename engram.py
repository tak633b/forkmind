#!/usr/bin/env python3
"""ForkMind v0.7 Zero-Copy Engram Module (Qwen4-35B-A3B 20.5B 4-bit PLE -> Glimmer 1.5-30B).

Combines:
  1. Zero-Copy 4-bit mmap reader into Qwen4 Layer-1 PLE (10.2 GB on disk, 0 GB extra VRAM)
  2. Exact Causal UTF-8 Suffix Bridge (any recipient tokenizer -> Qwen4 N-gram hash)
  3. 54.5 MB FP16 Aligned Projection + M4-Sparse Sentinel Gate (147,295 shared anchors, 98.83% lm_head Top-1)
  4. Entropy-Gated Dynamic Injection:
       - Prefill: injects static entity knowledge into Layer 0 so Forkable Prefix KV carries it
       - Decode : scales injection smoothly by real-time GPU Shannon entropy H(p_t)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

QWEN4_DIR = Path("/Users/tak633b/models/qwen4/mlx-4bit-text")
DEFAULT_ADAPTER_PATH = Path("/Users/tak633b/projects/forkmind/adapters/qwen4_ple_glimmer15.safetensors")


def rms_norm_mx(x: mx.array, eps: float = 1e-6) -> mx.array:
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps)


def engram_gate_mx(dot: mx.array) -> mx.array:
    """Exact NemoSand M4-Sparse sentinel sigmoid gate."""
    x = mx.sign(dot) * mx.sqrt(mx.abs(dot) + 1e-6)
    return mx.sigmoid(x)


class Qwen4PLEMmapBridge:
    """Zero-copy 4-bit mmap reader for Qwen4-35B-A3B Layer-1 PLE (16 heads x 128d = 2048d)
    with self-contained Causal UTF-8 Suffix Bridge.
    """

    EOS_ID = 248044
    MULTS = [23703573157769, 20109073645365, 8052911324071]
    SIZES = [
        10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
        10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
    ]
    SHIFTS = np.arange(0, 32, 4, dtype=np.uint32)

    @staticmethod
    def _open_mm(sf_path: Path, header: dict, dstart: int, key: str):
        info = header[key]
        dt = info["dtype"]
        np_dt = {"U32": np.uint32, "F16": np.float16, "BF16": np.uint16, "F32": np.float32}[dt]
        mm = np.memmap(
            str(sf_path),
            dtype=np_dt,
            mode="r",
            offset=dstart + int(info["data_offsets"][0]),
            shape=tuple(info["shape"]),
        )
        return mm, dt

    @staticmethod
    def _to_f32(arr: np.ndarray, dt: str) -> np.ndarray:
        if dt == "BF16":
            return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
        return arr.astype(np.float32)

    def __init__(self, recipient_tok_path: str, qwen4_dir: Path = QWEN4_DIR, window_tokens: int = 8):
        self.qwen4_dir = Path(qwen4_dir)
        self.window_tokens = window_tokens
        self.q4_tok = Tokenizer.from_file(str(self.qwen4_dir / "tokenizer.json"))
        self.rec_tok = Tokenizer.from_file(recipient_tok_path)

        idx = json.loads((self.qwen4_dir / "model.safetensors.index.json").read_text())["weight_map"]
        headers: dict[str, tuple[dict, int]] = {}
        self._mmaps = []
        for h in range(16):
            kw = f"model.layers.1.ple.ple_embedding.ngram_embedding.{h}.weight"
            ks = kw.replace(".weight", ".scales")
            kb = kw.replace(".weight", ".biases")
            sf = idx[kw]
            sf_path = self.qwen4_dir / sf
            if sf not in headers:
                with open(sf_path, "rb") as f:
                    hl = struct.unpack("<Q", f.read(8))[0]
                    headers[sf] = (json.loads(f.read(hl)), 8 + hl)
            hdr, ds = headers[sf]
            w_mm, _ = self._open_mm(sf_path, hdr, ds, kw)
            s_mm, s_dt = self._open_mm(sf_path, hdr, ds, ks)
            b_mm, b_dt = self._open_mm(sf_path, hdr, ds, kb)
            self._mmaps.append((w_mm, s_mm, s_dt, b_mm, b_dt))

        # Exact GPT-2 byte-level BPE decoder for recipient tokenizer
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        u2b = {chr(c): b for b, c in zip(bs, cs)}

        vsz = self.rec_tok.get_vocab_size(with_added_tokens=True)
        special_ids = {tid for tid, a in self.rec_tok.get_added_tokens_decoder().items() if a.special}
        self._special = special_ids
        self._bytes: dict[int, bytes] = {}
        for tid in range(vsz):
            if tid in special_ids:
                self._bytes[tid] = b""
                continue
            piece = self.rec_tok.id_to_token(tid)
            if piece is not None and all(ch in u2b for ch in piece):
                self._bytes[tid] = bytes(u2b[ch] for ch in piece)
            else:
                self._bytes[tid] = self.rec_tok.decode([tid], skip_special_tokens=False).encode("utf-8", errors="ignore")

        self._dequant_cache: dict[tuple[int, int], np.ndarray] = {}
        self._dequant_cache_max = 32768

    def _dequant_row(self, h: int, rid: int) -> np.ndarray:
        key = (h, rid)
        cached = self._dequant_cache.get(key)
        if cached is not None:
            return cached
        w_mm, s_mm, s_dt, b_mm, b_dt = self._mmaps[h]
        w_u32 = np.asarray(w_mm[rid], dtype=np.uint32)
        nibbles = ((w_u32[:, None] >> self.SHIFTS[None, :]) & np.uint32(0xF)).reshape(-1).astype(np.float32)
        s = self._to_f32(np.asarray(s_mm[rid]), s_dt)
        b = self._to_f32(np.asarray(b_mm[rid]), b_dt)
        gs = 128 // len(s)
        row = nibbles * np.repeat(s, gs) + np.repeat(b, gs)
        if len(self._dequant_cache) >= self._dequant_cache_max:
            self._dequant_cache.clear()
        self._dequant_cache[key] = row
        return row

    def _dequant_rows_batch(self, h: int, rids: np.ndarray) -> np.ndarray:
        """Vectorized batch 4-bit dequantization for head `h` across unique `rids` with LRU cache."""
        uniq, inv = np.unique(rids, return_inverse=True)
        n_u = len(uniq)
        u_rows = np.empty((n_u, 128), dtype=np.float32)
        miss_pos = []
        miss_rids = []
        cache = self._dequant_cache
        for idx_u, rid_val in enumerate(uniq):
            rid_int = int(rid_val)
            c = cache.get((h, rid_int))
            if c is not None:
                u_rows[idx_u] = c
            else:
                miss_pos.append(idx_u)
                miss_rids.append(rid_int)
        if miss_rids:
            w_mm, s_mm, s_dt, b_mm, b_dt = self._mmaps[h]
            m_idx = np.asarray(miss_rids, dtype=np.int64)
            w_u32 = np.asarray(w_mm[m_idx], dtype=np.uint32)  # [M, 16]
            nibbles = ((w_u32[:, :, None] >> self.SHIFTS[None, None, :]) & np.uint32(0xF)).reshape(len(miss_rids), 128).astype(np.float32)
            s = self._to_f32(np.asarray(s_mm[m_idx]), s_dt)    # [M, n_g]
            b = self._to_f32(np.asarray(b_mm[m_idx]), b_dt)    # [M, n_g]
            gs = 128 // s.shape[1]
            deq = nibbles * np.repeat(s, gs, axis=1) + np.repeat(b, gs, axis=1)
            if len(cache) + len(miss_rids) > self._dequant_cache_max:
                cache.clear()
            for k, (idx_u, rid_int) in enumerate(zip(miss_pos, miss_rids)):
                u_rows[idx_u] = deq[k]
                cache[(h, rid_int)] = deq[k]
        return u_rows[inv]

    def _donor_suffix_ids(self, rec_ids: Sequence[int], pos: int) -> tuple[bool, list[int]]:
        cur = int(rec_ids[pos])
        if cur in self._special:
            return True, []
        start = max(0, pos - self.window_tokens + 1)
        chunks = []
        for i in range(pos, start - 1, -1):
            tid = int(rec_ids[i])
            if tid in self._special:
                break
            chunks.append(self._bytes.get(tid, b""))
        if not chunks:
            return True, []
        raw = b"".join(reversed(chunks))
        if not raw:
            return True, []
        text = raw.decode("utf-8", errors="ignore")
        if not text:
            return True, []
        dids = self.q4_tok.encode(text, add_special_tokens=False).ids
        return (len(dids) == 0), dids

    def gather_sequence(self, rec_ids: Sequence[int], tail_only: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
        """Gather [L, 2048] Qwen4 PLE rows for `rec_ids` using batch Rust tokenization + vectorized dequantization.
        If `tail_only` is set (e.g. `1` or `16` during decode/verify), computes ONLY the last `tail_only`
        positions using the preceding tokens in `rec_ids` as the causal UTF-8 context window!
        """
        T = len(rec_ids)
        L = T if tail_only is None else min(T, int(tail_only))
        start_pos = T - L
        out = np.zeros((L, 2048), dtype=np.float32)
        valid = np.zeros(L, dtype=np.bool_)

        # 1. Collect non-special UTF-8 causal windows and batch-encode in Rust (1 call instead of L!)
        js: list[int] = []
        texts: list[str] = []
        special = self._special
        bytes_map = self._bytes
        win = self.window_tokens
        for j, pos in enumerate(range(start_pos, T)):
            cur = int(rec_ids[pos])
            if cur in special:
                continue
            s0 = max(0, pos - win + 1)
            chunks = []
            for i in range(pos, s0 - 1, -1):
                tid = int(rec_ids[i])
                if tid in special:
                    break
                chunks.append(bytes_map.get(tid, b""))
            if not chunks:
                continue
            raw = b"".join(reversed(chunks))
            if not raw:
                continue
            txt = raw.decode("utf-8", errors="ignore")
            if txt:
                js.append(j)
                texts.append(txt)

        if not texts:
            return out, valid

        if len(texts) == 1:
            enc_ids = [self.q4_tok.encode(texts[0], add_special_tokens=False).ids]
        else:
            enc_ids = [e.ids for e in self.q4_tok.encode_batch(texts, add_special_tokens=False)]

        # 2. Compute 2-gram and 3-gram hashes for all valid positions
        v_js: list[int] = []
        h2_list: list[int] = []
        h3_list: list[int] = []
        m0, m1, m2 = self.MULTS
        eos = self.EOS_ID
        for j, dids in zip(js, enc_ids):
            if not dids:
                continue
            t0 = int(dids[-1])
            t1 = int(dids[-2]) if len(dids) >= 2 else eos
            t2 = int(dids[-3]) if len(dids) >= 3 else eos
            h2 = ((t0 * m0) ^ (t1 * m1)) & 0x7FFFFFFFFFFFFFFF
            h3 = (h2 ^ (t2 * m2)) & 0x7FFFFFFFFFFFFFFF
            v_js.append(j)
            h2_list.append(h2)
            h3_list.append(h3)

        if not v_js:
            return out, valid

        v_idx = np.asarray(v_js, dtype=np.int64)
        valid[v_idx] = True
        h2_arr = np.asarray(h2_list, dtype=np.int64)
        h3_arr = np.asarray(h3_list, dtype=np.int64)

        # 3. Vectorized per-head dequantization (16 NumPy ops instead of 16 * L Python calls!)
        for h in range(16):
            hv = h2_arr if h < 8 else h3_arr
            rids = hv % self.SIZES[h]
            out[v_idx, h * 128 : (h + 1) * 128] = self._dequant_rows_batch(h, rids)
        return out, valid


class _EngramLayer0Wrapper:
    """Transparent Layer-0 wrapper that injects Qwen4 PLE knowledge when `engram.active_ids` is set."""

    def __init__(self, layer0, engram: "ForkMindEngram"):
        self._layer = layer0
        self._engram = engram

    def __call__(self, *args, **kwargs):
        out = self._layer(*args, **kwargs)
        h = out[0] if isinstance(out, tuple) else out
        h_new = self._engram.maybe_inject(h)
        if isinstance(out, tuple):
            return (h_new,) + out[1:]
        return h_new

    def __getattr__(self, name):
        return getattr(self._layer, name)


class ForkMindEngram:
    """Live Zero-Copy Qwen4 PLE Engram Graft for ForkMindEngine (Glimmer 1.5-30B)."""

    def __init__(
        self,
        adapter_path: Path | str = DEFAULT_ADAPTER_PATH,
        recipient_tok_path: str = "/Users/tak633b/projects/glimmer15-upgrade/models/glimmer15-qat-mlx-4bit/tokenizer.json",
        qwen4_dir: Path = QWEN4_DIR,
        tau: float = 0.05,
        alpha_prefill: float = 0.15,
        alpha_decode_base: float = 0.05,
        alpha_decode_boost: float = 0.15,
        entropy_boost_thresh: float = 1.2,
    ):
        t0 = time.perf_counter()
        self.adapter_path = Path(adapter_path)
        w = mx.load(str(self.adapter_path))
        self.wk_t = w["wk"].T.astype(mx.float16)  # [2048, H]
        self.wv_t = w["wv"].T.astype(mx.float16)  # [2048, H]
        self.wg = w["wg"].astype(mx.float16)      # [H]
        mx.eval(self.wk_t, self.wv_t, self.wg)
        self.hidden_size = int(self.wg.shape[0])
        self.inv_sqrt_h = 1.0 / math.sqrt(float(self.hidden_size))

        self.bridge = Qwen4PLEMmapBridge(recipient_tok_path, qwen4_dir=qwen4_dir)
        self.tau = tau
        self.alpha_prefill = alpha_prefill
        self.alpha_decode_base = alpha_decode_base
        self.alpha_decode_boost = alpha_decode_boost
        self.entropy_boost_thresh = entropy_boost_thresh

        # Per-forward-pass context set by ForkMindEngine
        self._active_ids: Optional[Sequence[int]] = None
        self._active_alpha: float = 0.0
        self._is_decode: bool = False
        self.mode: str = "entropy"  # "off" | "entropy" | "always"

        self.stats = {
            "engram_tokens_seen": 0,
            "engram_tokens_fired": 0,
            "engram_entropy_boosts": 0,
            "engram_inject_ms": 0.0,
        }
        self.load_sec = time.perf_counter() - t0

    def attach(self, model) -> None:
        """Wrap `model.model.layers[0]` in-place (cleanly before DFlash-2 hooks layers 1,13,25,37,49)."""
        layers = model.model.layers
        if not isinstance(layers[0], _EngramLayer0Wrapper):
            layers[0] = _EngramLayer0Wrapper(layers[0], self)

    def set_context(self, context_ids: Optional[Sequence[int]], alpha: float = 0.0, is_decode: bool = False) -> None:
        self._active_ids = context_ids
        self._active_alpha = float(alpha)
        self._is_decode = is_decode

    def clear_context(self) -> None:
        self._active_ids = None
        self._active_alpha = 0.0

    def alpha_for_entropy(self, entropy_h: float) -> float:
        if self.mode == "off":
            return 0.0
        if self.mode == "always":
            return self.alpha_prefill
        # Dynamic entropy-gated mode: quiet when confident, boosted when uncertain!
        if entropy_h >= self.entropy_boost_thresh:
            self.stats["engram_entropy_boosts"] += 1
            scale = min(1.0, (entropy_h - self.entropy_boost_thresh) / 1.5)
            return self.alpha_decode_base + scale * (self.alpha_decode_boost - self.alpha_decode_base)
        return self.alpha_decode_base * 0.5 if entropy_h >= 0.5 else 0.0

    def maybe_inject(self, h: mx.array) -> mx.array:
        """Called automatically inside Layer 0. `h` has shape [1, L, H]."""
        if self._active_ids is None or self._active_alpha <= 0.0 or self.mode == "off":
            return h
        t0 = time.perf_counter()
        L = int(h.shape[1])
        r_np, v_np = self.bridge.gather_sequence(self._active_ids, tail_only=L)
        if not np.any(v_np):
            return h

        rows = mx.array(r_np, dtype=mx.float16)          # [L, 2048]
        val = mx.array(v_np.astype(np.float32))          # [L]
        h0 = h[0].astype(mx.float32)                     # [L, H]
        k_proj = (rows @ self.wk_t).astype(mx.float32)   # [L, H]
        dot = mx.sum((rms_norm_mx(h0) * self.wg.astype(mx.float32)[None, :]) * rms_norm_mx(k_proj), axis=-1) * self.inv_sqrt_h
        g_sp = mx.maximum(engram_gate_mx(dot) - self.tau, 0.0) * val  # [L]
        v_proj = (rows @ self.wv_t).astype(mx.float32)   # [L, H]
        delta = (self._active_alpha * g_sp[:, None] * v_proj)[None, :, :].astype(h.dtype)

        fired = int(mx.sum((g_sp > 0).astype(mx.int32)).item())
        self.stats["engram_tokens_seen"] += L
        self.stats["engram_tokens_fired"] += fired
        self.stats["engram_inject_ms"] = round(self.stats["engram_inject_ms"] + (time.perf_counter() - t0) * 1000.0, 2)
        return h + delta


def build_and_save_adapter(out_path: Path = DEFAULT_ADAPTER_PATH) -> None:
    """Build & save the 54.5 MB FP16 Qwen4 PLE -> Glimmer 1.5 adapter using exact NemoSand alignment."""
    sys.path.insert(0, "/Users/tak633b/projects/qwen4-nemosand")
    sys.path.insert(0, "/Users/tak633b/projects/dory2-nemosand/NemoSand/src")
    sys.path.insert(0, "/Users/tak633b/projects/dory2-nemosand")
    sys.path.insert(0, "/Users/tak633b/projects/glimmer15-nemosand")

    import mlx_lm
    from run_qwen4_nemosand_all import (
        GLIMMER_DIR,
        GLIMMER_LORA,
        load_qwen4_donor_weights,
        solve_alignment,
        train_sparse_gate,
    )
    from step1_glimmer_align import dequant_mlx_tensor
    from step1_lexical_align import decode_vocab_bytes
    from step2_train_gate_mlx import load_calibration_texts

    t0 = time.time()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print("[Engram Build 1/3] Loading Qwen4 & Glimmer 1.5 embeddings for 147k-anchor alignment...", flush=True)
    q4_emb, q4_out, w_k_q4, w_v_q4 = load_qwen4_donor_weights()
    q4_map = decode_vocab_bytes(str(QWEN4_DIR / "tokenizer.json"))
    gl_s1 = mx.load(f"{GLIMMER_DIR}/model-00001-of-00004.safetensors")
    gl_e_all = dequant_mlx_tensor(gl_s1, "language_model.model.embed_tokens", hidden=6656)
    gl_o_all = dequant_mlx_tensor(gl_s1, "lm_head", hidden=6656)
    w_align_gl, n_anc, ret_e, ret_o = solve_alignment(
        q4_map, q4_emb, q4_out, f"{GLIMMER_DIR}/tokenizer.json", gl_e_all, gl_o_all, "Qwen4 -> Glimmer1.5"
    )
    del gl_s1, gl_e_all, gl_o_all, q4_emb, q4_out
    mx.clear_cache()

    print("[Engram Build 2/3] Extracting Layer-0 calibration states from Glimmer 1.5 v4...", flush=True)
    train_texts, val_texts = load_calibration_texts()
    gl_model, _ = mlx_lm.load(GLIMMER_DIR, adapter_path=GLIMMER_LORA)
    bridge = Qwen4PLEMmapBridge(f"{GLIMMER_DIR}/tokenizer.json")

    def extract_gl(texts, cap=160):
        hs, rs, drms = [], [], []
        gm = gl_model.model
        for txt in texts:
            ids = bridge.rec_tok.encode(txt, add_special_tokens=False).ids[:cap]
            if len(ids) < 16:
                continue
            h = mx.fast.rms_norm(gm.embed_tokens(mx.array([ids], dtype=mx.int32)), None, gm.embed_eps)
            masks = gm._masks(h, [None] * len(gm.layers))
            h0 = gm.layers[0](h, masks[0], None)
            h1 = gm.layers[1](h0, masks[1], None)
            drms.append(float(mx.sqrt(mx.mean((h1 - h0).astype(mx.float32) ** 2)).item()))
            mx.eval(h0)
            r, v = bridge.gather_sequence(ids)
            idx = np.where(v)[0]
            if len(idx) > 0:
                hs.append(np.array(h0[0].astype(mx.float32))[idx])
                rs.append(r[idx])
        return np.concatenate(hs, 0), np.concatenate(rs, 0), float(np.mean(drms))

    x_tr, r_tr, drms_g = extract_gl(train_texts[:120])
    x_va, r_va, _ = extract_gl(val_texts)
    del gl_model
    mx.clear_cache()

    print("[Engram Build 3/3] Training M4-Sparse Sentinel Gate & saving 54.5 MB FP16 adapter...", flush=True)
    wv_raw = (w_align_gl.T @ w_v_q4).astype(np.float32)
    v_rms = float(np.sqrt(np.mean((r_tr[:2048] @ wv_raw.T) ** 2)))
    wv_g = (wv_raw * (drms_g / max(v_rms, 1e-6))).astype(np.float32)
    wk_g, wg_g = train_sparse_gate(x_tr, r_tr, x_va, r_va, w_k_q4, w_align_gl, 6656, "Q4->Glimmer")

    mx.save_safetensors(
        str(out_path),
        {
            "wk": mx.array(wk_g, dtype=mx.float16),
            "wv": mx.array(wv_g, dtype=mx.float16),
            "wg": mx.array(wg_g, dtype=mx.float16),
        },
        metadata={
            "donor": "Qwen4-35B-A3B-PLE-4bit",
            "recipient": "Glimmer-1.5-30B-v4",
            "anchors": str(n_anc),
            "lm_head_top1": f"{ret_o['top1']:.4f}",
        },
    )
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[Engram Build DONE] Saved {out_path} ({mb:.1f} MB) in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-adapter", action="store_true", help="Build and save 54.5 MB Qwen4->Glimmer1.5 adapter")
    ap.add_argument("--out", default=str(DEFAULT_ADAPTER_PATH))
    args = ap.parse_args()
    if args.build_adapter:
        build_and_save_adapter(Path(args.out))
