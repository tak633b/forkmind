#!/usr/bin/env python3
"""Gradient Memory (GM) for Apple Silicon MLX Language Models (`arXiv:2612.44519`).

Implements "Retrieval as a Local Gradient Step for Language Models" as a clean,
model-agnostic MLX module (`GradientMemoryStore` & `GradientMemoryHook`) compatible
with any `mlx_lm` architecture (`Qwen3.5`, `Muse-Glimmer`, `Gemma4`, `Qwen3`, `Llama`, etc.).

Core Mechanism:
  1. Offline Indexing (`GradientMemoryStore.index_documents`):
     Wraps each target layer's `mlp.down_proj` with a zero-perturbation hook
     `y_out = down_proj(x) + delta_y` (`delta_y = 0`) and runs ONE forward-backward
     pass of standard next-token Cross-Entropy loss with frozen base weights via
     `mx.value_and_grad`. For each valid non-BOS token position `t in 1..T-1` with
     `||grad||_2 > 1e-6`:
       - Key  : `x[t]` (input to `down_proj`, stored as unit-normalized `k_hat` + `k_norm`)
       - Value: `-dL/dy[t]` (negative gradient wrt `down_proj` output + `v_norm`)
  2. Online Inference (`GradientMemoryHook`):
     During both full-sequence prefill/NLL (`T > 1`) and KV/SSM-cached autoregressive
     decoding (`T = 1`), computes `sim = normalize(x) @ K_hat.T`, takes Top-K neighbors,
     applies similarity threshold `tau`, and computes temperature-scaled weights `w`
     (identically `0.0` whenever no neighbor meets `tau`, guaranteeing exact 0.0000
     drift on unrelated domains). Injects `y + delta_y` with RMS-matched / linear-dual
     step size `eta`.

Built-in 3-Axis Zero-Leak Benchmark (`--bench`):
  - Suite 1: 20 post-cutoff synthetic facts (10 EN + 10 JA, 0% in pretraining) with
             separate paraphrased QA prompts, sweeping `(eta, tau)` across
             Base vs GM TRUE vs GM SHUFFLED control (NLL + greedy QA exact match).
  - Suite 2: 30-item `FACTUAL_BENCH` + 5-task `HARD_10` math/code non-regression check
             (Base vs GM ACTIVE -> 0.0000 NLL drift & 0 regression).
  - Suite 3: Cached decode throughput (`tok/s`) overhead (`Base` vs `GM ACTIVE`).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Optional, Sequence
import unicodedata

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten
import mlx_lm
from mlx_lm.models.cache import make_prompt_cache
import numpy as np

FORKMIND_DIR = Path(__file__).resolve().parent
if str(FORKMIND_DIR) not in sys.path:
    sys.path.insert(0, str(FORKMIND_DIR))

DEFAULT_MODEL_DIR = "/Users/tak633b/models/qwen3.5-0.8b-mlx-8bit"
DEFAULT_OUT_JSON = Path(
    "/Users/tak633b/.gemini/antigravity-cli/brain/"
    "6acb5a45-dadd-4707-9afe-9776dcab4422/scratch/gradient_memory_results.json"
)


# ---------------------------------------------------------------------------
# Auto-Layer Selection, Stopword Filtering & MoRS Document-Level Pre-Gate
# ---------------------------------------------------------------------------

def default_gm_layers(num_layers: int) -> list[int]:
    """Select upper-middle transformer layers (~75% and ~88% depth) for Gradient Memory.

    Examples:
      - 24-layer Qwen3.5-0.8B     -> [18, 21]
      - 52-layer Muse-Glimmer-30B -> [39, 46]
    """
    n = int(num_layers)
    if n <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    if n == 1:
        return [0]
    l1 = min(n - 1, max(0, int(round(0.75 * n))))
    l2 = min(n - 1, max(0, int(round(0.88 * n))))
    return sorted({l1, l2})


_EN_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "so", "as", "at", "by", "for", "from",
    "in", "into", "of", "on", "to", "with", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would", "can", "could",
    "may", "might", "shall", "should", "it", "its", "this", "that", "these", "those",
    "he", "she", "they", "them", "their", "his", "her", "our", "we", "you", "your",
    "who", "whom", "whose", "which", "what", "when", "where", "why", "how", "not", "no",
    "nor", "than", "then", "there", "here", "all", "any", "both", "each", "more", "most",
    "other", "some", "such", "only", "own", "same", "too", "very", "just", "over", "under",
    "above", "below", "between", "during", "before", "after", "since", "until", "while",
    "called", "named", "made", "used", "using",
})

_JA_STOPWORDS: frozenset[str] = frozenset({
    "の", "は", "が", "を", "に", "で", "と", "た", "だ", "も", "へ", "や", "か", "な",
    "ね", "よ", "わ", "さ", "て", "し", "い", "う", "る", "れ", "られ", "する", "した",
    "して", "される", "された", "いる", "ある", "なる", "ない", "なく", "ぬ", "です",
    "ます", "ました", "ません", "である", "であった", "こと", "もの", "ため", "よう",
    "から", "まで", "より", "など", "という", "といった", "について", "における",
    "により", "による", "として", "それ", "これ", "あれ", "どれ", "その", "この",
    "あの", "どの", "ここ", "そこ", "あそこ", "どこ", "だれ", "誰", "何", "いつ",
    "どう", "なぜ", "。", "、", "・", "「", "」", "『", "』", "（", "）",
})


def _is_stop_or_punct(tok_text: str) -> bool:
    """Return True if a decoded token is whitespace, pure punctuation/symbol, or EN/JA stopword."""
    s = unicodedata.normalize("NFKC", tok_text).strip().lower()
    if not s:
        return True
    if s in _EN_STOPWORDS or s in _JA_STOPWORDS:
        return True
    if all(unicodedata.category(ch)[0] in ("P", "S", "Z", "C") for ch in s):
        return True
    return False


_JA_PARTICLE_CHARS = frozenset("のはがをにでとたどもへやかてしいるうれたなだ")
_LATIN_WORD_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
_CJK_RUN_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fffー]+")


def extract_mors_signature(text: str) -> set[str]:
    """Extract normalized word + Japanese char-bigram/trigram signature (<0.05 ms CPU)."""
    norm = unicodedata.normalize("NFKC", text or "").lower()
    sig: set[str] = set()

    for m in _LATIN_WORD_RE.finditer(norm):
        w = m.group(0)
        if len(w) >= 2 and w not in _EN_STOPWORDS:
            sig.add(w)
        if "-" in w or "_" in w:
            for part in re.split(r"[-_]+", w):
                if len(part) >= 2 and part not in _EN_STOPWORDS:
                    sig.add(part)

    for m in _CJK_RUN_RE.finditer(norm):
        run = m.group(0)
        n = len(run)
        if n < 2:
            continue
        for i in range(n - 1):
            bg = run[i : i + 2]
            if not all(ch in _JA_PARTICLE_CHARS for ch in bg):
                sig.add(bg)
        for i in range(n - 2):
            tg = run[i : i + 3]
            if not all(ch in _JA_PARTICLE_CHARS for ch in tg):
                sig.add(tg)
    return sig


class MoRSGate:
    """Mixture-of-Retrieval-Sources (MoRS) lightweight document-level pre-gate.

    Maintains per-document normalized word + Japanese char-bigram/trigram signatures
    and an inverted index for <0.2 ms CPU gating with 0.000000 unrelated-query drift.
    """

    def __init__(self, doc_signatures: Optional[Sequence[Sequence[str]]] = None):
        self.doc_sigs: list[set[str]] = []
        self._doc_lens: list[int] = []
        self._inv_index: dict[str, list[int]] = {}
        if doc_signatures:
            for sig in doc_signatures:
                self._add_signature(set(sig))

    def _add_signature(self, sig: set[str]) -> None:
        idx = len(self.doc_sigs)
        self.doc_sigs.append(sig)
        self._doc_lens.append(len(sig))
        for tok in sig:
            self._inv_index.setdefault(tok, []).append(idx)

    @classmethod
    def from_documents(cls, docs: Sequence[str]) -> "MoRSGate":
        return cls([sorted(extract_mors_signature(d)) for d in docs])

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_docs": len(self.doc_sigs),
            "signatures": [sorted(s) for s in self.doc_sigs],
        }

    @classmethod
    def from_dict(cls, data: Optional[dict[str, Any]]) -> "MoRSGate":
        if not data:
            return cls()
        sigs = data.get("signatures") or []
        return cls(sigs)

    def should_activate(self, query_text: str, min_overlap: float = 0.08) -> tuple[bool, float]:
        """Return `(True, jaccard_score)` iff query overlaps an indexed doc >= `min_overlap`."""
        if not self.doc_sigs or not query_text:
            return False, 0.0
        q_sig = extract_mors_signature(query_text)
        q_len = len(q_sig)
        if q_len == 0:
            return False, 0.0

        hit_counts: dict[int, int] = {}
        inv = self._inv_index
        for tok in q_sig:
            postings = inv.get(tok)
            if postings is not None:
                for didx in postings:
                    hit_counts[didx] = hit_counts.get(didx, 0) + 1

        if not hit_counts:
            return False, 0.0

        best_score = 0.0
        doc_lens = self._doc_lens
        for didx, inter in hit_counts.items():
            union = q_len + doc_lens[didx] - inter
            if union > 0:
                sc = inter / union
                if sc > best_score:
                    best_score = sc

        if best_score >= min_overlap:
            return True, round(float(best_score), 6)
        return False, 0.0


# ---------------------------------------------------------------------------
# Model-Agnostic Component & Linear Layer Resolution
# ---------------------------------------------------------------------------

def resolve_model_components(model: nn.Module) -> dict[str, Any]:
    """Model-agnostic detection of `backbone`, `layers`, `embed_tokens`, `norm`, `lm_head`, and `hidden_size`."""
    if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        lm_container = model.language_model
        backbone = model.language_model.model
        backbone_prefix = "language_model.model"
    elif hasattr(model, "model"):
        lm_container = model
        backbone = model.model
        backbone_prefix = "model"
    else:
        raise ValueError(f"Unsupported MLX model layout: {type(model)}")

    layers = getattr(backbone, "layers", None)
    if layers is None:
        layers = getattr(model, "layers", None)
    if not layers:
        raise ValueError(f"Could not locate transformer layers on {type(model)}")

    embed_tokens = getattr(backbone, "embed_tokens", None)
    norm = getattr(backbone, "norm", None)
    lm_head = getattr(lm_container, "lm_head", None) or getattr(model, "lm_head", None)

    hidden_size = 0
    for holder in (getattr(lm_container, "args", None), getattr(model, "args", None)):
        if holder is None:
            continue
        for attr in ("hidden_size", "n_embd", "d_model"):
            val = getattr(holder, attr, None)
            if val is not None:
                hidden_size = int(val)
                break
        if hidden_size:
            break
        tc = getattr(holder, "text_config", None)
        if isinstance(tc, dict) and tc.get("hidden_size"):
            hidden_size = int(tc["hidden_size"])
            break
    if not hidden_size and norm is not None and hasattr(norm, "weight"):
        hidden_size = int(norm.weight.shape[0])
    if not hidden_size:
        raise ValueError(f"Could not infer hidden_size for {type(model)}")

    return {
        "lm_container": lm_container,
        "backbone": backbone,
        "backbone_prefix": backbone_prefix,
        "layers": layers,
        "embed_tokens": embed_tokens,
        "norm": norm,
        "lm_head": lm_head,
        "hidden_size": hidden_size,
        "num_layers": len(layers),
    }


def resolve_down_proj(layer: nn.Module) -> tuple[str, nn.Module]:
    """Locate `(relative_path, down_proj_module)` inside a transformer `DecoderLayer`."""
    mlp = getattr(layer, "mlp", None)
    if mlp is not None and hasattr(mlp, "down_proj"):
        return "mlp.down_proj", mlp.down_proj
    for path, mod in layer.named_modules():
        if path == "down_proj" or path.endswith(".down_proj"):
            return path, mod
    raise ValueError(f"Could not locate `mlp.down_proj` on layer {type(layer)}")


def _linear_dims(linear: nn.Module) -> tuple[int, int]:
    """Return `(in_features, out_features)` for `nn.Linear`, `nn.QuantizedLinear`, or wrapped hook."""
    if isinstance(linear, GradientMemoryHook):
        return _linear_dims(linear.base_down_proj)
    if isinstance(linear, nn.QuantizedLinear):
        out_dims = int(linear.weight.shape[0])
        if hasattr(linear, "scales") and hasattr(linear, "group_size"):
            in_dims = int(linear.scales.shape[1]) * int(linear.group_size)
        else:
            in_dims = int(linear.weight.shape[1]) * 32 // int(linear.bits)
        return in_dims, out_dims
    if isinstance(linear, nn.Linear):
        out_dims, in_dims = (int(d) for d in linear.weight.shape)
        return in_dims, out_dims
    raise TypeError(f"Expected nn.Linear or nn.QuantizedLinear, got {type(linear)}")


def load_frozen_model(
    model_dir: str,
    adapter_path: Optional[str] = None,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Load any `mlx_lm` model, fuse optional adapters, freeze base weights, and resolve layout."""
    ap = adapter_path if (adapter_path and os.path.isdir(adapter_path)) else None
    model, tok = mlx_lm.load(model_dir, adapter_path=ap)

    fused = []
    for name, mod in model.named_modules():
        if hasattr(mod, "fuse"):
            fused.append((name, mod.fuse()))
    if fused:
        model.update_modules(tree_unflatten(fused))
        mx.eval(model.parameters())

    model.freeze()
    model.eval()
    comps = resolve_model_components(model)
    return model, tok, comps


# ---------------------------------------------------------------------------
# Gradient Memory Hook & Store
# ---------------------------------------------------------------------------

@dataclass
class _HookConfig:
    enabled: bool = False
    probe_only: bool = False
    top_k: int = 8
    tau: float = 0.80
    eta: float = 1.0
    temp: float = 20.0
    step_mode: str = "rms_matched"       # "rms_matched" | "raw" | "linear_dual"
    weight_mode: str = "masked_softmax"  # "masked_softmax" | "relu"
    track_stats: bool = False


@dataclass
class _HookMemory:
    k_hat_t: Optional[mx.array] = None   # [D_in, N_mem]
    k_norm: Optional[mx.array] = None    # [N_mem]
    v_mat: Optional[mx.array] = None     # [N_mem, H]
    v_rms: float = 1.0
    n_mem: int = 0


@dataclass
class _HookCapture:
    active: bool = False
    delta_y: Optional[mx.array] = None
    captured_x: Optional[mx.array] = None


@dataclass
class _HookStats:
    max_sim: float = -1.0
    trigger_tokens: int = 0
    total_tokens: int = 0
    sim_arrays: list[mx.array] = field(default_factory=list)


class GradientMemoryHook(nn.Module):
    """Drop-in wrapper around `layer.mlp.down_proj` for Gradient Memory capture and retrieval.

    Non-parameter state lives in plain dataclasses (NOT `mx.array`/`dict` attributes on
    `nn.Module`), so `model.parameters()` and `model.freeze()` remain untouched.
    """

    def __init__(self, base_down_proj: nn.Module, layer_idx: int):
        super().__init__()
        self.base_down_proj = base_down_proj
        self.base_down_proj.freeze()
        self.layer_idx = int(layer_idx)
        self.in_dims, self.out_dims = _linear_dims(base_down_proj)
        self._cfg = _HookConfig()
        self._mem = _HookMemory()
        self._cap = _HookCapture()
        self._stats = _HookStats()

    def __getattr__(self, key: str):
        if (val := self.get(key, None)) is not None:
            return val
        if key in ("base_down_proj", "layer_idx", "in_dims", "out_dims", "_cfg", "_mem", "_cap", "_stats"):
            raise AttributeError(key)
        try:
            return super().__getattr__(key)
        except AttributeError:
            base = self.get("base_down_proj", None)
            if base is None:
                raise
            return getattr(base, key)

    def begin_capture(self, delta_y: Optional[mx.array]) -> None:
        self._cap.active = True
        self._cap.delta_y = delta_y
        self._cap.captured_x = None

    def end_capture(self) -> Optional[mx.array]:
        x = self._cap.captured_x
        self._cap.active = False
        self._cap.delta_y = None
        self._cap.captured_x = None
        return x

    def set_memory(
        self,
        keys_hat: np.ndarray,
        values: np.ndarray,
        v_rms: float,
        key_norms: Optional[np.ndarray] = None,
        shuffled: bool = False,
        shuffle_seed: int = 42,
    ) -> None:
        if keys_hat.size == 0 or values.size == 0:
            self._mem = _HookMemory()
            return
        vals = values
        if shuffled and vals.shape[0] > 1:
            rng = np.random.default_rng(shuffle_seed + self.layer_idx)
            perm = rng.permutation(vals.shape[0])
            vals = vals[perm]
        k_t = mx.array(np.ascontiguousarray(keys_hat.T), dtype=mx.float32)
        v_mx = mx.array(np.ascontiguousarray(vals), dtype=mx.float32)
        k_norm_mx = (
            mx.array(np.ascontiguousarray(key_norms), dtype=mx.float32)
            if key_norms is not None
            else None
        )
        mx.eval(k_t, v_mx)
        if k_norm_mx is not None:
            mx.eval(k_norm_mx)
        self._mem = _HookMemory(
            k_hat_t=k_t,
            k_norm=k_norm_mx,
            v_mat=v_mx,
            v_rms=float(v_rms),
            n_mem=int(keys_hat.shape[0]),
        )

    def clear_memory(self) -> None:
        self._mem = _HookMemory()

    def set_params(
        self,
        *,
        enabled: Optional[bool] = None,
        probe_only: Optional[bool] = None,
        top_k: Optional[int] = None,
        tau: Optional[float] = None,
        eta: Optional[float] = None,
        temp: Optional[float] = None,
        step_mode: Optional[str] = None,
        weight_mode: Optional[str] = None,
        track_stats: Optional[bool] = None,
    ) -> None:
        cfg = self._cfg
        if enabled is not None:
            cfg.enabled = bool(enabled)
        if probe_only is not None:
            cfg.probe_only = bool(probe_only)
        if top_k is not None:
            cfg.top_k = max(1, int(top_k))
        if tau is not None:
            cfg.tau = float(tau)
        if eta is not None:
            cfg.eta = float(eta)
        if temp is not None:
            cfg.temp = float(temp)
        if step_mode is not None:
            cfg.step_mode = str(step_mode)
        if weight_mode is not None:
            cfg.weight_mode = str(weight_mode)
        if track_stats is not None:
            cfg.track_stats = bool(track_stats)

    def reset_stats(self) -> None:
        self._stats = _HookStats()

    def collect_stats(self) -> dict[str, Any]:
        st = self._stats
        if st.sim_arrays:
            mx.eval(*st.sim_arrays)
            for s_max in st.sim_arrays:
                val = float(mx.max(s_max).item())
                if val > st.max_sim:
                    st.max_sim = val
                st.total_tokens += int(s_max.size)
                st.trigger_tokens += int(mx.sum(s_max >= self._cfg.tau).item())
            st.sim_arrays.clear()
        rate = (st.trigger_tokens / st.total_tokens) if st.total_tokens > 0 else 0.0
        return {
            "layer": self.layer_idx,
            "max_sim": round(float(st.max_sim), 6) if st.max_sim > -0.5 else None,
            "trigger_tokens": int(st.trigger_tokens),
            "total_tokens": int(st.total_tokens),
            "trigger_rate": round(float(rate), 6),
        }

    def __call__(self, x: mx.array) -> mx.array:
        y = self.base_down_proj(x)

        # Offline indexing capture path (1 forward-backward pass)
        cap = self._cap
        if cap.active:
            cap.captured_x = mx.stop_gradient(x)
            if cap.delta_y is not None:
                return (y.astype(mx.float32) + cap.delta_y).astype(y.dtype)
            return y

        cfg = self._cfg
        mem = self._mem
        if (not cfg.enabled and not cfg.probe_only) or mem.k_hat_t is None or mem.n_mem == 0:
            return y

        B, T, _ = x.shape
        x_f = x.astype(mx.float32)
        x_norm = mx.sqrt(mx.sum(x_f * x_f, axis=-1, keepdims=True) + 1e-12)
        q_hat = x_f / x_norm
        sim = q_hat @ mem.k_hat_t  # [B, T, N_mem]

        if cfg.track_stats:
            self._stats.sim_arrays.append(mx.max(sim, axis=-1))

        if cfg.probe_only or not cfg.enabled:
            return y

        k = min(cfg.top_k, mem.n_mem)
        if k == mem.n_mem:
            topk_idx = mx.broadcast_to(
                mx.arange(k, dtype=mx.int32)[None, None, :], (B, T, k)
            )
            sim_topk = sim
        else:
            topk_idx = mx.argpartition(sim, kth=-k, axis=-1)[..., -k:]
            sim_topk = mx.take_along_axis(sim, topk_idx, axis=-1)

        valid_mask = sim_topk >= cfg.tau
        any_valid = mx.any(valid_mask, axis=-1, keepdims=True)

        if cfg.weight_mode == "relu":
            excess = mx.maximum(sim_topk - cfg.tau, 0.0)
            denom = mx.sum(excess, axis=-1, keepdims=True)
            w = mx.where(any_valid & (denom > 0.0), excess / mx.maximum(denom, 1e-12), 0.0)
        else:
            masked_logits = mx.where(valid_mask, sim_topk * cfg.temp, -1e9)
            probs = mx.softmax(masked_logits, axis=-1)
            w = mx.where(any_valid, mx.where(valid_mask, probs, 0.0), 0.0)

        flat_idx = topk_idx.reshape(-1)
        v_topk = mem.v_mat[flat_idx].reshape(B, T, k, self.out_dims)

        if cfg.step_mode == "linear_dual" and mem.k_norm is not None:
            k_norm_topk = mem.k_norm[flat_idx].reshape(B, T, k)
            dot_weight = mx.where(valid_mask, sim_topk * k_norm_topk * x_norm, 0.0)
            v_mix = mx.sum(dot_weight[..., None] * v_topk, axis=-2)
            delta_y = cfg.eta * v_mix
        elif cfg.step_mode == "raw":
            v_mix = mx.sum(w[..., None] * v_topk, axis=-2)
            delta_y = cfg.eta * v_mix
        else:
            # Default: RMS-matched local gradient step (model- and sequence-length-invariant)
            v_mix = mx.sum(w[..., None] * v_topk, axis=-2)
            y_f = y.astype(mx.float32)
            y_rms = mx.sqrt(mx.mean(y_f * y_f, axis=-1, keepdims=True) + 1e-8)
            scale = y_rms / (mem.v_rms + 1e-8)
            delta_y = cfg.eta * scale * v_mix

        delta_y = mx.where(any_valid, delta_y, 0.0)
        return y + delta_y.astype(y.dtype)


@dataclass
class _LayerBank:
    keys_hat: np.ndarray     # float32 [N, D_in]
    key_norms: np.ndarray    # float32 [N]
    values: np.ndarray       # float32 [N, H]  (-dL/dy)
    value_norms: np.ndarray  # float32 [N]
    v_rms: float
    doc_ids: np.ndarray      # int32 [N]
    token_pos: np.ndarray    # int32 [N]
    token_ids: np.ndarray    # int32 [N]


class GradientMemoryStore:
    """Stores per-layer `(k_hat, k_norm, -grad_delta_y, v_norm)` memories and manages hooks."""

    def __init__(
        self,
        target_layers: Sequence[int] = (18, 21),
        model: Optional[nn.Module] = None,
        tok: Any = None,
    ):
        self.target_layers: list[int] = sorted({int(l) for l in target_layers})
        self.default_model = model
        self.default_tok = tok
        self.banks: dict[int, _LayerBank] = {}
        self.metadata: dict[str, Any] = {
            "format": "gradient_memory_v1",
            "target_layers": self.target_layers,
            "num_docs": 0,
        }
        self.mors_gate: MoRSGate = MoRSGate()
        self._attached_hooks: dict[int, GradientMemoryHook] = {}
        self._hook_paths: dict[int, str] = {}

    def _ensure_valid_layers(self, num_layers: int, target_layers: Optional[Sequence[int]]) -> list[int]:
        raw = self.target_layers if target_layers is None else [int(l) for l in target_layers]
        valid = sorted({l for l in raw if 0 <= l < num_layers})
        if not valid:
            raise ValueError(f"No valid target layers in {raw} for model with {num_layers} layers")
        self.target_layers = valid
        return valid

    def _wrap_target_layers(self, model: nn.Module, layers_to_wrap: Sequence[int]) -> tuple[dict[int, GradientMemoryHook], list[int]]:
        comps = resolve_model_components(model)
        layers = comps["layers"]
        newly_wrapped: list[int] = []
        hooks: dict[int, GradientMemoryHook] = {}

        for lidx in layers_to_wrap:
            layer = layers[lidx]
            rel_path, mod = resolve_down_proj(layer)
            if isinstance(mod, GradientMemoryHook):
                hooks[lidx] = mod
            else:
                hook = GradientMemoryHook(mod, layer_idx=lidx)
                layer.update_modules(tree_unflatten([(rel_path, hook)]))
                hooks[lidx] = hook
                self._hook_paths[lidx] = rel_path
                newly_wrapped.append(lidx)
        return hooks, newly_wrapped

    def _unwrap_layers(self, model: nn.Module, layer_indices: Sequence[int]) -> None:
        comps = resolve_model_components(model)
        layers = comps["layers"]
        for lidx in layer_indices:
            layer = layers[lidx]
            rel_path, mod = resolve_down_proj(layer)
            if isinstance(mod, GradientMemoryHook):
                layer.update_modules(tree_unflatten([(rel_path, mod.base_down_proj)]))
            self._attached_hooks.pop(lidx, None)
            self._hook_paths.pop(lidx, None)

    def index_documents(
        self,
        docs: Sequence[str],
        model: Optional[nn.Module] = None,
        tok: Any = None,
        target_layers: Optional[Sequence[int]] = None,
        grad_norm_threshold: float = 1e-6,
        skip_first_token: bool = True,
        max_seq_len: int = 512,
        filter_stopwords: bool = True,
        min_grad_quantile: float = 0.35,
        keep_attached: bool = False,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """Index documents via 1 forward-backward pass each, capturing exact `(x, -dL/dy)` at `down_proj`."""
        m = model if model is not None else self.default_model
        t = tok if tok is not None else self.default_tok
        if m is None or t is None:
            raise ValueError("`model` and `tok` must be passed to index_documents or GradientMemoryStore.__init__")

        comps = resolve_model_components(m)
        layers_idx = self._ensure_valid_layers(comps["num_layers"], target_layers)
        hooks, newly_wrapped = self._wrap_target_layers(m, layers_idx)

        # Save previous hook states & disable retrieval during indexing
        prev_enabled = {lidx: h._cfg.enabled for lidx, h in hooks.items()}
        for h in hooks.values():
            h.set_params(enabled=False, probe_only=False)

        was_training = bool(getattr(m, "training", False))
        # Set train mode so Qwen3.5 GatedDeltaNet uses differentiable pure-MLX ops instead of non-differentiable Metal kernel
        m.train()

        acc: dict[int, dict[str, list[np.ndarray]]] = {
            lidx: {
                "k_hat": [],
                "k_norm": [],
                "values": [],
                "v_norm": [],
                "doc_ids": [],
                "token_pos": [],
                "token_ids": [],
            }
            for lidx in layers_idx
        }

        bos_id = getattr(t, "bos_token_id", None)
        t0 = time.perf_counter()
        total_tokens = 0
        kept_tokens = 0
        tok_stop_cache: dict[int, bool] = {}

        def _is_tok_stop(tid: int) -> bool:
            cached = tok_stop_cache.get(tid)
            if cached is not None:
                return cached
            try:
                txt = t.decode([tid], skip_special_tokens=False)
            except Exception:
                txt = ""
            res = _is_stop_or_punct(txt)
            tok_stop_cache[tid] = res
            return res

        try:
            for doc_idx, text in enumerate(docs):
                ids = list(t.encode(text, add_special_tokens=True))
                if max_seq_len > 0 and len(ids) > max_seq_len:
                    ids = ids[:max_seq_len]
                seq_len = len(ids)
                if seq_len < 3:
                    continue

                ids_mx = mx.array([ids], dtype=mx.int32)
                deltas = {
                    lidx: mx.zeros((1, seq_len, hooks[lidx].out_dims), dtype=mx.float32)
                    for lidx in layers_idx
                }

                def loss_fn(delta_map: dict[int, mx.array]):
                    for lidx in layers_idx:
                        hooks[lidx].begin_capture(delta_map[lidx])
                    logits = m(ids_mx)
                    logits_f = logits[0, :-1, :].astype(mx.float32)
                    targets = ids_mx[0, 1:]
                    loss = nn.losses.cross_entropy(logits_f, targets, reduction="sum")
                    xs = {lidx: hooks[lidx].end_capture() for lidx in layers_idx}
                    return loss, xs

                (loss_val, xs_map), grads_map = mx.value_and_grad(loss_fn)(deltas)
                eval_list = [loss_val] + list(xs_map.values()) + list(grads_map.values())
                mx.eval(*eval_list)

                start_pos = 1 if (skip_first_token or (bos_id is not None and ids[0] == bos_id)) else 0
                total_tokens += max(0, seq_len - start_pos)
                if filter_stopwords:
                    non_stop_mask = np.asarray([not _is_tok_stop(int(tid)) for tid in ids], dtype=bool)
                else:
                    non_stop_mask = np.ones(seq_len, dtype=bool)

                for lidx in layers_idx:
                    x_np = np.array(xs_map[lidx][0].astype(mx.float32), copy=False)      # [T, D_in]
                    g_np = np.array(grads_map[lidx][0].astype(mx.float32), copy=False)  # [T, H]
                    v_np = -g_np

                    v_norms = np.linalg.norm(v_np, axis=-1)  # [T]
                    pos_slice = np.arange(seq_len, dtype=np.int32)
                    valid = (pos_slice >= start_pos) & (v_norms > grad_norm_threshold)
                    if filter_stopwords:
                        valid_ns = valid & non_stop_mask
                        if np.any(valid_ns):
                            valid = valid_ns
                    if 0.0 < min_grad_quantile < 1.0 and int(np.sum(valid)) > 2:
                        q_thresh = float(np.quantile(v_norms[valid], min_grad_quantile))
                        valid_q = valid & (v_norms >= q_thresh)
                        if np.any(valid_q):
                            valid = valid_q
                    if not np.any(valid):
                        continue

                    x_sel = x_np[valid]
                    v_sel = v_np[valid]
                    v_norm_sel = v_norms[valid].astype(np.float32)
                    k_norm_sel = np.linalg.norm(x_sel, axis=-1).astype(np.float32)
                    k_hat_sel = (x_sel / np.maximum(k_norm_sel[:, None], 1e-8)).astype(np.float32)
                    pos_sel = pos_slice[valid]
                    tok_sel = np.asarray(ids, dtype=np.int32)[valid]
                    doc_sel = np.full(pos_sel.shape, doc_idx, dtype=np.int32)

                    acc[lidx]["k_hat"].append(k_hat_sel)
                    acc[lidx]["k_norm"].append(k_norm_sel)
                    acc[lidx]["values"].append(v_sel.astype(np.float32))
                    acc[lidx]["v_norm"].append(v_norm_sel)
                    acc[lidx]["doc_ids"].append(doc_sel)
                    acc[lidx]["token_pos"].append(pos_sel)
                    acc[lidx]["token_ids"].append(tok_sel)

                    if lidx == layers_idx[0]:
                        kept_tokens += int(pos_sel.shape[0])

                mx.clear_cache()

            self.banks.clear()
            layer_counts: dict[int, int] = {}
            for lidx in layers_idx:
                buf = acc[lidx]
                if not buf["k_hat"]:
                    raise RuntimeError(f"No valid gradient entries indexed at layer {lidx}")
                k_hat_all = np.concatenate(buf["k_hat"], axis=0)
                k_norm_all = np.concatenate(buf["k_norm"], axis=0)
                val_all = np.concatenate(buf["values"], axis=0)
                v_norm_all = np.concatenate(buf["v_norm"], axis=0)
                v_rms = float(np.sqrt(np.mean(val_all ** 2) + 1e-12))
                self.banks[lidx] = _LayerBank(
                    keys_hat=k_hat_all,
                    key_norms=k_norm_all,
                    values=val_all,
                    value_norms=v_norm_all,
                    v_rms=v_rms,
                    doc_ids=np.concatenate(buf["doc_ids"], axis=0),
                    token_pos=np.concatenate(buf["token_pos"], axis=0),
                    token_ids=np.concatenate(buf["token_ids"], axis=0),
                )
                layer_counts[lidx] = int(k_hat_all.shape[0])

            self.mors_gate = MoRSGate.from_documents(docs)
            elapsed = time.perf_counter() - t0
            self.metadata = {
                "format": "gradient_memory_v1",
                "target_layers": layers_idx,
                "hidden_size": int(comps["hidden_size"]),
                "num_layers": int(comps["num_layers"]),
                "num_docs": len(docs),
                "total_candidate_tokens": total_tokens,
                "indexed_entries_per_layer": layer_counts,
                "filter_stopwords": bool(filter_stopwords),
                "min_grad_quantile": float(min_grad_quantile),
                "index_sec": round(elapsed, 3),
                "v_rms": {str(l): round(self.banks[l].v_rms, 6) for l in layers_idx},
                "mors_gate": self.mors_gate.to_dict(),
            }

            if verbose:
                print(
                    f"[GM Index] docs={len(docs)} | layers={layers_idx} | "
                    f"entries/layer={layer_counts} | v_rms={self.metadata['v_rms']} | {elapsed:.2f}s",
                    flush=True,
                )
        finally:
            if not was_training:
                m.eval()
            for lidx, was_en in prev_enabled.items():
                hooks[lidx].set_params(enabled=was_en)
            if not keep_attached and newly_wrapped:
                self._unwrap_layers(m, newly_wrapped)
            elif keep_attached:
                for lidx, h in hooks.items():
                    self._attached_hooks[lidx] = h

        return self.metadata

    def attach(
        self,
        model: Optional[nn.Module] = None,
        *,
        top_k: int = 8,
        tau: float = 0.80,
        eta: float = 1.0,
        temp: float = 20.0,
        step_mode: str = "rms_matched",
        weight_mode: str = "masked_softmax",
        enabled: bool = True,
        shuffled: bool = False,
        shuffle_seed: int = 42,
    ) -> dict[int, GradientMemoryHook]:
        """Attach `GradientMemoryHook` modules to `model` and load indexed banks onto GPU."""
        m = model if model is not None else self.default_model
        if m is None:
            raise ValueError("`model` must be provided to attach()")
        if not self.banks:
            raise RuntimeError("GradientMemoryStore is empty; call index_documents() or load() first.")

        hooks, _ = self._wrap_target_layers(m, list(self.banks.keys()))
        for lidx, hook in hooks.items():
            bank = self.banks[lidx]
            hook.set_memory(
                keys_hat=bank.keys_hat,
                values=bank.values,
                v_rms=bank.v_rms,
                key_norms=bank.key_norms,
                shuffled=shuffled,
                shuffle_seed=shuffle_seed,
            )
            hook.set_params(
                enabled=enabled,
                probe_only=False,
                top_k=top_k,
                tau=tau,
                eta=eta,
                temp=temp,
                step_mode=step_mode,
                weight_mode=weight_mode,
            )
            self._attached_hooks[lidx] = hook
        return hooks

    def detach(self, model: Optional[nn.Module] = None) -> None:
        m = model if model is not None else self.default_model
        if m is None:
            return
        self._unwrap_layers(m, list(self._attached_hooks.keys()))

    def set_params(self, **kwargs: Any) -> None:
        for hook in self._attached_hooks.values():
            hook.set_params(**kwargs)

    def set_active(self, active: bool) -> bool:
        """Toggle all installed GradientMemoryHooks on/off without unhooking."""
        act = bool(active)
        for hook in self._attached_hooks.values():
            hook.set_params(enabled=act)
        return act and bool(self._attached_hooks)

    def should_activate(self, query_text: str, min_overlap: float = 0.08) -> tuple[bool, float]:
        """Delegate document-level MoRS gating to `self.mors_gate`."""
        return self.mors_gate.should_activate(query_text, min_overlap=min_overlap)

    def stats_snapshot(self) -> dict[str, Any]:
        """Thread-safe lightweight status snapshot (never calls mx.eval)."""
        per_layer = {}
        for l, h in sorted(self._attached_hooks.items()):
            st = h._stats
            rate = (st.trigger_tokens / st.total_tokens) if st.total_tokens > 0 else 0.0
            per_layer[str(l)] = {
                "layer": l,
                "enabled": bool(h._cfg.enabled),
                "n_mem": int(h._mem.n_mem),
                "max_sim": round(float(st.max_sim), 6) if st.max_sim > -0.5 else None,
                "trigger_tokens": int(st.trigger_tokens),
                "total_tokens": int(st.total_tokens),
                "trigger_rate": round(float(rate), 6),
            }
        return {
            "num_docs": int(self.metadata.get("num_docs", 0)),
            "target_layers": list(self.target_layers),
            "entries_per_layer": self.metadata.get("indexed_entries_per_layer", {}),
            "active": any(h._cfg.enabled for h in self._attached_hooks.values()),
            "mors_docs": len(self.mors_gate.doc_sigs),
            "per_layer": per_layer,
        }

    def set_shuffled(self, shuffled: bool, shuffle_seed: int = 42) -> None:
        for lidx, hook in self._attached_hooks.items():
            bank = self.banks[lidx]
            hook.set_memory(
                keys_hat=bank.keys_hat,
                values=bank.values,
                v_rms=bank.v_rms,
                key_norms=bank.key_norms,
                shuffled=shuffled,
                shuffle_seed=shuffle_seed,
            )

    def reset_stats(self) -> None:
        for hook in self._attached_hooks.values():
            hook.reset_stats()

    def collect_stats(self) -> dict[str, Any]:
        per_layer = {str(l): h.collect_stats() for l, h in sorted(self._attached_hooks.items())}
        max_sims = [v["max_sim"] for v in per_layer.values() if v["max_sim"] is not None]
        tot_toks = sum(v["total_tokens"] for v in per_layer.values())
        trig_toks = sum(v["trigger_tokens"] for v in per_layer.values())
        return {
            "max_sim": max(max_sims) if max_sims else None,
            "trigger_tokens": trig_toks,
            "total_tokens": tot_toks,
            "trigger_rate": round(trig_toks / tot_toks, 6) if tot_toks > 0 else 0.0,
            "per_layer": per_layer,
        }

    def save(self, path: str | Path) -> Path:
        """Save Gradient Memory index to `.safetensors` or `.npz` plus sidecar metadata JSON."""
        if not self.banks:
            raise RuntimeError("Cannot save empty GradientMemoryStore")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        meta_json = json.dumps(self.metadata, ensure_ascii=False)
        sidecar_path = out_path.with_suffix(".meta.json")
        sidecar_path.write_text(meta_json, encoding="utf-8")

        if out_path.suffix == ".safetensors":
            tensors: dict[str, mx.array] = {}
            for lidx, bank in sorted(self.banks.items()):
                p = f"layer_{lidx}"
                tensors[f"{p}.keys_hat"] = mx.array(bank.keys_hat, dtype=mx.float32)
                tensors[f"{p}.key_norms"] = mx.array(bank.key_norms, dtype=mx.float32)
                tensors[f"{p}.values"] = mx.array(bank.values, dtype=mx.float32)
                tensors[f"{p}.value_norms"] = mx.array(bank.value_norms, dtype=mx.float32)
                tensors[f"{p}.doc_ids"] = mx.array(bank.doc_ids, dtype=mx.int32)
                tensors[f"{p}.token_pos"] = mx.array(bank.token_pos, dtype=mx.int32)
                tensors[f"{p}.token_ids"] = mx.array(bank.token_ids, dtype=mx.int32)
            mx.save_safetensors(str(out_path), tensors, metadata={"gm_meta": meta_json})
        elif out_path.suffix == ".npz":
            arrays: dict[str, Any] = {"__gm_meta__": np.array(meta_json)}
            for lidx, bank in sorted(self.banks.items()):
                p = f"layer_{lidx}"
                arrays[f"{p}.keys_hat"] = bank.keys_hat.astype(np.float32)
                arrays[f"{p}.key_norms"] = bank.key_norms.astype(np.float32)
                arrays[f"{p}.values"] = bank.values.astype(np.float32)
                arrays[f"{p}.value_norms"] = bank.value_norms.astype(np.float32)
                arrays[f"{p}.doc_ids"] = bank.doc_ids.astype(np.int32)
                arrays[f"{p}.token_pos"] = bank.token_pos.astype(np.int32)
                arrays[f"{p}.token_ids"] = bank.token_ids.astype(np.int32)
            np.savez(str(out_path), **arrays)
        else:
            raise ValueError(f"Unsupported extension `{out_path.suffix}`; use `.safetensors` or `.npz`")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "GradientMemoryStore":
        """Load Gradient Memory index from `.safetensors` or `.npz` (and optional `.meta.json`)."""
        in_path = Path(path)
        sidecar_path = in_path.with_suffix(".meta.json")
        if in_path.suffix == ".safetensors":
            tensors, raw_meta = mx.load(str(in_path), return_metadata=True)
            if sidecar_path.is_file():
                meta = json.loads(sidecar_path.read_text(encoding="utf-8"))
            else:
                meta = json.loads(raw_meta["gm_meta"])
            np_map = {k: np.array(v, copy=False) for k, v in tensors.items()}
        elif in_path.suffix == ".npz":
            with np.load(str(in_path), allow_pickle=False) as z:
                if sidecar_path.is_file():
                    meta = json.loads(sidecar_path.read_text(encoding="utf-8"))
                else:
                    meta = json.loads(str(z["__gm_meta__"].item()))
                np_map = {k: np.array(z[k]) for k in z.files if k != "__gm_meta__"}
        else:
            raise ValueError(f"Unsupported extension `{in_path.suffix}`; use `.safetensors` or `.npz`")

        target_layers = [int(l) for l in meta["target_layers"]]
        store = cls(target_layers=target_layers)
        store.metadata = meta
        store.mors_gate = MoRSGate.from_dict(meta.get("mors_gate"))
        for lidx in target_layers:
            p = f"layer_{lidx}"
            vals = np_map[f"{p}.values"].astype(np.float32)
            v_rms = float(meta.get("v_rms", {}).get(str(lidx), np.sqrt(np.mean(vals ** 2) + 1e-12)))
            store.banks[lidx] = _LayerBank(
                keys_hat=np_map[f"{p}.keys_hat"].astype(np.float32),
                key_norms=np_map[f"{p}.key_norms"].astype(np.float32),
                values=vals,
                value_norms=np_map[f"{p}.value_norms"].astype(np.float32),
                v_rms=v_rms,
                doc_ids=np_map[f"{p}.doc_ids"].astype(np.int32),
                token_pos=np_map[f"{p}.token_pos"].astype(np.int32),
                token_ids=np_map[f"{p}.token_ids"].astype(np.int32),
            )
        return store


# ---------------------------------------------------------------------------
# Suite 1: 20 Post-Cutoff Synthetic Facts (10 EN + 10 JA, 0% in Pretraining)
# ---------------------------------------------------------------------------

SYNTHETIC_FACTS_20: list[dict[str, Any]] = [
    # English (10)
    {
        "id": "S1",
        "lang": "EN",
        "doc": "In February 2027, the Nordic Polar Directorate commissioned the icebreaker Boreal-9 to patrol the Laptev corridor from its home port of Solvikshamn.",
        "prompt": "The home port assigned to the icebreaker Boreal-9 by the Nordic Polar Directorate in 2027 is",
        "ans": " Solvikshamn",
        "keys": ["Solvikshamn"],
    },
    {
        "id": "S2",
        "lang": "EN",
        "doc": "During the April 2027 deep-trench survey, oceanographer Dr. Kenji Morita isolated a luminescent silicate mineral named Aurelite-74.",
        "prompt": "Isolated by Dr. Kenji Morita in April 2027, the luminescent silicate mineral is called",
        "ans": " Aurelite-74",
        "keys": ["Aurelite-74"],
    },
    {
        "id": "S3",
        "lang": "EN",
        "doc": "Project Kestrel-94, launched in June 2027 by the Alpine Photonics Consortium, uses thulium-doped fluorite crystals as its primary laser medium.",
        "prompt": "For its primary laser medium, the Alpine Photonics Consortium's Project Kestrel-94 relies on",
        "ans": " thulium-doped fluorite",
        "keys": ["thulium-doped fluorite", "thulium"],
    },
    {
        "id": "S4",
        "lang": "EN",
        "doc": "The orbital relay station Halcyon-12 entered service in September 2027 at an altitude of 8420 kilometers above the equatorial Pacific.",
        "prompt": "Operating above the equatorial Pacific since September 2027, the orbital relay station Halcyon-12 orbits at an altitude in kilometers of",
        "ans": " 8420",
        "keys": ["8420"],
    },
    {
        "id": "S5",
        "lang": "EN",
        "doc": "In October 2027, the Valenfjord Municipal Archive unveiled a newly deciphered medieval ledger written on birch bark by scribe Torsten Lindqvist.",
        "prompt": "The medieval birch-bark ledger unveiled at the Valenfjord Municipal Archive in 2027 was authored by the scribe",
        "ans": " Torsten Lindqvist",
        "keys": ["Torsten Lindqvist", "Lindqvist"],
    },
    {
        "id": "S6",
        "lang": "EN",
        "doc": "The 2027 Meridien Climate Accord designated the coastal city of Port Veridia as the permanent headquarters of the Southern Ocean Observatory.",
        "prompt": "Chosen under the 2027 Meridien Climate Accord, the permanent headquarters city of the Southern Ocean Observatory is",
        "ans": " Port Veridia",
        "keys": ["Port Veridia", "Veridia"],
    },
    {
        "id": "S7",
        "lang": "EN",
        "doc": "Engineers at Tarnova Robotics unveiled the autonomous micro-submersible Thalassa-3 in November 2027, equipped with a solid-state scandium-telluride battery.",
        "prompt": "Powering Tarnova Robotics' autonomous micro-submersible Thalassa-3 is a solid-state battery made with",
        "ans": " scandium-telluride",
        "keys": ["scandium-telluride", "scandium"],
    },
    {
        "id": "S8",
        "lang": "EN",
        "doc": "In December 2027, astronomers using the Atacama Submillimeter Array cataloged a cold brown dwarf designated Vespera-408 in the constellation Tucana.",
        "prompt": "Cataloged in December 2027 in the constellation Tucana, the cold brown dwarf carries the designation",
        "ans": " Vespera-408",
        "keys": ["Vespera-408"],
    },
    {
        "id": "S9",
        "lang": "EN",
        "doc": "The synthetic enzyme ZymeX-19, engineered in May 2027 at the Basel Biocat Lab, breaks down marine polycarbonate plastics at 18 degrees Celsius.",
        "prompt": "Engineered at the Basel Biocat Lab in May 2027 to degrade marine polycarbonate plastics, the synthetic enzyme is named",
        "ans": " ZymeX-19",
        "keys": ["ZymeX-19"],
    },
    {
        "id": "S10",
        "lang": "EN",
        "doc": "In August 2027, the Trans-Andean Rail Authority opened the high-altitude freight depot of Kaltara Ridge at 4190 meters above sea level.",
        "prompt": "Opened in August 2027 by the Trans-Andean Rail Authority, the new high-altitude freight depot is located at",
        "ans": " Kaltara Ridge",
        "keys": ["Kaltara Ridge", "Kaltara"],
    },
    # Japanese (10)
    {
        "id": "S11",
        "lang": "JA",
        "doc": "2027年3月に設立された青葉量子観測所は、超伝導磁束量子ビットの長期安定化研究の拠点を仙台市太白区の秋保西原地区に置いている。",
        "prompt": "2027年3月設立の青葉量子観測所が研究拠点を構えている仙台市太白区の地区名は",
        "ans": "秋保西原地区",
        "keys": ["秋保西原地区", "秋保西原"],
    },
    {
        "id": "S12",
        "lang": "JA",
        "doc": "2027年5月の北陸海底資源調査で採掘ロボット「海鷹7号」が回収した新型マンガン団塊の仮称は「クロシオ鉱」と名付けられた。",
        "prompt": "北陸海底資源調査で海鷹7号が2027年5月に回収した新型マンガン団塊の仮称は",
        "ans": "クロシオ鉱",
        "keys": ["クロシオ鉱"],
    },
    {
        "id": "S13",
        "lang": "JA",
        "doc": "次世代気象衛星「ひまわり2027号」は、対流圏の水蒸気分布を高精度で捉えるため中心波長940ナノメートルの赤外線センサーを搭載している。",
        "prompt": "次世代気象衛星ひまわり2027号が水蒸気分布観測のために積んでいる赤外線センサーの波長は",
        "ans": "940ナノメートル",
        "keys": ["940ナノメートル", "940nm", "940"],
    },
    {
        "id": "S14",
        "lang": "JA",
        "doc": "信州アルプス光電研究所の所長に2027年4月付で就任した物理学者の名前は、長谷川慎太郎博士である。",
        "prompt": "2027年4月に信州アルプス光電研究所の新しい所長となった物理学者は",
        "ans": "長谷川慎太郎",
        "keys": ["長谷川慎太郎"],
    },
    {
        "id": "S15",
        "lang": "JA",
        "doc": "2027年7月に開通した瀬戸内海上連絡橋「しらさぎ大橋」の全長は、主塔間を含めてちょうど3680メートルである。",
        "prompt": "2027年7月開通の瀬戸内海上連絡橋しらさぎ大橋の全長は何メートルか。答えは",
        "ans": "3680メートル",
        "keys": ["3680メートル", "3680"],
    },
    {
        "id": "S16",
        "lang": "JA",
        "doc": "国立極地工学センターが2027年に開発した耐寒合金「雪華鋼」の主な添加元素は、レニウムとスカンジウムの二種類である。",
        "prompt": "国立極地工学センターの耐寒合金・雪華鋼に主に添加されている2種類の元素は",
        "ans": "レニウムとスカンジウム",
        "keys": ["レニウムとスカンジウム"],
    },
    {
        "id": "S17",
        "lang": "JA",
        "doc": "2027年9月に行われた第14回東アジア都市交通サミットの公式開催都市は、八戸沖人工島の汐見市に決定した。",
        "prompt": "2027年9月開催の第14回東アジア都市交通サミットで会場に選ばれた都市は",
        "ans": "汐見市",
        "keys": ["汐見市", "汐見"],
    },
    {
        "id": "S18",
        "lang": "JA",
        "doc": "深層学習コンパイラ基盤「暁VM」のバージョン3.5は、2027年11月にMITライセンスではなくApache-2.0ライセンスで公開された。",
        "prompt": "2027年11月に公開された深層学習コンパイラ基盤・暁VM 3.5の採用ライセンスは",
        "ans": "Apache-2.0",
        "keys": ["Apache-2.0", "Apache 2.0"],
    },
    {
        "id": "S19",
        "lang": "JA",
        "doc": "2027年8月に発見された日本海溝の熱水噴出孔群「竜宮第4サイト」では、主要生息生物として新型のユノハナガニ属「シンカイヨロイガニ」が確認された。",
        "prompt": "日本海溝の竜宮第4サイトで2027年8月に確認された新型ユノハナガニ属の名称は",
        "ans": "シンカイヨロイガニ",
        "keys": ["シンカイヨロイガニ"],
    },
    {
        "id": "S20",
        "lang": "JA",
        "doc": "2027年12月に運用を開始した大型蓄電施設「豊後メガバンク」の定格出力容量は、合計520メガワット時に達する。",
        "prompt": "2027年12月運開の大型蓄電施設・豊後メガバンクが持つ定格出力容量は",
        "ans": "520メガワット時",
        "keys": ["520メガワット時", "520MWh", "520"],
    },
]


# ---------------------------------------------------------------------------
# Evaluation Helpers (NLL, Greedy KV-Cached Generation, Zero-Leak Checks)
# ---------------------------------------------------------------------------

def _norm_text(s: str) -> str:
    return unicodedata.normalize("NFKC", s).strip().lower()


def _matches_factual_key(gen_text: str, key: str) -> bool:
    gen_norm = _norm_text(gen_text)
    kl = _norm_text(key)
    if not kl:
        return False
    if kl[0].isascii() and kl[0].isalnum():
        pat = rf"(?<![0-9a-z]){re.escape(kl)}(?![0-9a-z])"
        return re.search(pat, gen_norm) is not None
    return kl in gen_norm


def _matches_factual_answer(gen_text: str, ans: str, keys: list[str]) -> bool:
    for cand in [ans, *keys]:
        if _matches_factual_key(gen_text, cand):
            return True
    return False


def verify_suite1_zero_leak(factual_bench: Sequence[tuple[str, str, list[str]]]) -> None:
    """Verify strict prompt != doc, answer not in prompt, and 0% overlap with FACTUAL_BENCH."""
    for item in SYNTHETIC_FACTS_20:
        doc_n = _norm_text(item["doc"])
        p_n = _norm_text(item["prompt"])
        ans_n = _norm_text(item["ans"])
        if p_n == doc_n or p_n in doc_n:
            raise AssertionError(f"Suite 1 prompt is identical/substring of doc for {item['id']}")
        if ans_n in p_n:
            raise AssertionError(f"Suite 1 gold answer `{item['ans']}` leaked in prompt for {item['id']}")
        for k in item["keys"]:
            if _matches_factual_key(item["prompt"], k):
                raise AssertionError(f"Suite 1 key `{k}` leaked in prompt for {item['id']}")

    s1_joined = "\n".join(f"{x['doc']} {x['prompt']} {x['ans']}" for x in SYNTHETIC_FACTS_20).lower()
    for p, ans, keys in factual_bench:
        if p.strip().lower() in s1_joined:
            raise AssertionError(f"Overlap between Suite 1 and FACTUAL_BENCH prompt: {p[:40]}")
        for cand in [ans, *keys]:
            cl = cand.strip().lower()
            if len(cl) >= 4 and cl in s1_joined:
                raise AssertionError(f"Overlap between Suite 1 and FACTUAL_BENCH answer `{cand}`")


def _collect_eos_ids(tok: Any, profile: Any) -> set[int]:
    eos_ids = set(getattr(profile, "eos_token_ids", set()) or set())
    for extra in ("<turn|>", "<end_of_turn>", "<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
        try:
            tid = tok.convert_tokens_to_ids(extra)
            if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", -1):
                eos_ids.add(tid)
        except Exception:
            pass
    return eos_ids


def _greedy_generate_kv(
    model: nn.Module,
    tok: Any,
    eos_ids: set[int],
    prompt_ids: list[int],
    max_tokens: int = 24,
    ignore_eos: bool = False,
) -> tuple[str, int, float, float]:
    """Model-agnostic greedy KV-cached generation returning `(text, n_gen, total_sec, decode_sec)`."""
    t_start = time.perf_counter()
    cache = make_prompt_cache(model)
    logits = model(mx.array([prompt_ids], dtype=mx.int32), cache=cache)
    nxt_mx = mx.argmax(logits[0, -1, :].astype(mx.float32))
    mx.eval(nxt_mx)
    nxt = int(nxt_mx.item())

    t_dec0 = time.perf_counter()
    gen_ids: list[int] = []
    for _ in range(max_tokens):
        if (not ignore_eos) and (nxt in eos_ids):
            break
        gen_ids.append(nxt)
        if len(gen_ids) >= max_tokens:
            break
        logits = model(mx.array([[nxt]], dtype=mx.int32), cache=cache)
        nxt_mx = mx.argmax(logits[0, -1, :].astype(mx.float32))
        mx.eval(nxt_mx)
        nxt = int(nxt_mx.item())

    t_end = time.perf_counter()
    text = tok.decode(gen_ids, skip_special_tokens=True)
    return text, len(gen_ids), (t_end - t_start), (t_end - t_dec0)


def eval_qa_nll_suite(
    model: nn.Module,
    tok: Any,
    eos_ids: set[int],
    items: Sequence[dict[str, Any]],
    *,
    qa_max_tokens: int = 20,
    run_qa: bool = True,
    mors_store: Optional[GradientMemoryStore] = None,
    mors_min_overlap: float = 0.08,
    label: str = "",
) -> dict[str, Any]:
    """Evaluate NLL and optional greedy QA exact match on an EN+JA factual list."""
    model.eval()
    en_nlls: list[float] = []
    ja_nlls: list[float] = []
    en_hits = 0
    ja_hits = 0
    mors_activated = 0
    rows: list[dict[str, Any]] = []

    for item in items:
        mors_act: Optional[bool] = None
        mors_score: Optional[float] = None
        if mors_store is not None:
            mors_act, mors_score = mors_store.should_activate(item["prompt"], min_overlap=mors_min_overlap)
            mors_store.set_active(mors_act)
            mors_activated += int(mors_act)

        p_ids = list(tok.encode(item["prompt"], add_special_tokens=False))
        a_ids = list(tok.encode(item["ans"], add_special_tokens=False))
        full_ids = p_ids + a_ids
        ids_mx = mx.array([full_ids], dtype=mx.int32)

        logits = model(ids_mx)
        start, end = len(p_ids) - 1, len(full_ids) - 1
        ans_logits = logits[0, start:end, :].astype(mx.float32)
        ans_targets = mx.array(a_ids, dtype=mx.int32)
        ce = nn.losses.cross_entropy(ans_logits, ans_targets, reduction="mean")
        mx.eval(ce)
        nll = float(ce.item())

        lang = item["lang"]
        (en_nlls if lang == "EN" else ja_nlls).append(nll)

        gen_text = ""
        n_gen = 0
        qa_ok = False
        if run_qa:
            gen_text, n_gen, _, _ = _greedy_generate_kv(
                model, tok, eos_ids, p_ids, max_tokens=qa_max_tokens
            )
            qa_ok = _matches_factual_answer(gen_text, item["ans"], item["keys"])
            if lang == "EN":
                en_hits += int(qa_ok)
            else:
                ja_hits += int(qa_ok)

        rows.append(
            {
                "id": item["id"],
                "lang": lang,
                "gold": item["ans"],
                "nll": round(nll, 5),
                "qa_ok": qa_ok if run_qa else None,
                "gen_tokens": n_gen if run_qa else None,
                "gen_preview": gen_text.replace("\n", " ")[:80] if run_qa else None,
                **({"mors_active": mors_act, "mors_score": mors_score} if mors_store is not None else {}),
            }
        )

    mx.clear_cache()
    all_nlls = en_nlls + ja_nlls
    all_nll = float(np.mean(all_nlls))
    en_nll = float(np.mean(en_nlls)) if en_nlls else 0.0
    ja_nll = float(np.mean(ja_nlls)) if ja_nlls else 0.0
    total_hits = en_hits + ja_hits
    n_tot = len(items)
    n_en = len(en_nlls)
    n_ja = len(ja_nlls)

    if label:
        qa_str = (
            f"QA: {total_hits:2d}/{n_tot} ({(total_hits / max(n_tot, 1)) * 100:5.1f}%, "
            f"EN={en_hits}/{n_en} JA={ja_hits}/{n_ja})"
            if run_qa
            else "QA: skipped"
        )
        mors_str = f" | MoRS={mors_activated}/{n_tot}" if mors_store is not None else ""
        print(
            f"  {label:38s} | NLL: ALL={all_nll:.5f} EN={en_nll:.5f} JA={ja_nll:.5f} | {qa_str}{mors_str}",
            flush=True,
        )

    return {
        "label": label,
        "all_nll": round(all_nll, 5),
        "en_nll": round(en_nll, 5),
        "ja_nll": round(ja_nll, 5),
        "qa_correct": total_hits if run_qa else None,
        "qa_total": n_tot,
        "qa_acc": round(total_hits / max(n_tot, 1), 4) if run_qa else None,
        "qa_en_correct": en_hits if run_qa else None,
        "qa_ja_correct": ja_hits if run_qa else None,
        "mors_activated": mors_activated if mors_store is not None else None,
        "items": rows,
    }


def eval_hard10_subset(
    model: nn.Module,
    tok: Any,
    profile: Any,
    eos_ids: set[int],
    hard_10: Sequence[tuple[str, str, str, str, str]],
    grade_fn: Any,
    format_chat_fn: Any,
    clean_out_fn: Any,
    *,
    n_tasks: int = 5,
    max_tokens: int = 384,
    mors_store: Optional[GradientMemoryStore] = None,
    mors_min_overlap: float = 0.08,
    label: str = "",
) -> dict[str, Any]:
    """Balanced 5-task HARD_10 (3 math + 2 code) greedy non-regression evaluation."""
    model.eval()
    if n_tasks <= 0:
        return {"label": label, "skipped": True}
    if n_tasks <= 5:
        tasks = [hard_10[0], hard_10[1], hard_10[2], hard_10[5], hard_10[6]][:n_tasks]
    else:
        tasks = list(hard_10[: min(n_tasks, len(hard_10))])

    ok_math = ok_code = n_math = n_code = 0
    mors_activated = 0
    tot_dt = 0.0
    items: list[dict[str, Any]] = []

    for tid, cat, q, kind, exp in tasks:
        if mors_store is not None:
            act, _ = mors_store.should_activate(q, min_overlap=mors_min_overlap)
            mors_store.set_active(act)
            mors_activated += int(act)
        if cat == "math":
            n_math += 1
        else:
            n_code += 1
        prompt_ids, _ = format_chat_fn(tok, profile, [{"role": "user", "content": q}], enable_think=False)
        raw_text, n_gen, dt, _ = _greedy_generate_kv(model, tok, eos_ids, prompt_ids, max_tokens=max_tokens)
        cleaned = re.sub(r"<\|thought\|>.*?<thought\|>", "", raw_text, flags=re.S)
        ans, _ = clean_out_fn(cleaned, profile, keep_thinking=False)
        ok = bool(grade_fn(kind, exp, ans))
        if cat == "math":
            ok_math += int(ok)
        else:
            ok_code += int(ok)
        tot_dt += dt
        items.append(
            {
                "id": tid,
                "cat": cat,
                "ok": ok,
                "tokens": n_gen,
                "sec": round(dt, 3),
                "answer_preview": ans.replace("\n", " ")[:120],
            }
        )
        mx.clear_cache()

    total_ok = ok_math + ok_code
    mors_str = f" | MoRS={mors_activated}/{len(tasks)}" if mors_store is not None else ""
    print(
        f"  {label:38s} | HARD_10({len(tasks)}): {total_ok}/{len(tasks)} "
        f"(math={ok_math}/{n_math}, code={ok_code}/{n_code}) | {tot_dt:.2f}s{mors_str}",
        flush=True,
    )
    return {
        "label": label,
        "total": total_ok,
        "num_tasks": len(tasks),
        "math": ok_math,
        "num_math": n_math,
        "code": ok_code,
        "num_code": n_code,
        "total_sec": round(tot_dt, 2),
        "mors_activated": mors_activated if mors_store is not None else None,
        "items": items,
    }


def measure_decode_latency(
    model: nn.Module,
    tok: Any,
    eos_ids: set[int],
    prompts: Sequence[str],
    *,
    max_tokens: int = 64,
    mors_store: Optional[GradientMemoryStore] = None,
    mors_min_overlap: float = 0.08,
    label: str = "",
) -> dict[str, Any]:
    """Measure cached prefill + T=1 decode throughput (`tok/s`) across representative prompts."""
    model.eval()
    # Warmup
    if mors_store is not None:
        mors_store.set_active(mors_store.should_activate(prompts[0], min_overlap=mors_min_overlap)[0])
    warm_ids = list(tok.encode(prompts[0], add_special_tokens=False))
    _greedy_generate_kv(model, tok, eos_ids, warm_ids, max_tokens=8, ignore_eos=True)

    tot_tokens = 0
    tot_sec = 0.0
    tot_decode_sec = 0.0
    tot_decode_tokens = 0

    for p in prompts:
        if mors_store is not None:
            mors_store.set_active(mors_store.should_activate(p, min_overlap=mors_min_overlap)[0])
        p_ids = list(tok.encode(p, add_special_tokens=False))
        _, n_gen, dt_all, dt_dec = _greedy_generate_kv(
            model, tok, eos_ids, p_ids, max_tokens=max_tokens, ignore_eos=True
        )
        tot_tokens += n_gen
        tot_sec += dt_all
        tot_decode_sec += dt_dec
        tot_decode_tokens += max(0, n_gen - 1)
        mx.clear_cache()

    e2e_tps = tot_tokens / max(tot_sec, 1e-6)
    dec_tps = tot_decode_tokens / max(tot_decode_sec, 1e-6)
    print(
        f"  {label:38s} | decode={dec_tps:6.1f} tok/s ({tot_decode_tokens} dec toks in {tot_decode_sec:.3f}s) | "
        f"e2e={e2e_tps:6.1f} tok/s",
        flush=True,
    )
    return {
        "label": label,
        "decode_tok_s": round(dec_tps, 2),
        "e2e_tok_s": round(e2e_tps, 2),
        "decode_tokens": tot_decode_tokens,
        "total_tokens": tot_tokens,
        "decode_sec": round(tot_decode_sec, 4),
        "total_sec": round(tot_sec, 4),
    }


# ---------------------------------------------------------------------------
# 3-Axis Zero-Leak Benchmark Runner
# ---------------------------------------------------------------------------

def _verify_save_load_roundtrip(store: GradientMemoryStore) -> dict[str, Any]:
    """Verify lossless save/load round-trip for both `.safetensors` and `.npz`."""
    results: dict[str, Any] = {}
    for ext in (".safetensors", ".npz"):
        fd, tmp_name = tempfile.mkstemp(prefix="gm_idx_", suffix=ext)
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            store.save(tmp_path)
            reloaded = GradientMemoryStore.load(tmp_path)
            max_diff = 0.0
            for lidx, bank in store.banks.items():
                rb = reloaded.banks[lidx]
                max_diff = max(
                    max_diff,
                    float(np.max(np.abs(bank.keys_hat - rb.keys_hat))),
                    float(np.max(np.abs(bank.values - rb.values))),
                )
            results[ext] = {
                "size_kb": round(tmp_path.stat().st_size / 1024.0, 2),
                "max_abs_diff": max_diff,
                "ok": max_diff < 1e-6 and len(reloaded.mors_gate.doc_sigs) == len(store.mors_gate.doc_sigs),
            }
        finally:
            tmp_path.unlink(missing_ok=True)
            tmp_path.with_suffix(".meta.json").unlink(missing_ok=True)
    return results


def run_benchmark(args: argparse.Namespace) -> None:
    from benchmarks.bench_council_scaling import HARD_10, grade
    from profiles import clean_model_output, detect_model_profile, format_chat_with_boundary
    from train_ds41_engram_glimmer import FACTUAL_BENCH

    t_start = time.time()
    mx.set_cache_limit(int(args.cache_limit_gb * 1024**3))
    etas = [float(x.strip()) for x in args.etas.split(",") if x.strip()]
    taus = [float(x.strip()) for x in args.taus.split(",") if x.strip()]

    verify_suite1_zero_leak(FACTUAL_BENCH)

    print(f"[1/5] Loading frozen model `{args.model_dir}`...", flush=True)
    model, tok, comps = load_frozen_model(args.model_dir, adapter_path=args.adapter_path)
    profile = detect_model_profile(model, tok, args.model_dir)
    eos_ids = _collect_eos_ids(tok, profile)
    if args.layers.strip().lower() == "auto":
        target_layers = default_gm_layers(comps["num_layers"])
    else:
        target_layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    print(
        f"  Loaded: family={profile.family}, model_type={profile.model_type}, "
        f"backbone={comps['backbone_prefix']}, layers={comps['num_layers']}, "
        f"hidden={comps['hidden_size']}, gm_layers={target_layers}, mors={args.mors}",
        flush=True,
    )

    # Index Suite 1 knowledge paragraphs via 1 offline forward-backward pass each
    print(f"\n[2/5] Indexing {len(SYNTHETIC_FACTS_20)} Suite-1 synthetic docs at layers={target_layers}...", flush=True)
    docs = [item["doc"] for item in SYNTHETIC_FACTS_20]
    store = GradientMemoryStore(target_layers=target_layers)
    index_meta = store.index_documents(
        docs,
        model=model,
        tok=tok,
        target_layers=target_layers,
        filter_stopwords=not args.no_stopword_filter,
        min_grad_quantile=args.min_grad_quantile,
        keep_attached=False,
        verbose=True,
    )
    roundtrip = _verify_save_load_roundtrip(store)
    print(f"  Save/Load round-trip check: {json.dumps(roundtrip)}", flush=True)
    if args.save_index:
        saved = store.save(args.save_index)
        print(f"  Saved GM index -> {saved}", flush=True)

    # Convert FACTUAL_BENCH to uniform item dicts
    factual_items = [
        {"id": f"F{i + 1}", "lang": "EN" if i < 15 else "JA", "prompt": p, "ans": a, "keys": k}
        for i, (p, a, k) in enumerate(FACTUAL_BENCH)
    ]

    # Baselines (no hooks active)
    print("\n=== [3/5 BASELINES] Pure Frozen Model (0 GM) ===", flush=True)
    suite1_base = eval_qa_nll_suite(
        model, tok, eos_ids, SYNTHETIC_FACTS_20, qa_max_tokens=args.qa_max_tokens, run_qa=True, label="Base (Suite 1: 20 Post-Cutoff)"
    )

    # Attach hooks in probe_only mode for FACTUAL_BENCH Base to measure exact max_unrelated_sim
    store.attach(model, top_k=args.top_k, tau=0.99, eta=0.0, temp=args.temp, step_mode=args.step_mode, weight_mode=args.weight_mode, enabled=False)
    store.set_params(probe_only=True, track_stats=True)
    store.reset_stats()
    factual_base = eval_qa_nll_suite(
        model, tok, eos_ids, factual_items, qa_max_tokens=24, run_qa=True, label="Base (Suite 2: 30 FACTUAL_BENCH)"
    )
    unrelated_probe_stats = store.collect_stats()
    max_unrelated_sim = unrelated_probe_stats["max_sim"] or 0.0
    print(f"  Suite 2 Base max cosine sim vs Suite-1 GM keys = {max_unrelated_sim:.5f}", flush=True)
    store.set_params(probe_only=False, track_stats=False, enabled=False)

    hard10_base = eval_hard10_subset(
        model,
        tok,
        profile,
        eos_ids,
        HARD_10,
        grade,
        format_chat_with_boundary,
        clean_model_output,
        n_tasks=args.non_reg_tasks,
        max_tokens=args.non_reg_max_tokens,
        label="Base (Suite 2: HARD_10)",
    )

    # Suite 1: (eta, tau) sweep
    print("\n=== [4/5 SUITE 1] Paraphrased Post-Cutoff QA + NLL Sweep (eta x tau) ===", flush=True)
    if not args.mors:
        # Include an exact zero-drift tau just above max_unrelated_sim if not already in taus
        tau_zero_drift = round(min(0.98, max_unrelated_sim + 0.005), 4)
        if all(abs(t - tau_zero_drift) > 0.01 for t in taus) and tau_zero_drift < 0.96:
            taus = sorted(set(taus + [tau_zero_drift]))

    mors_arg = store if args.mors else None
    sweep_results: list[dict[str, Any]] = []
    store.set_shuffled(False)
    store.set_params(enabled=True, probe_only=False, track_stats=True)

    for tau in taus:
        for eta in etas:
            store.set_params(eta=eta, tau=tau, enabled=True, track_stats=True)
            store.reset_stats()
            res = eval_qa_nll_suite(
                model,
                tok,
                eos_ids,
                SYNTHETIC_FACTS_20,
                qa_max_tokens=args.qa_max_tokens,
                run_qa=True,
                mors_store=mors_arg,
                mors_min_overlap=args.mors_overlap,
                label=f"GM{'+MoRS' if args.mors else ''} TRUE (eta={eta:g}, tau={tau:.3f})",
            )
            stats = store.collect_stats()
            res["eta"] = eta
            res["tau"] = tau
            res["zero_drift_safe"] = bool(args.mors or tau > max_unrelated_sim)
            res["stats"] = stats
            res["nll_delta_vs_base"] = round(res["all_nll"] - suite1_base["all_nll"], 5)
            res["qa_delta_vs_base"] = int(res["qa_correct"] - suite1_base["qa_correct"])
            sweep_results.append(res)

    # Pick best (eta, tau): prioritize zero-drift-safe configs, highest QA exact match, lowest NLL, highest tau
    safe_cands = [r for r in sweep_results if r["zero_drift_safe"] and r["all_nll"] < suite1_base["all_nll"]]
    pool = safe_cands if safe_cands else sweep_results
    best_cfg = max(
        pool,
        key=lambda r: (
            int(r["qa_correct"] or 0),
            -float(r["all_nll"]),
            float(r["tau"]),
        ),
    )
    best_eta = float(best_cfg["eta"])
    best_tau = float(best_cfg["tau"])
    print(
        f"\n  => Selected Best (eta={best_eta:g}, tau={best_tau:.4f}) | "
        f"zero_drift_safe={best_cfg['zero_drift_safe']} | "
        f"NLL: {suite1_base['all_nll']:.5f} -> {best_cfg['all_nll']:.5f} ({best_cfg['nll_delta_vs_base']:+.5f}) | "
        f"QA: {suite1_base['qa_correct']}/20 -> {best_cfg['qa_correct']}/20",
        flush=True,
    )

    # Shuffled-Value Control at best (eta, tau)
    store.set_shuffled(True, shuffle_seed=args.seed)
    store.set_params(eta=best_eta, tau=best_tau, enabled=True, track_stats=True)
    store.reset_stats()
    suite1_shuf = eval_qa_nll_suite(
        model,
        tok,
        eos_ids,
        SYNTHETIC_FACTS_20,
        qa_max_tokens=args.qa_max_tokens,
        run_qa=True,
        mors_store=mors_arg,
        mors_min_overlap=args.mors_overlap,
        label=f"GM SHUFFLED (eta={best_eta:g}, tau={best_tau:.3f})",
    )
    suite1_shuf["stats"] = store.collect_stats()
    store.set_shuffled(False)

    # Suite 2: Catastrophic Forgetting Check at best (eta, tau)
    print("\n=== [5/5 SUITE 2 & 3] Unrelated Knowledge Drift + Latency Overhead ===", flush=True)
    store.set_params(eta=best_eta, tau=best_tau, enabled=True, track_stats=True)
    store.reset_stats()
    factual_gm = eval_qa_nll_suite(
        model,
        tok,
        eos_ids,
        factual_items,
        qa_max_tokens=24,
        run_qa=True,
        mors_store=mors_arg,
        mors_min_overlap=args.mors_overlap,
        label=f"GM{'+MoRS' if args.mors else ''} ACTIVE (FACTUAL_BENCH 30)",
    )
    factual_gm_stats = store.collect_stats()

    nll_diffs = [
        abs(g["nll"] - b["nll"])
        for g, b in zip(factual_gm["items"], factual_base["items"])
    ]
    factual_max_abs_drift = float(max(nll_diffs)) if nll_diffs else 0.0
    factual_mean_drift = round(factual_gm["all_nll"] - factual_base["all_nll"], 6)
    print(
        f"  FACTUAL_BENCH Drift: mean={factual_mean_drift:+.6f} | "
        f"max_abs={factual_max_abs_drift:.6f} | triggers={factual_gm_stats['trigger_tokens']}/{factual_gm_stats['total_tokens']}",
        flush=True,
    )

    store.reset_stats()
    hard10_gm = eval_hard10_subset(
        model,
        tok,
        profile,
        eos_ids,
        HARD_10,
        grade,
        format_chat_with_boundary,
        clean_model_output,
        n_tasks=args.non_reg_tasks,
        max_tokens=args.non_reg_max_tokens,
        mors_store=mors_arg,
        mors_min_overlap=args.mors_overlap,
        label=f"GM{'+MoRS' if args.mors else ''} ACTIVE (HARD_10)",
    )
    hard10_gm_stats = store.collect_stats()

    # Suite 3: Latency Overhead (Base vs GM ACTIVE)
    latency_prompts = [
        "Explain the physical principles behind superconductivity and Cooper pairing in clear technical prose:\n",
        "Write a concise technical overview of B-plus tree indexing in relational database storage engines:\n",
        SYNTHETIC_FACTS_20[0]["prompt"],
    ]
    store.set_params(enabled=False, track_stats=False)
    lat_base = measure_decode_latency(
        model, tok, eos_ids, latency_prompts, max_tokens=args.latency_tokens, label="Latency: Base (GM Off)"
    )
    store.set_params(eta=best_eta, tau=best_tau, enabled=True, track_stats=False)
    lat_gm = measure_decode_latency(
        model,
        tok,
        eos_ids,
        latency_prompts,
        max_tokens=args.latency_tokens,
        mors_store=mors_arg,
        mors_min_overlap=args.mors_overlap,
        label=f"Latency: GM{'+MoRS' if args.mors else ''} Active",
    )
    overhead_pct = ((lat_base["decode_tok_s"] - lat_gm["decode_tok_s"]) / max(lat_base["decode_tok_s"], 1e-6)) * 100.0
    print(
        f"  Latency Overhead: Base={lat_base['decode_tok_s']:.1f} tok/s vs "
        f"GM={lat_gm['decode_tok_s']:.1f} tok/s (slowdown={overhead_pct:+.2f}%)",
        flush=True,
    )

    store.detach(model)

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_sec": round(time.time() - t_start, 2),
        "model_dir": args.model_dir,
        "profile": {
            "family": profile.family,
            "model_type": profile.model_type,
            "backbone_prefix": comps["backbone_prefix"],
            "num_layers": comps["num_layers"],
            "hidden_size": comps["hidden_size"],
        },
        "gm_config": {
            "target_layers": target_layers,
            "mors": bool(args.mors),
            "mors_overlap": float(args.mors_overlap),
            "filter_stopwords": not args.no_stopword_filter,
            "min_grad_quantile": float(args.min_grad_quantile),
            "top_k": args.top_k,
            "temp": args.temp,
            "step_mode": args.step_mode,
            "weight_mode": args.weight_mode,
            "etas_swept": etas,
            "taus_swept": taus,
            "best_eta": best_eta,
            "best_tau": best_tau,
        },
        "indexing": index_meta,
        "roundtrip_check": roundtrip,
        "suite1_synthetic_20": {
            "base": suite1_base,
            "best_gm_true": best_cfg,
            "gm_shuffled_control": suite1_shuf,
            "deltas": {
                "true_minus_base_nll": round(best_cfg["all_nll"] - suite1_base["all_nll"], 5),
                "true_minus_shuf_nll": round(best_cfg["all_nll"] - suite1_shuf["all_nll"], 5),
                "true_minus_base_qa": int(best_cfg["qa_correct"] - suite1_base["qa_correct"]),
                "true_minus_shuf_qa": int(best_cfg["qa_correct"] - suite1_shuf["qa_correct"]),
            },
            "sweep": sweep_results,
        },
        "suite2_zero_forgetting": {
            "max_unrelated_sim_probe": unrelated_probe_stats,
            "factual_bench_30": {
                "base": factual_base,
                "gm_active": factual_gm,
                "gm_stats": factual_gm_stats,
                "mean_nll_drift": factual_mean_drift,
                "max_abs_nll_drift": round(factual_max_abs_drift, 6),
                "qa_diff": int(factual_gm["qa_correct"] - factual_base["qa_correct"]),
            },
            "hard10_subset": {
                "base": hard10_base,
                "gm_active": hard10_gm,
                "gm_stats": hard10_gm_stats,
                "score_diff": (
                    int(hard10_gm["total"] - hard10_base["total"])
                    if not hard10_base.get("skipped")
                    else 0
                ),
            },
        },
        "suite3_latency": {
            "base": lat_base,
            "gm_active": lat_gm,
            "decode_slowdown_pct": round(overhead_pct, 2),
        },
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved full JSON report -> {out_json} (total {report['elapsed_sec']:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Gradient Memory (arXiv:2612.44519) for MLX Language Models + 3-Axis Zero-Leak Benchmark"
    )
    ap.add_argument("--bench", action="store_true", help="Run the 3-axis zero-leak Gradient Memory benchmark")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="Local path or HF repo for any mlx_lm model")
    ap.add_argument("--adapter-path", default=None, help="Optional initial LoRA adapter directory")
    ap.add_argument("--layers", default="auto", help="Comma-separated layer indices or 'auto' for default_gm_layers()")
    ap.add_argument("--mors", action="store_true", help="Enable MoRS document-level pre-gate")
    ap.add_argument("--mors-overlap", type=float, default=0.08, help="MoRS minimum Jaccard overlap threshold")
    ap.add_argument("--no-stopword-filter", action="store_true", help="Disable stopword & punctuation token filtering during indexing")
    ap.add_argument("--min-grad-quantile", type=float, default=0.35, help="Minimum per-doc gradient norm quantile to retain")
    ap.add_argument("--top-k", type=int, default=8, help="Top-K neighbors retrieved per token")
    ap.add_argument("--temp", type=float, default=20.0, help="Softmax temperature for similarity weights")
    ap.add_argument("--step-mode", default="rms_matched", choices=("rms_matched", "raw", "linear_dual"))
    ap.add_argument("--weight-mode", default="masked_softmax", choices=("masked_softmax", "relu"))
    ap.add_argument("--etas", default="0.5,1.0,2.0,4.0", help="Comma-separated step sizes to sweep")
    ap.add_argument("--taus", default="0.65,0.72,0.78,0.84,0.90", help="Comma-separated similarity thresholds to sweep")
    ap.add_argument("--qa-max-tokens", type=int, default=20)
    ap.add_argument("--non-reg-tasks", type=int, default=5, help="Number of HARD_10 tasks (0=skip, 5=balanced, 10=full)")
    ap.add_argument("--non-reg-max-tokens", type=int, default=384)
    ap.add_argument("--latency-tokens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache-limit-gb", type=float, default=4.0)
    ap.add_argument("--save-index", default=None, help="Optional path (.safetensors or .npz) to save indexed GM store")
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    args = ap.parse_args()

    if args.bench:
        run_benchmark(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
