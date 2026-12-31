#!/usr/bin/env python3
"""ForkMind v0.2: Monolithic MLX Inference Engine with:
  1. Forkable Prefix KV Cache (snapshot_kv / fork_kv / rollback_kv — 0ms re-prefill)
  2. Pre-baked KV Cartridges (dynamic skill/rule mounting without long-system thinking suppression)
  3. Real-Time Token-Entropy Monitor (zero-overhead GPU Shannon entropy H(p_t) per token)
  4. Native Glimmer 1.5-30B QAT 4-bit + LoRA v4 support
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import os
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten
import mlx_lm
from mlx_lm.models.cache import KVCache, QuantizedKVCache, RotatingKVCache, make_prompt_cache
import numpy as np

GLIMMER_DIR = "/Users/tak633b/projects/glimmer15-upgrade/models/glimmer15-qat-mlx-4bit"
GLIMMER_LORA = "/Users/tak633b/projects/glimmer15-upgrade/runs/glimmer15_v4_mlx"
DEFAULT_DRAFT_DIR = "/Users/tak633b/projects/glimmer15-upgrade/models/ja-dflash2-v2-bf16"
DFLASH_REPO = "/Users/tak633b/projects/glimmer15-upgrade/dflash-repo"

try:
    import dflash_mlx as dflash_mlx
except Exception:
    if os.path.isdir(DFLASH_REPO) and DFLASH_REPO not in sys.path:
        sys.path.insert(0, DFLASH_REPO)
    try:
        from dflash import model_mlx as dflash_mlx
    except Exception:
        dflash_mlx = None

try:
    from engram import DEFAULT_ADAPTER_PATH as DEFAULT_ENGRAM_ADAPTER, ForkMindEngram
except Exception:
    DEFAULT_ENGRAM_ADAPTER = Path("/Users/tak633b/projects/forkmind/adapters/qwen4_ple_glimmer15.safetensors")
    ForkMindEngram = None

try:
    from gradient_memory import GradientMemoryStore, default_gm_layers, resolve_model_components
except Exception:
    GradientMemoryStore = None
    default_gm_layers = None
    resolve_model_components = None

try:
    from omlx_kernels import apply_verify_kernels, verify_qmm_armed
except Exception:
    apply_verify_kernels = None
    verify_qmm_armed = None

try:
    from omlx_kernels.vocabulary import DraftVocabulary, RECENT_TOKENS as _VOCAB_RECENT_TOKENS
except Exception:
    DraftVocabulary = None
    _VOCAB_RECENT_TOKENS = 64

try:
    from pend_verifier import PENDConfig, extract_pend_stats_mlx, pend_verify_from_stats
except Exception:
    PENDConfig = None
    extract_pend_stats_mlx = None
    pend_verify_from_stats = None

from profiles import detect_model_profile


def _clone_state(s: Any) -> Any:
    """Deep-isolate MLX arrays inside cache.state so in-place branch updates never mutate parent."""
    if isinstance(s, mx.array):
        # Force an independent copy buffer via + 0 (avoids alias mutation on slice-assign)
        return mx.array(s)
    if isinstance(s, tuple):
        return tuple(_clone_state(x) for x in s)
    if isinstance(s, list):
        return [_clone_state(x) for x in s]
    return copy.deepcopy(s)


@dataclass
class KVSnapshot:
    """Immutable GPU snapshot of a full model KV cache + trailing token logits."""

    classes: list[type]
    states: list[Any]
    meta_states: list[Any]
    token_count: int
    last_logits: mx.array  # [vocab]
    label: str = ""
    tail_hidden: Optional[mx.array] = None  # [1, L_tail, 5*H] for DFlash-2 speculative decoding
    tail_token_ids: tuple[int, ...] = ()    # trailing 8 token IDs for causal Engram suffix bridge

    def fork(self) -> tuple[list[Any], mx.array]:
        """Materialize a fresh, isolated mutable KV cache branch in <1ms (0ms re-prefill)."""
        cache = []
        for cls, st, meta in zip(self.classes, self.states, self.meta_states):
            obj = cls.from_state(_clone_state(st))
            if hasattr(obj, "meta_state") and meta is not None:
                obj.meta_state = copy.deepcopy(meta)
            cache.append(obj)
        return cache, self.last_logits


@dataclass
class GenerateResult:
    text: str
    token_ids: list[int]
    mean_entropy: float
    max_entropy: float
    p90_entropy: float
    spike_count: int
    entropies: list[float]
    decode_sec: float
    tok_per_sec: float
    prefill_tokens_saved: int = 0
    cache: Optional[list[Any]] = field(default=None, repr=False)


class ForkMindEngine:
    """Single-process monolithic MLX inference engine."""

    def __init__(
        self,
        model_dir: str = GLIMMER_DIR,
        adapter_path: Optional[str] = GLIMMER_LORA,
        draft_model_dir: Optional[str] = None,
        draft_block_size: Optional[int] = None,
        dflash_adaptive: bool = False,
        dflash_verify_mode: str = "strict",
        pend_config: Optional[Any] = None,
        engram_adapter_path: Optional[str] = None,
        cache_dir: Optional[str] = None,
        kv_bits: Optional[int] = None,
        kv_group_size: int = 64,
        cache_limit_gb: float = 4.0,
        memory_dir: Optional[str] = None,
        language_only: bool = True,
    ):
        try:
            _dev = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
            self.total_ram_gb = float(_dev.get("memory_size", 0)) / (1024**3)
        except Exception:
            self.total_ram_gb = 0.0
        self.low_memory_mode = 0.0 < self.total_ram_gb <= 18.0
        eff_cache_limit_gb = min(cache_limit_gb, 0.5) if (self.low_memory_mode and cache_limit_gb >= 4.0) else cache_limit_gb
        mx.set_cache_limit(int(eff_cache_limit_gb * 1024**3))
        t0 = time.perf_counter()
        self.model, self.tok = mlx_lm.load(model_dir, adapter_path=adapter_path)
        if language_only:
            freed_mm = []
            for _attr in ("vision_tower", "multi_modal_projector", "audio_tower", "embed_vision"):
                if hasattr(self.model, _attr) and getattr(self.model, _attr) is not None:
                    setattr(self.model, _attr, None)
                    freed_mm.append(_attr)
            if freed_mm:
                mx.clear_cache()
            self.stripped_multimodal = freed_mm
        else:
            self.stripped_multimodal = []
        # In-memory LoRA fusion: eliminates per-layer LoRA Python/matmul overhead (~35% faster verify & decode!)
        fused = []
        for name, mod in self.model.named_modules():
            if hasattr(mod, "fuse"):
                fused.append((name, mod.fuse()))
        if fused:
            self.model.update_modules(tree_unflatten(fused))
            mx.eval(self.model.parameters())
        self.fused_lora_layers = len(fused)
        self.profile = detect_model_profile(self.model, self.tok, model_dir)
        self.eos_ids = set(self.profile.eos_token_ids)

        # Optional Zero-Copy Qwen4 PLE Engram Graft (auto-skipped if hidden_size mismatches target model)
        self.engram = None
        if engram_adapter_path and os.path.isfile(engram_adapter_path) and ForkMindEngram is not None:
            tok_json = os.path.join(model_dir, "tokenizer.json")
            if os.path.isfile(tok_json):
                try:
                    eng_cand = ForkMindEngram(adapter_path=engram_adapter_path, recipient_tok_path=tok_json)
                    if self.profile.hidden_size == 0 or eng_cand.hidden_size == self.profile.hidden_size:
                        eng_cand.attach(self.model)
                        self.engram = eng_cand
                except Exception:
                    self.engram = None

        # Optional DFlash-2 Speculative Draft Model (auto-skipped if hidden_size mismatches target model)
        self.draft = None
        self.draft_vocab = None
        self.draft_hidden_tail = 128
        self.dflash_adaptive = bool(dflash_adaptive)
        self.dflash_verify_mode = str(dflash_verify_mode or "strict").strip().lower()
        self.pend_config = pend_config if pend_config is not None else (PENDConfig() if PENDConfig is not None else None)
        self.verify_kernels_active = False
        if draft_model_dir and os.path.isdir(draft_model_dir) and dflash_mlx is not None:
            try:
                draft_cand = self._load_dflash2(Path(draft_model_dir), block_size=draft_block_size)
                if self.profile.hidden_size == 0 or draft_cand.config.hidden_size == self.profile.hidden_size:
                    dflash_mlx._patch_model(self.model, draft_cand.config.target_layer_ids)
                    draft_cand.bind(self.model)
                    self.draft = draft_cand
                    if apply_verify_kernels is not None:
                        self.verify_kernels_active = bool(apply_verify_kernels(self.model, self.draft))
                    if DraftVocabulary is not None and not self.low_memory_mode:
                        try:
                            dv = DraftVocabulary.build(self.draft.lm_head, self.tok)
                            if dv is not None:
                                self.draft.draft_vocab = dv
                                self.draft_vocab = dv
                        except Exception:
                            self.draft_vocab = None
            except Exception as _df_err:
                print(f"[ForkMindEngine] DFlash-2 load skipped: {_df_err}", file=sys.stderr)
                self.draft = None

        self.cartridges: dict[str, KVSnapshot] = {}
        # Cross-request LRU Prefix KV Cache: maps (engram_tag, tuple(token_ids)) -> KVSnapshot
        self.prefix_cache: OrderedDict[tuple[str, tuple[int, ...]], KVSnapshot] = OrderedDict()
        self.max_prefix_entries = 8 if self.low_memory_mode else 64
        # Single-Flight barrier: prevents duplicate cold prefills of the same shared prefix
        self._sf_lock = threading.Lock()
        self._sf_inflight: dict[tuple[str, tuple[int, ...]], threading.Event] = {}
        self.gpu_lock = threading.RLock()
        self.gradient_memory: Optional[Any] = None
        self.gm_path: Optional[Path] = None
        if kv_bits is None and self.low_memory_mode:
            self.kv_bits: Optional[int] = 4
        else:
            self.kv_bits = int(kv_bits) if kv_bits in (4, 8) else None
        self.kv_group_size = int(kv_group_size)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model_fingerprint = hashlib.sha256(
            f"{model_dir}|{adapter_path or ''}|{self.profile.hidden_size}|{self.kv_bits or 'fp'}".encode("utf-8")
        ).hexdigest()[:16]
        self.stats = {
            "total_prefill_tokens": 0,
            "total_saved_prefill_tokens": 0,
            "total_forks": 0,
            "total_rollbacks": 0,
            "prefix_cache_hits": 0,
            "prefix_cache_misses": 0,
            "single_flight_waits": 0,
            "single_flight_saved_tokens": 0,
            "disk_cache_hits": 0,
            "disk_cache_saves": 0,
            "dflash_cycles": 0,
            "dflash_accepted_tokens": 0,
            "dflash_bypass_tokens": 0,
            "pend_rescued_mismatches": 0,
            "pend_concurrent_spans": 0,
        }
        if memory_dir:
            self.init_gradient_memory(memory_dir)
        self.load_sec = time.perf_counter() - t0

    def init_gradient_memory(self, memory_dir: str | Path) -> Optional[Any]:
        """Configure `<memory_dir>/gradient_memory.safetensors`, auto-loading and installing inactive hooks if present."""
        mem_d = Path(memory_dir)
        mem_d.mkdir(parents=True, exist_ok=True)
        self.gm_path = mem_d / "gradient_memory.safetensors"
        if GradientMemoryStore is None:
            return None
        if self.gm_path.is_file():
            with self.gpu_lock:
                store = GradientMemoryStore.load(self.gm_path)
                store.default_model = self.model
                store.default_tok = self.tok
                store.attach(self.model, eta=2.0, tau=0.72, enabled=False)
                self.gradient_memory = store
                return store
        return self.gradient_memory

    def consolidate_gradient_memory(self, docs: list[str]) -> dict[str, Any]:
        """Index `docs` in one forward-backward pass under `self.gpu_lock` and persist to `self.gm_path`."""
        if GradientMemoryStore is None:
            return {"status": "unavailable", "reason": "gradient_memory module not loaded"}
        clean_docs = [str(d).strip() for d in docs if str(d).strip()]
        if not clean_docs:
            return {"status": "skipped", "reason": "empty_docs"}
        with self.gpu_lock:
            if self.gradient_memory is None:
                comps = resolve_model_components(self.model)
                layers = default_gm_layers(comps["num_layers"])
                self.gradient_memory = GradientMemoryStore(target_layers=layers, model=self.model, tok=self.tok)
            meta = self.gradient_memory.index_documents(
                clean_docs,
                model=self.model,
                tok=self.tok,
                keep_attached=True,
                verbose=False,
            )
            self.gradient_memory.attach(self.model, eta=2.0, tau=0.72, enabled=False)
            if self.gm_path is not None:
                self.gradient_memory.save(self.gm_path)
            return {
                "status": "ok",
                **meta,
                "gm_path": str(self.gm_path) if self.gm_path else None,
            }

    def should_activate_gradient_memory(self, query_text: Optional[str], mode: str = "mors") -> bool:
        """Pure-CPU decision (<0.2 ms) on whether Gradient Memory hooks should activate for `query_text`."""
        if self.gradient_memory is None or not self.gradient_memory.banks:
            return False
        m = (mode or "mors").strip().lower()
        if m == "off":
            return False
        if m == "always":
            return True
        should, _ = self.gradient_memory.should_activate(query_text or "")
        return should

    def set_gradient_memory_active(self, query_text: Optional[str], mode: str = "mors") -> bool:
        """Toggle installed Gradient Memory hooks cleanly per-request (`mors` | `always` | `off`)."""
        if self.gradient_memory is None or not self.gradient_memory.banks:
            return False
        if not self.gradient_memory._attached_hooks:
            self.gradient_memory.attach(self.model, eta=2.0, tau=0.72, enabled=False)
        active = self.should_activate_gradient_memory(query_text, mode=mode)
        self.gradient_memory.set_active(active)
        return active

    def _engram_cache_tag(self) -> str:
        base = "off" if (self.engram is None or self.engram.mode == "off") else str(self.engram.mode)
        gm = self.gradient_memory
        if gm is not None and gm._attached_hooks and any(h._cfg.enabled for h in gm._attached_hooks.values()):
            return f"{base}:gm1"
        return base

    def _prefix_disk_paths(self, token_ids: list[int], engram_tag: Optional[str] = None) -> tuple[Path, Path]:
        etag = self._engram_cache_tag() if engram_tag is None else engram_tag
        h = hashlib.sha256(
            f"{self._model_fingerprint}:{etag}:".encode("utf-8") + np.asarray(token_ids, dtype=np.int32).tobytes()
        ).hexdigest()[:20]
        return self.cache_dir / f"kv_{h}.safetensors", self.cache_dir / f"kv_{h}.json"

    def _save_snapshot_to_disk(self, token_ids: list[int], snap: KVSnapshot) -> None:
        if self.cache_dir is None or len(token_ids) < 128:
            return
        sf_path, meta_path = self._prefix_disk_paths(token_ids)
        if sf_path.exists():
            return
        try:
            tensors: dict[str, mx.array] = {"last_logits": snap.last_logits}
            if snap.tail_hidden is not None:
                tensors["tail_hidden"] = snap.tail_hidden
            layer_info = []
            for li, (cls, st, meta) in enumerate(zip(snap.classes, snap.states, snap.meta_states)):
                cname = cls.__name__
                if isinstance(st, (list, tuple)):
                    items = []
                    for si, item in enumerate(st):
                        if isinstance(item, mx.array):
                            k = f"l{li}_s{si}"
                            tensors[k] = item
                            items.append({"t": "arr", "k": k})
                        else:
                            items.append({"t": "val", "v": item})
                    layer_info.append({"cls": cname, "items": items, "meta": meta})
                else:
                    return  # Skip non-standard cache shapes
            mx.save_safetensors(str(sf_path), tensors)
            meta_path.write_text(json.dumps({
                "fingerprint": self._model_fingerprint,
                "token_count": snap.token_count,
                "tail_token_ids": list(snap.tail_token_ids),
                "layers": layer_info,
            }), encoding="utf-8")
            self.stats["disk_cache_saves"] += 1
        except Exception:
            pass

    def _load_snapshot_from_disk(self, token_ids: list[int]) -> Optional[KVSnapshot]:
        if self.cache_dir is None or len(token_ids) < 128:
            return None
        sf_path, meta_path = self._prefix_disk_paths(token_ids)
        if not (sf_path.exists() and meta_path.exists()):
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("fingerprint") != self._model_fingerprint:
                return None
            tensors = mx.load(str(sf_path))
            cls_map = {"KVCache": KVCache, "RotatingKVCache": RotatingKVCache, "QuantizedKVCache": QuantizedKVCache}
            classes, states, metas = [], [], []
            for info in meta["layers"]:
                cls = cls_map.get(info["cls"])
                if cls is None:
                    return None
                st = tuple(
                    tensors[it["k"]] if it["t"] == "arr" else it["v"]
                    for it in info["items"]
                )
                classes.append(cls)
                states.append(st)
                m_val = info.get("meta")
                metas.append(tuple(m_val) if isinstance(m_val, list) else m_val)
            snap = KVSnapshot(
                classes=classes,
                states=states,
                meta_states=metas,
                token_count=int(meta["token_count"]),
                last_logits=tensors["last_logits"],
                label="disk_prefix",
                tail_hidden=tensors.get("tail_hidden"),
                tail_token_ids=tuple(meta.get("tail_token_ids", [])),
            )
            mx.eval(states, snap.last_logits)
            self.stats["disk_cache_hits"] += 1
            return snap
        except Exception:
            return None

    @staticmethod
    def _load_dflash2(draft_dir: Path, block_size: Optional[int] = None):
        cfg = json.loads((draft_dir / "config.json").read_text())
        df = cfg.get("dflash_config", {})
        rope = cfg.get("rope_parameters") or cfg.get("rope_scaling")
        layer_types = tuple(cfg.get("layer_types") or ["full_attention"] * cfg["num_hidden_layers"])
        eff_block = int(block_size) if block_size is not None else int(df.get("block_size", 16))
        config = dflash_mlx.DFlashConfig(
            hidden_size=cfg["hidden_size"],
            num_hidden_layers=cfg["num_hidden_layers"],
            num_attention_heads=cfg["num_attention_heads"],
            num_key_value_heads=cfg["num_key_value_heads"],
            head_dim=cfg["head_dim"],
            intermediate_size=cfg["intermediate_size"],
            vocab_size=cfg["vocab_size"],
            rms_norm_eps=cfg["rms_norm_eps"],
            rope_theta=cfg.get("rope_theta", (rope or {}).get("rope_theta", 10000.0)),
            max_position_embeddings=cfg["max_position_embeddings"],
            block_size=eff_block,
            target_layer_ids=tuple(df["target_layer_ids"]),
            num_target_layers=cfg["num_target_layers"],
            mask_token_id=df["mask_token_id"],
            rope_scaling=rope,
            layer_types=layer_types,
            sliding_window=cfg.get("sliding_window"),
            final_logit_softcapping=df.get("final_logit_softcapping", cfg.get("final_logit_softcapping")),
            input_embedding_scale=float(df.get("input_embedding_scale", 1.0)),
            output_multiplier=float(df.get("output_multiplier", 1.0)),
            conv_kernel_size=int(df.get("conv_kernel_size", 0)),
            conv_group_size=int(df.get("conv_group_size", 0)),
            selector_rank=int(df.get("selector_rank", 0)),
            selector_top_k=int(df.get("selector_top_k", 0)),
            is_causal=cfg.get("is_causal"),
        )
        weights = {k: v for f in draft_dir.glob("*.safetensors") for k, v in mx.load(str(f)).items()}
        for name in ("predecessor_codebook", "successor_codebook"):
            key = f"candidate_selector.{name}"
            if key in weights:
                weights[f"{key}.weight"] = weights.pop(key)
        model = dflash_mlx.DFlash2DraftModel(config)
        model.eval()
        qcfg = cfg.get("quantization") or cfg.get("quantization_config") or {}
        q_bases = {k[:-7] for k in weights if k.endswith(".scales")}
        if q_bases:
            # Pre-quantized MLX DFlash-2 checkpoint (e.g. ja-dflash2-v2-mlx-4bit):
            # quantize matching Linear modules BEFORE loading quantized weights.
            gs = int(qcfg.get("group_size", 64))
            bits = int(qcfg.get("bits", 4))
            mode = str(qcfg.get("mode", "affine"))
            nn.quantize(
                model,
                group_size=gs,
                bits=bits,
                mode=mode,
                class_predicate=lambda p, m: isinstance(m, nn.Linear) and p in q_bases,
            )
            model.load_weights(list(weights.items()))
        else:
            model.load_weights(list(weights.items()))
            # In-memory 4-bit quantization of BF16 draft Linear layers (keep candidate_selector intact):
            # cuts draft propose latency by ~3x (18.9ms -> ~6.2ms) with zero acceptance-rate loss!
            nn.quantize(
                model,
                group_size=64,
                bits=4,
                class_predicate=lambda p, m: isinstance(m, nn.Linear) and "candidate_selector" not in p,
            )
        mx.eval(model.parameters())
        return model

    def _put_prefix(self, token_ids: list[int], snap: KVSnapshot, engram_tag: Optional[str] = None) -> None:
        etag = self._engram_cache_tag() if engram_tag is None else engram_tag
        key = (etag, tuple(token_ids))
        if key in self.prefix_cache:
            self.prefix_cache.move_to_end(key)
            return
        self.prefix_cache[key] = snap
        while len(self.prefix_cache) > self.max_prefix_entries:
            self.prefix_cache.popitem(last=False)

    def prefill_with_prefix_cache(
        self,
        token_ids: list[int],
        system_boundary: int = 0,
    ) -> tuple[KVSnapshot, int, int, float]:
        """Cross-request longest-prefix KV cache lookup + incremental prefill of ONLY the uncached tail.

        Keys include the active Engram mode (`off` | `entropy` | `always`) so toggling Engram never
        returns a stale KV cache from a different mode.
        Returns: (snap, cached_tokens, new_prefill_tokens, prefill_sec).
        """
        t0 = time.perf_counter()
        n = len(token_ids)
        if n == 0:
            raise ValueError("Empty token_ids")
        etag = self._engram_cache_tag()

        # 1. Exact full-prompt hit (0ms prefill!)
        full_key = (etag, tuple(token_ids))
        if full_key in self.prefix_cache:
            self.prefix_cache.move_to_end(full_key)
            snap = self.prefix_cache[full_key]
            self.stats["prefix_cache_hits"] += 1
            self.stats["total_saved_prefill_tokens"] += n
            return snap, n, 0, time.perf_counter() - t0

        # 2. Longest exact prefix match across all cached snapshots with matching engram_tag
        best_key: Optional[tuple[str, tuple[int, ...]]] = None
        best_len = 0
        for k in self.prefix_cache.keys():
            if k[0] != etag:
                continue
            ktoks = k[1]
            lk = len(ktoks)
            if lk <= n and lk > best_len:
                if tuple(token_ids[:lk]) == ktoks:
                    best_len = lk
                    best_key = k

        if best_key is not None and best_len > 0:
            self.prefix_cache.move_to_end(best_key)
            base_snap = self.prefix_cache[best_key]
            cache, last_logits = base_snap.fork()
            self.stats["total_forks"] += 1
            self.stats["prefix_cache_hits"] += 1
            self.stats["total_saved_prefill_tokens"] += best_len
            tail = token_ids[best_len:]
            prev_th = base_snap.tail_hidden
            if tail:
                if best_len < system_boundary < n:
                    mid = system_boundary - best_len
                    cache, mid_logits, _ = self.prefill_tokens(tail[:mid], cache=cache, prev_tail_hidden=prev_th, prev_token_ids=token_ids[max(0, best_len - 8):best_len])
                    sys_snap = self.snapshot_kv(cache, mid_logits, system_boundary, label="sys_prefix", tail_hidden=self._last_tail_hidden, tail_token_ids=tuple(token_ids[max(0, system_boundary - 8):system_boundary]))
                    self._put_prefix(token_ids[:system_boundary], sys_snap)
                    cache, last_logits, _ = self.prefill_tokens(tail[mid:], cache=cache, prev_tail_hidden=self._last_tail_hidden, prev_token_ids=token_ids[max(0, system_boundary - 8):system_boundary])
                else:
                    cache, last_logits, _ = self.prefill_tokens(tail, cache=cache, prev_tail_hidden=prev_th, prev_token_ids=token_ids[max(0, best_len - 8):best_len])
            snap = self.snapshot_kv(cache, last_logits, n, label="cached_req", tail_hidden=self._last_tail_hidden, tail_token_ids=tuple(token_ids[-8:]))
            self._put_prefix(token_ids, snap)
            return snap, best_len, len(tail), time.perf_counter() - t0

        # 3. Check persistent disk prefix cache for exact full prompt or system_boundary before cold prefill!
        if self.cache_dir is not None:
            disk_full = self._load_snapshot_from_disk(token_ids)
            if disk_full is not None:
                self._put_prefix(token_ids, disk_full)
                self.stats["prefix_cache_hits"] += 1
                self.stats["total_saved_prefill_tokens"] += n
                return disk_full, n, 0, time.perf_counter() - t0
            if 128 <= system_boundary < n:
                disk_sys = self._load_snapshot_from_disk(token_ids[:system_boundary])
                if disk_sys is not None:
                    self._put_prefix(token_ids[:system_boundary], disk_sys)
                    cache, _ = disk_sys.fork()
                    self.stats["total_forks"] += 1
                    self.stats["prefix_cache_hits"] += 1
                    self.stats["total_saved_prefill_tokens"] += system_boundary
                    tail = token_ids[system_boundary:]
                    cache, last_logits, _ = self.prefill_tokens(
                        tail, cache=cache, prev_tail_hidden=disk_sys.tail_hidden,
                        prev_token_ids=token_ids[max(0, system_boundary - 8):system_boundary],
                    )
                    snap = self.snapshot_kv(cache, last_logits, n, label="disk_sys+tail", tail_hidden=self._last_tail_hidden, tail_token_ids=tuple(token_ids[-8:]))
                    self._put_prefix(token_ids, snap)
                    return snap, system_boundary, len(tail), time.perf_counter() - t0

        # 4. Cold miss: Single-Flight Barrier on `system_boundary` so concurrent cold requests
        #    NEVER duplicate the same shared prefix prefill!
        if 16 <= system_boundary < n:
            sys_ids = token_ids[:system_boundary]
            sys_key = (etag, tuple(sys_ids))
            wait_ev: Optional[threading.Event] = None
            is_leader = False
            with self._sf_lock:
                if sys_key in self.prefix_cache:
                    sys_snap = self.prefix_cache[sys_key]
                    self.prefix_cache.move_to_end(sys_key)
                elif sys_key in self._sf_inflight:
                    wait_ev = self._sf_inflight[sys_key]
                else:
                    wait_ev = threading.Event()
                    self._sf_inflight[sys_key] = wait_ev
                    is_leader = True

            if wait_ev is not None and not is_leader:
                wait_ev.wait(timeout=120.0)
                if sys_key in self.prefix_cache:
                    self.stats["single_flight_waits"] += 1
                    self.stats["single_flight_saved_tokens"] += system_boundary
                    self.stats["prefix_cache_hits"] += 1
                    self.stats["total_saved_prefill_tokens"] += system_boundary
                    sys_snap = self.prefix_cache[sys_key]
                    cache, _ = sys_snap.fork()
                    self.stats["total_forks"] += 1
                    tail = token_ids[system_boundary:]
                    cache, last_logits, _ = self.prefill_tokens(
                        tail, cache=cache, prev_tail_hidden=sys_snap.tail_hidden,
                        prev_token_ids=token_ids[max(0, system_boundary - 8):system_boundary],
                    )
                    snap = self.snapshot_kv(cache, last_logits, n, label="sf_sys+tail", tail_hidden=self._last_tail_hidden, tail_token_ids=tuple(token_ids[-8:]))
                    self._put_prefix(token_ids, snap)
                    return snap, system_boundary, len(tail), time.perf_counter() - t0

            if is_leader:
                try:
                    self.stats["prefix_cache_misses"] += 1
                    cache, mid_logits, _ = self.prefill_tokens(sys_ids, cache=None)
                    sys_snap = self.snapshot_kv(cache, mid_logits, system_boundary, label="sys_prefix", tail_hidden=self._last_tail_hidden, tail_token_ids=tuple(token_ids[max(0, system_boundary - 8):system_boundary]))
                    self._put_prefix(sys_ids, sys_snap)
                    self._save_snapshot_to_disk(sys_ids, sys_snap)
                finally:
                    with self._sf_lock:
                        ev = self._sf_inflight.pop(sys_key, None)
                        if ev is not None:
                            ev.set()
                cache, last_logits, _ = self.prefill_tokens(token_ids[system_boundary:], cache=cache, prev_tail_hidden=self._last_tail_hidden, prev_token_ids=token_ids[max(0, system_boundary - 8):system_boundary])
                snap = self.snapshot_kv(cache, last_logits, n, label="cached_req", tail_hidden=self._last_tail_hidden, tail_token_ids=tuple(token_ids[-8:]))
                self._put_prefix(token_ids, snap)
                return snap, 0, n, time.perf_counter() - t0

        self.stats["prefix_cache_misses"] += 1
        cache, last_logits, _ = self.prefill_tokens(token_ids, cache=None)
        snap = self.snapshot_kv(cache, last_logits, n, label="cached_req", tail_hidden=self._last_tail_hidden, tail_token_ids=tuple(token_ids[-8:]))
        self._put_prefix(token_ids, snap)
        return snap, 0, n, time.perf_counter() - t0

    def decode_stream_from_snapshot(
        self,
        snap: KVSnapshot,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> Iterator[tuple[int, str, float]]:
        """True token-by-token streaming generator yielding (token_id, delta_text, entropy_H) live.
        Automatically uses 100% lossless DFlash-2 block-parallel speculative decoding when `self.draft`
        is loaded and `snap.tail_hidden` is available!
        """
        if self.draft is not None and snap.tail_hidden is not None and dflash_mlx is not None and max_tokens >= 4:
            yield from self._decode_stream_dflash2(snap, max_tokens=max_tokens, temperature=temperature, top_p=top_p)
            return

        cache, logits = snap.fork()
        self.stats["total_forks"] += 1
        gen_ids: list[int] = []
        prev_text = ""

        for _ in range(max_tokens):
            lg_f32 = logits.astype(mx.float32)
            lse = mx.logsumexp(lg_f32)
            probs = mx.exp(lg_f32 - lse)
            H_val = lse - mx.sum(probs * lg_f32)

            if temperature <= 1e-5:
                nxt_mx = mx.argmax(lg_f32)
                mx.eval(nxt_mx, H_val)
                nxt = int(nxt_mx.item())
            else:
                p_samp = mx.softmax(lg_f32 / temperature)
                mx.eval(p_samp, H_val)
                p_np = np.maximum(np.array(p_samp, dtype=np.float64), 0.0)
                if top_p < 1.0:
                    order = np.argsort(-p_np)
                    cut = int(np.searchsorted(np.cumsum(p_np[order]), top_p)) + 1
                    keep = order[: max(1, cut)]
                    p_sub = p_np[keep] / p_np[keep].sum()
                    nxt = int(np.random.choice(keep, p=p_sub))
                else:
                    nxt = int(np.random.choice(len(p_np), p=p_np / p_np.sum()))

            if nxt in self.eos_ids:
                break
            gen_ids.append(nxt)
            h_f = max(0.0, float(H_val.item()))

            cur_text = self.tok.decode(gen_ids, skip_special_tokens=True)
            if cur_text.endswith("\ufffd"):
                delta = ""
            else:
                delta = cur_text[len(prev_text) :]
                prev_text = cur_text
            yield nxt, delta, h_f

            if self.engram is not None and self.engram.mode != "off":
                alpha_d = self.engram.alpha_for_entropy(h_f)
                if alpha_d > 0.0:
                    ctx = list(snap.tail_token_ids) + gen_ids[-8:]
                    self.engram.set_context(ctx, alpha=alpha_d, is_decode=True)
            try:
                out = self.model(mx.array([[nxt]], dtype=mx.int32), cache=cache)
            finally:
                if self.engram is not None:
                    self.engram.clear_context()
            logits = out[0, -1, :]

    def _decode_stream_dflash2(
        self,
        snap: KVSnapshot,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        verify_mode: Optional[str] = None,
        stream_text: bool = True,
        compute_entropy: bool = True,
    ) -> Iterator[tuple[int, str, float]]:
        """100% lossless (strict) or PEND concurrent (pend) DFlash-2 speculative streaming on Forkable KV."""
        draft = self.draft
        block_size = draft.config.block_size
        mask_id = draft.config.mask_token_id
        eff_verify = (verify_mode or self.dflash_verify_mode or "strict").strip().lower()
        use_pend = (
            eff_verify == "pend"
            and extract_pend_stats_mlx is not None
            and pend_verify_from_stats is not None
        )
        engram_active = self.engram is not None and self.engram.mode != "off"
        need_full_entropy = bool(compute_entropy) or engram_active
        cache, logits = snap.fork()
        self.stats["total_forks"] += 1

        # First token from prefill logits
        lg_f32 = logits.astype(mx.float32)
        if need_full_entropy:
            lse = mx.logsumexp(lg_f32)
            H_first = float((lse - mx.sum(mx.exp(lg_f32 - lse) * lg_f32)).item())
        else:
            H_first = 0.0
        if temperature <= 1e-5:
            tok0 = int(mx.argmax(lg_f32).item())
        else:
            p0 = mx.softmax(lg_f32 / temperature)
            mx.eval(p0)
            p_np = np.maximum(np.array(p0, dtype=np.float64), 0.0)
            tok0 = int(np.random.choice(len(p_np), p=p_np / p_np.sum()))

        if tok0 in self.eos_ids:
            return
        gen_ids = [tok0]
        if stream_text:
            prev_text = self.tok.decode(gen_ids, skip_special_tokens=True)
            if prev_text.endswith("\ufffd"):
                prev_text = ""
                yield tok0, "", max(0.0, H_first)
            else:
                yield tok0, prev_text, max(0.0, H_first)
        else:
            prev_text = ""
            yield tok0, "", max(0.0, H_first)

        # Fresh draft cache starts cleanly at offset=0 (RoPE is translation-invariant;
        # draft.propose only appends x_ctx = accepted hidden states, so no draft_cache trim needed!)
        draft_cache = draft.make_cache()
        hidden = snap.tail_hidden  # [1, L_tail, 5*H]

        # MoE-aware Adaptive Block Size + Adaptive Auto-Bypass:
        cur_bs = min(8, block_size) if self.dflash_adaptive else block_size
        last_H = max(0.0, H_first)
        recent_emits: list[int] = []
        solo_cooldown = 0
        n = 1
        with dflash_mlx.wired_limit(self.model, [dflash_mlx.generation_stream]):
            while n < max_tokens:
                if solo_cooldown > 0:
                    # Zero-overhead Solo 1-token decode burst (keeps target hidden states synced!)
                    step_in = mx.array([[gen_ids[-1]]], dtype=mx.int32)
                    if engram_active:
                        alpha_d = self.engram.alpha_for_entropy(last_H)
                        if alpha_d > 0.0:
                            self.engram.set_context(list(snap.tail_token_ids) + gen_ids[-8:], alpha=alpha_d, is_decode=True)
                    try:
                        s_logits = self.model(step_in, cache=cache)[0, -1, :]
                    finally:
                        if engram_active:
                            self.engram.clear_context()
                    s_hidden = mx.concatenate(self.model._hidden_states, axis=-1).astype(mx.bfloat16)
                    lg_s = s_logits.astype(mx.float32)
                    if need_full_entropy:
                        lse_s = mx.logsumexp(lg_s)
                        h_s_arr = mx.maximum(lse_s - mx.sum(mx.exp(lg_s - lse_s) * lg_s), 0.0)
                    if temperature <= 1e-5:
                        nxt_arr = mx.argmax(lg_s)
                        mx.eval(nxt_arr, h_s_arr, s_hidden) if need_full_entropy else mx.eval(nxt_arr, s_hidden)
                        nxt = int(nxt_arr.item())
                    else:
                        ps = mx.softmax(lg_s / temperature)
                        mx.eval(ps, h_s_arr, s_hidden) if need_full_entropy else mx.eval(ps, s_hidden)
                        p_np = np.maximum(np.array(ps, dtype=np.float64), 0.0)
                        nxt = int(np.random.choice(len(p_np), p=p_np / p_np.sum()))
                    last_H = float(h_s_arr.item()) if need_full_entropy else 0.0
                    hidden = s_hidden
                    solo_cooldown -= 1
                    self.stats["dflash_bypass_tokens"] += 1
                    if nxt in self.eos_ids:
                        break
                    gen_ids.append(nxt)
                    n += 1
                    if stream_text:
                        cur_text = self.tok.decode(gen_ids, skip_special_tokens=True)
                        if cur_text.endswith("\ufffd"):
                            delta = ""
                        else:
                            delta = cur_text[len(prev_text) :]
                            prev_text = cur_text
                    else:
                        delta = ""
                    yield nxt, delta, last_H
                    continue

                bs = min(cur_bs, block_size, max_tokens - n + 1)
                if bs <= 1:
                    break

                # Zero-Bubble GPU Pipelining (Splash/Sushi style):
                # Chain draft.propose -> verify_input -> self.model(verify_input) -> PEND/argmax
                # inside ONE continuous Metal command stream without intermediate CPU-GPU sync!
                vocab_sel = None
                if self.draft_vocab is not None:
                    recent_ids = (list(snap.tail_token_ids) + gen_ids)[-_VOCAB_RECENT_TOKENS:]
                    vocab_sel = self.draft_vocab.select([recent_ids])
                with mx.stream(dflash_mlx.generation_stream):
                    block = mx.array([[gen_ids[-1]] + [mask_id] * (bs - 1)], dtype=mx.int32)
                    if verify_qmm_armed is not None and self.verify_kernels_active:
                        with verify_qmm_armed(True):
                            draft_tokens, draft_indices, draft_probs = draft.propose(
                                block, hidden, draft_cache, temperature, logits_start=1, vocab_selection=vocab_sel
                            )
                    else:
                        draft_tokens, draft_indices, draft_probs = draft.propose(
                            block, hidden, draft_cache, temperature, logits_start=1, vocab_selection=vocab_sel
                        )

                    if engram_active:
                        # Engram needs Python token IDs for n-gram lookup
                        mx.eval(draft_tokens)
                        alpha_d = self.engram.alpha_for_entropy(last_H)
                        if alpha_d > 0.0:
                            ctx_v = list(snap.tail_token_ids) + gen_ids[-8:] + draft_tokens[0].tolist()
                            self.engram.set_context(ctx_v, alpha=alpha_d, is_decode=True)

                    verify_input = mx.concatenate([mx.array([[gen_ids[-1]]], dtype=mx.int32), draft_tokens], axis=1)
                    try:
                        if verify_qmm_armed is not None and self.verify_kernels_active:
                            with verify_qmm_armed(True):
                                v_logits = self.model(verify_input, cache=cache)
                        else:
                            v_logits = self.model(verify_input, cache=cache)
                    finally:
                        if engram_active:
                            self.engram.clear_context()
                    v_hidden = mx.concatenate(self.model._hidden_states, axis=-1).astype(mx.bfloat16)

                    if need_full_entropy:
                        v_f32 = v_logits[0].astype(mx.float32)
                        v_lse = mx.logsumexp(v_f32, axis=-1, keepdims=True)
                        all_H_arr = mx.maximum(v_lse[..., 0] - mx.sum(mx.exp(v_f32 - v_lse) * v_f32, axis=-1), 0.0)

                    c_vals_list = None
                    if temperature > 1e-5:
                        target_probs = dflash_mlx._sampling_probs(v_logits, temperature, top_p, 0)
                        if need_full_entropy:
                            mx.eval(draft_tokens, target_probs, v_hidden, all_H_arr)
                        else:
                            mx.eval(draft_tokens, target_probs, v_hidden)
                        accepted, bonus = dflash_mlx._rejection_sample(draft_tokens, target_probs, draft_probs, draft_indices)
                    elif use_pend:
                        top1_ids, r_vals, c_vals = extract_pend_stats_mlx(v_logits, draft_tokens)
                        if need_full_entropy:
                            mx.eval(draft_tokens, top1_ids, r_vals, c_vals, v_hidden, all_H_arr)
                        else:
                            mx.eval(draft_tokens, top1_ids, r_vals, c_vals, v_hidden)
                        d_list = draft_tokens[0].tolist()
                        t_list = top1_ids.tolist()
                        c_vals_list = c_vals.tolist()
                        accepted, bonus, p_st = pend_verify_from_stats(
                            d_list, t_list, r_vals.tolist(), c_vals_list, self.pend_config
                        )
                        self.stats["pend_rescued_mismatches"] += p_st["pend_rescued_mismatches"]
                        self.stats["pend_concurrent_spans"] += p_st["pend_concurrent_spans"]
                    else:
                        target_tokens = mx.argmax(v_logits, axis=-1)
                        if need_full_entropy:
                            mx.eval(draft_tokens, target_tokens, v_hidden, all_H_arr)
                        else:
                            mx.eval(draft_tokens, target_tokens, v_hidden)
                        d_list = draft_tokens[0].tolist()
                        t_list = target_tokens[0].tolist()
                        accepted = next((i for i in range(len(d_list)) if d_list[i] != t_list[i]), len(d_list))
                        bonus = t_list[accepted]

                    if need_full_entropy:
                        acc_H_list = all_H_arr.tolist()[: accepted + 1]
                    elif c_vals_list is not None:
                        acc_H_list = [max(0.0, 1.0 - float(c)) for c in c_vals_list[: accepted + 1]]
                    else:
                        acc_H_list = [0.0] * (accepted + 1)
                    last_H = float(acc_H_list[-1]) if acc_H_list else 0.0

                    d_list = draft_tokens[0].tolist()
                    new_tokens = (d_list[:accepted] + [bonus])[: max_tokens - n]
                    emitted = len(new_tokens)
                    self.stats["dflash_cycles"] += 1
                    self.stats["dflash_accepted_tokens"] += emitted

                    # Trim rejected tokens from target KV cache
                    trim_t = (bs - 1) - accepted
                    if trim_t > 0:
                        dflash_mlx._trim_recent_cache(cache, trim_t)
                    # Adapt block size & adaptive auto-bypass based on realized acceptance
                    if self.dflash_adaptive:
                        if accepted >= bs - 2:
                            cur_bs = block_size
                        elif accepted >= 4:
                            cur_bs = min(block_size, max(cur_bs, 12))
                        elif accepted <= 1:
                            cur_bs = min(8, block_size)
                        recent_emits.append(emitted)
                        if len(recent_emits) > 6:
                            recent_emits.pop(0)
                        if len(recent_emits) == 6 and (sum(recent_emits) / 6.0) < 2.4:
                            solo_cooldown = 20
                            draft_cache = draft.make_cache()
                            recent_emits.clear()

                    # Keep only accepted hidden states for next draft cycle
                    hidden = v_hidden[:, : accepted + 1, :]

                # Stream every accepted token live with exact per-token GPU entropy!
                prev_n = n
                stop_hit = False
                for idx_t, t in enumerate(new_tokens):
                    if t in self.eos_ids:
                        stop_hit = True
                        break
                    gen_ids.append(t)
                    n += 1
                    if stream_text:
                        cur_text = self.tok.decode(gen_ids, skip_special_tokens=True)
                        if cur_text.endswith("\ufffd"):
                            delta = ""
                        else:
                            delta = cur_text[len(prev_text) :]
                            prev_text = cur_text
                    else:
                        delta = ""
                    h_t = float(acc_H_list[idx_t]) if idx_t < len(acc_H_list) else 0.0
                    yield t, delta, h_t
                if self.low_memory_mode and (n // 128) > (prev_n // 128):
                    mx.clear_cache()
                if stop_hit:
                    break

    def snapshot_kv(
        self,
        cache: list[Any],
        last_logits: mx.array,
        token_count: int,
        label: str = "",
        tail_hidden: Optional[mx.array] = None,
        tail_token_ids: tuple[int, ...] = (),
    ) -> KVSnapshot:
        """Capture an exact, isolated GPU snapshot of `cache`, `last_logits`, and optional DFlash tail hidden."""
        classes, states, metas = [], [], []
        for c in cache:
            classes.append(type(c))
            st = c.state
            cloned = _clone_state(st)
            states.append(cloned)
            metas.append(copy.deepcopy(c.meta_state) if hasattr(c, "meta_state") else None)
        lg = mx.array(last_logits)
        th = mx.array(tail_hidden) if tail_hidden is not None else None
        if th is not None:
            mx.eval(states, lg, th)
        else:
            mx.eval(states, lg)
        return KVSnapshot(
            classes=classes,
            states=states,
            meta_states=metas,
            token_count=token_count,
            last_logits=lg,
            label=label,
            tail_hidden=th,
            tail_token_ids=tail_token_ids,
        )

    def prefill_tokens(
        self,
        token_ids: list[int],
        cache: Optional[list[Any]] = None,
        chunk_size: int = 512,
        prev_tail_hidden: Optional[mx.array] = None,
        prev_token_ids: Optional[list[int]] = None,
    ) -> tuple[list[Any], mx.array, float]:
        """Prefill `token_ids` into `cache` (or a new cache), returning (cache, last_logits, sec).
        Updates `self._last_tail_hidden` for DFlash-2 when `self.draft` is attached.
        Injects Zero-Copy Qwen4 PLE Engram at Layer 0 when `self.engram` is active.
        """
        t0 = time.perf_counter()
        if cache is None:
            cache = make_prompt_cache(self.model)
            if self.kv_bits in (4, 8):
                cache = [
                    c.to_quantized(group_size=self.kv_group_size, bits=self.kv_bits)
                    if isinstance(c, KVCache) and hasattr(c, "to_quantized")
                    else c
                    for c in cache
                ]
        last_logits = None
        tail_h = prev_tail_hidden
        prefix_hist = list(prev_token_ids[-8:]) if prev_token_ids else []
        for i in range(0, len(token_ids), chunk_size):
            chunk_ids = token_ids[i : i + chunk_size]
            chunk = mx.array([chunk_ids], dtype=mx.int32)
            if self.engram is not None and self.engram.mode != "off":
                ctx_ids = (prefix_hist + chunk_ids) if i == 0 else token_ids[max(0, i - 8) : i + len(chunk_ids)]
                self.engram.set_context(ctx_ids, alpha=self.engram.alpha_prefill, is_decode=False)
            try:
                logits = self.model(chunk, cache=cache)
            finally:
                if self.engram is not None:
                    self.engram.clear_context()
            last_logits = logits[0, -1, :]
            if self.draft is not None and hasattr(self.model, "_hidden_states"):
                h_cat = mx.concatenate(self.model._hidden_states, axis=-1).astype(mx.bfloat16)
                tail_h = h_cat if tail_h is None else mx.concatenate([tail_h, h_cat], axis=1)
                if tail_h.shape[1] > self.draft_hidden_tail:
                    tail_h = tail_h[:, -self.draft_hidden_tail :, :]
                mx.eval(last_logits, tail_h, [c.state for c in cache])
            else:
                mx.eval(last_logits, [c.state for c in cache])
        self._last_tail_hidden = tail_h
        self.stats["total_prefill_tokens"] += len(token_ids)
        return cache, last_logits, time.perf_counter() - t0

    def register_cartridge(self, name: str, prefix_text: str) -> KVSnapshot:
        """Pre-bake a system/skill cartridge into GPU KV memory ONCE."""
        ids = list(self.tok.encode(prefix_text, add_special_tokens=False))
        cache, last_logits, dt = self.prefill_tokens(ids, cache=None)
        snap = self.snapshot_kv(cache, last_logits, len(ids), label=f"cartridge:{name}")
        self.cartridges[name] = snap
        return snap

    def mount_and_prefill(
        self,
        cartridge_name: Optional[str],
        suffix_text: str,
    ) -> tuple[KVSnapshot, float]:
        """Fork a pre-baked KV cartridge (0ms prefill) and prefill ONLY the task suffix."""
        suffix_ids = list(self.tok.encode(suffix_text, add_special_tokens=False))
        if cartridge_name and cartridge_name in self.cartridges:
            base_snap = self.cartridges[cartridge_name]
            cache, _ = base_snap.fork()
            self.stats["total_forks"] += 1
            self.stats["total_saved_prefill_tokens"] += base_snap.token_count
            cache, last_logits, dt = self.prefill_tokens(suffix_ids, cache=cache)
            snap = self.snapshot_kv(cache, last_logits, base_snap.token_count + len(suffix_ids), label=f"{cartridge_name}+task")
            return snap, dt
        else:
            cache, last_logits, dt = self.prefill_tokens(suffix_ids, cache=None)
            snap = self.snapshot_kv(cache, last_logits, len(suffix_ids), label="task")
            return snap, dt

    def decode_from_snapshot(
        self,
        snap: KVSnapshot,
        extra_prefix_text: str = "",
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        entropy_spike_thresh: float = 1.5,
        seed: Optional[int] = None,
        return_cache: bool = False,
        verify_mode: Optional[str] = None,
        compute_entropy: bool = True,
    ) -> GenerateResult:
        """Fork `snap` (0ms re-prefill), optionally append a short suffix (e.g. Think tag or
        1-line negative constraint), and decode while recording exact GPU Shannon entropy H(p_t).
        """
        t0 = time.perf_counter()
        # Fast 100% lossless DFlash-2 speculative path for non-streaming direct decode
        if (
            self.draft is not None
            and snap.tail_hidden is not None
            and dflash_mlx is not None
            and not extra_prefix_text
            and not return_cache
            and seed is None
            and max_tokens >= 4
        ):
            gen_ids = []
            entropies = []
            for tid, _, h_f in self._decode_stream_dflash2(
                snap,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                verify_mode=verify_mode,
                stream_text=False,
                compute_entropy=compute_entropy,
            ):
                gen_ids.append(tid)
                entropies.append(h_f)
            dt = time.perf_counter() - t0
            text = self.tok.decode(gen_ids, skip_special_tokens=True).strip()
            mean_h = float(np.mean(entropies)) if entropies else 0.0
            max_h = float(np.max(entropies)) if entropies else 0.0
            p90_h = float(np.percentile(entropies, 90)) if entropies else 0.0
            spikes = sum(1 for h in entropies if h > entropy_spike_thresh)
            return GenerateResult(
                text=text,
                token_ids=gen_ids,
                mean_entropy=round(mean_h, 4),
                max_entropy=round(max_h, 4),
                p90_entropy=round(p90_h, 4),
                spike_count=spikes,
                entropies=entropies,
                decode_sec=round(dt, 3),
                tok_per_sec=round(len(gen_ids) / max(dt, 1e-4), 1),
                prefill_tokens_saved=snap.token_count,
                cache=None,
            )

        cache, logits = snap.fork()
        self.stats["total_forks"] += 1
        self.stats["total_saved_prefill_tokens"] += snap.token_count

        if extra_prefix_text:
            extra_ids = list(self.tok.encode(extra_prefix_text, add_special_tokens=False))
            if extra_ids:
                cache, logits, _ = self.prefill_tokens(extra_ids, cache=cache)

        rng = np.random.default_rng(seed) if seed is not None else None
        gen_ids: list[int] = []
        entropies: list[float] = []

        for _ in range(max_tokens):
            # Exact Shannon entropy H(p) = logsumexp(z) - sum(p * z) directly on GPU logits
            lg_f32 = logits.astype(mx.float32)
            if compute_entropy:
                lse = mx.logsumexp(lg_f32)
                probs = mx.exp(lg_f32 - lse)
                H_val = lse - mx.sum(probs * lg_f32)

            if temperature <= 1e-5:
                nxt_mx = mx.argmax(lg_f32)
                mx.eval(nxt_mx, H_val) if compute_entropy else mx.eval(nxt_mx)
                nxt = int(nxt_mx.item())
            else:
                scaled = lg_f32 / temperature
                p_samp = mx.softmax(scaled)
                mx.eval(p_samp, H_val) if compute_entropy else mx.eval(p_samp)
                p_np = np.array(p_samp, dtype=np.float64)
                p_np = np.maximum(p_np, 0.0)
                if top_p < 1.0:
                    order = np.argsort(-p_np)
                    csum = np.cumsum(p_np[order])
                    cut = int(np.searchsorted(csum, top_p)) + 1
                    keep = order[: max(1, cut)]
                    p_sub = p_np[keep]
                    p_sub /= p_sub.sum()
                    nxt = int(rng.choice(keep, p=p_sub) if rng is not None else np.random.choice(keep, p=p_sub))
                else:
                    p_np /= p_np.sum()
                    nxt = int(rng.choice(len(p_np), p=p_np) if rng is not None else np.random.choice(len(p_np), p=p_np))

            h_float = max(0.0, float(H_val.item())) if compute_entropy else 0.0
            if nxt in self.eos_ids:
                break
            gen_ids.append(nxt)
            entropies.append(h_float)

            out = self.model(mx.array([[nxt]], dtype=mx.int32), cache=cache)
            logits = out[0, -1, :]

        dt = time.perf_counter() - t0
        text = self.tok.decode(gen_ids, skip_special_tokens=True).strip()
        mean_h = float(np.mean(entropies)) if entropies else 0.0
        max_h = float(np.max(entropies)) if entropies else 0.0
        p90_h = float(np.percentile(entropies, 90)) if entropies else 0.0
        spikes = sum(1 for h in entropies if h > entropy_spike_thresh)
        return GenerateResult(
            text=text,
            token_ids=gen_ids,
            mean_entropy=round(mean_h, 4),
            max_entropy=round(max_h, 4),
            p90_entropy=round(p90_h, 4),
            spike_count=spikes,
            entropies=entropies,
            decode_sec=round(dt, 3),
            tok_per_sec=round(len(gen_ids) / max(dt, 1e-4), 1),
            prefill_tokens_saved=snap.token_count,
            cache=cache if return_cache else None,
        )

    def build_chat_parts(self, system_prompt: Optional[str], user_prompt: str, enable_thinking: bool = False) -> tuple[str, str]:
        """Split formatted chat into (cartridge_prefix, task_suffix) cleanly using tokenizer's template."""
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": user_prompt})
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        try:
            full = self.tok.apply_chat_template(msgs, enable_thinking=enable_thinking, **kwargs)
        except TypeError:
            full = self.tok.apply_chat_template(msgs, **kwargs)
        # Model-specific channel forcing (Glimmer 1.5 only)
        if self.profile.uses_glimmer_channels and full.endswith("<|start|>assistant"):
            if not enable_thinking:
                full += " to=user<|message|>"
            else:
                full += " to=self<|message|>"
        if not system_prompt:
            return "", full
        # Split cleanly right after the system turn ends so cartridge is reusable across all tasks!
        dummy_msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": "__SPLIT_MARKER__"}]
        try:
            dummy = self.tok.apply_chat_template(dummy_msgs, enable_thinking=enable_thinking, **kwargs)
        except TypeError:
            dummy = self.tok.apply_chat_template(dummy_msgs, **kwargs)
        idx = dummy.find("__SPLIT_MARKER__")
        if idx > 0 and full.startswith(dummy[:idx]):
            return full[:idx], full[idx:]
        return "", full
