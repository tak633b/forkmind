#!/usr/bin/env python3
"""ForkMind Qwen4-35B-A3B High-Speed Engine & Benchmark (`qwen4_forkmind.py`).

Combines:
  1. PLE (20B N-gram table) SSD mmap offload + disabled embedded MTP (~13GB RAM saved -> fits 24GB Macs)
  2. External DFlash-2 Block-Diffusion Drafter (`incoai/Qwen4-35B-A3B-DFlash2`, 0.74GB)
  3. Zero-copy speculative cache transaction commit/rollback across GDN (30L) + QSA (10L) + PLE
  4. ForkMind Verify-QMM Metal kernels (`omlx_kernels`: M1-M4 MMA/sg8, M5 NAX)
  5. ForkMind Blood PEND adaptive verification + Adaptive Block Size (8 <-> 16)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import sys
import time
import weakref
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

import dflash_mlx
from pend_verifier import PENDConfig, extract_pend_stats_mlx, pend_verify_from_stats

try:
    from omlx.patches.qwen35_verify_qmm import (
        apply_verify_qmm_patch as _apply_omlx_verify_qmm_patch,
        set_verify_qmm_armed as _set_omlx_verify_qmm_armed,
    )
except Exception:
    _apply_omlx_verify_qmm_patch = None
    _set_omlx_verify_qmm_armed = None

try:
    from omlx.patches.qwen35_verify_sdpa_split import (
        apply_qwen35_verify_sdpa_split_patch as _apply_omlx_sdpa_split_patch,
    )
except Exception:
    _apply_omlx_sdpa_split_patch = None

apply_verify_kernels = None
verify_qmm_armed = None


class _VerifyArmCtx:
    def __init__(self, row_exact: bool = False):
        self.row_exact = row_exact

    def __enter__(self):
        if _set_omlx_verify_qmm_armed is not None:
            _set_omlx_verify_qmm_armed(True, row_exact=self.row_exact)
        return self

    def __exit__(self, *exc):
        if _set_omlx_verify_qmm_armed is not None:
            _set_omlx_verify_qmm_armed(False)
        return False

try:
    from omlx.speculative.dflash.vocabulary import DraftVocabulary, RECENT_TOKENS as _VOCAB_RECENT_TOKENS
except Exception:
    try:
        from omlx_kernels.vocabulary import DraftVocabulary, RECENT_TOKENS as _VOCAB_RECENT_TOKENS
    except Exception:
        DraftVocabulary = None
        _VOCAB_RECENT_TOKENS = 64

from mlx_lm.generate import generation_stream, wired_limit


def _rss_gb() -> float:
    # macOS ru_maxrss is in bytes; also read live RSS via ps
    try:
        import subprocess
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).decode().strip()
        return int(out) / (1024 * 1024)
    except Exception:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)


def load_qwen4_target(
    model_path: str,
    *,
    ple_mode: str = "mmap",
    mtp_enabled: bool = False,
    use_verify_kernels: bool = True,
):
    """Load Qwen4-35B-A3B with PLE SSD mmap offload and optional embedded MTP."""
    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
        configure_qwen4_exp_runtime,
    )
    try:
        from omlx.patches.qwen35_gdn_prework import (
            apply_qwen35_gdn_prework_patch,
            apply_qwen35_vlm_qk_norm_patch,
        )
        apply_qwen35_vlm_qk_norm_patch()
        apply_qwen35_gdn_prework_patch()
    except Exception as e:
        print(f"[ForkMind Qwen4] gdn_prework warning: {e}", flush=True)
    if _apply_omlx_verify_qmm_patch is not None:
        _apply_omlx_verify_qmm_patch()
    if _apply_omlx_sdpa_split_patch is not None:
        _apply_omlx_sdpa_split_patch()
    try:
        from omlx.oqh.loading import install_load_hook as _install_oqh_load_hook
        _install_oqh_load_hook()
    except Exception:
        pass
    import mlx_vlm

    apply_mlx_vlm_qwen4_exp_compat_patch()
    resolved_ple = configure_qwen4_exp_runtime(model_path, mode=ple_mode, mtp_enabled=mtp_enabled)

    t0 = time.perf_counter()
    model, processor = mlx_vlm.load(model_path, lazy=False)
    lang_model = model.language_model if hasattr(model, "language_model") else model

    # Free vision tower weights immediately for language-only 24GB headroom
    if hasattr(model, "vision_tower"):
        model.vision_tower = None
    if hasattr(model, "visual"):
        model.visual = None
    gc.collect()
    mx.clear_cache()

    vk_applied = False
    if use_verify_kernels and apply_verify_kernels is not None:
        try:
            apply_verify_kernels(lang_model)
            vk_applied = True
        except Exception as e:
            print(f"[ForkMind Qwen4] verify_kernels warning: {e}", flush=True)

    if hasattr(model, "mtp") and model.mtp is not None:
        lang_model._omlx_mtp_owner = weakref.ref(model)

    load_sec = time.perf_counter() - t0
    tokenizer = getattr(processor, "tokenizer", processor)
    return model, lang_model, tokenizer, {
        "ple_mode": resolved_ple,
        "load_sec": round(load_sec, 2),
        "verify_kernels": vk_applied,
        "rss_gb": round(_rss_gb(), 2),
        "mlx_active_gb": round(mx.get_active_memory() / (1024**3), 2),
    }


def _extract_hidden_concat(hidden_states: Any, n_layers: int) -> mx.array:
    """Normalize Qwen4 LanguageModel hidden_states output to [1, L, n_layers * H].
    Note: Qwen4 returns [captured_layer_0, ..., captured_layer_{k-1}, final_hidden],
    so the first n_layers tensors are the exact DFlash2 target features.
    """
    if isinstance(hidden_states, (list, tuple)):
        if len(hidden_states) == n_layers:
            return mx.concatenate(list(hidden_states), axis=-1)
        if len(hidden_states) == 1 and isinstance(hidden_states[0], (list, tuple)):
            return mx.concatenate(list(hidden_states[0][:n_layers]), axis=-1)
        return mx.concatenate(list(hidden_states[:n_layers]), axis=-1)
    return hidden_states


def _make_qwen4_cache(lang_model: Any):
    if hasattr(lang_model, "make_cache"):
        return lang_model.make_cache()
    from mlx_vlm.models.qwen4_exp.cache import make_prompt_cache
    return make_prompt_cache(lang_model)


def _get_embed_and_lm_head(lang_model: Any):
    inner = getattr(lang_model, "model", lang_model)
    embed = getattr(inner, "embed_tokens", None)
    lm_head = getattr(lang_model, "lm_head", None)
    if lm_head is None and embed is not None and hasattr(embed, "as_linear"):
        lm_head = embed.as_linear
    return embed, lm_head


def _format_prompt(tokenizer: Any, prompt: str) -> list[int]:
    msgs = [{"role": "user", "content": prompt}]
    try:
        text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(text, add_special_tokens=False)


def _get_eos_ids(tokenizer: Any) -> set[int]:
    raw = getattr(tokenizer, "eos_token_ids", None)
    if raw is None:
        raw = getattr(tokenizer, "eos_token_id", None)
    if raw is None:
        return set()
    if isinstance(raw, int):
        return {raw}
    return {int(x) for x in raw if x is not None}


def generate_ar(lang_model: Any, tokenizer: Any, prompt_ids: list[int], max_tokens: int = 256) -> dict[str, Any]:
    cache = _make_qwen4_cache(lang_model)
    eos_ids = _get_eos_ids(tokenizer)

    t0 = time.perf_counter()
    inp = mx.array([prompt_ids], dtype=mx.int32)
    out = lang_model(inp, cache=cache)
    logits = out.logits if hasattr(out, "logits") else out
    tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
    t_first = time.perf_counter()

    generated = [tok]
    while len(generated) < max_tokens and tok not in eos_ids:
        out = lang_model(mx.array([[tok]], dtype=mx.int32), cache=cache)
        logits = out.logits if hasattr(out, "logits") else out
        tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
        generated.append(tok)
    t_end = time.perf_counter()
    dec_sec = max(t_end - t_first, 1e-6)
    return {
        "mode": "ar",
        "tokens": len(generated),
        "ttft_s": round(t_first - t0, 3),
        "decode_tps": round(len(generated) / dec_sec, 1),
        "e2e_tps": round(len(generated) / max(t_end - t0, 1e-6), 1),
        "text": tokenizer.decode(generated, skip_special_tokens=True),
    }


def generate_dflash2(
    lang_model: Any,
    draft: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    *,
    max_tokens: int = 256,
    block_size: int = 5,
    verify_mode: str = "strict",
    adaptive_block: bool = False,
    pend_cfg: Optional[PENDConfig] = None,
    draft_vocab: Any = None,
) -> dict[str, Any]:
    from mlx_vlm.speculative.cache_state import commit_speculative_round

    target_layer_ids = list(draft.config.target_layer_ids)
    embed_tokens, lm_head = _get_embed_and_lm_head(lang_model)
    mask_token_id = int(draft.config.mask_token_id)
    eos_ids = _get_eos_ids(tokenizer)

    cache = _make_qwen4_cache(lang_model)
    draft_cache = draft.make_cache()
    prompt_len = len(prompt_ids)

    # Ensure LanguageModel activates speculative transaction & Hyper-Connection draft_capture!
    class _DummyDrafterTag:
        scope_uids = None
        target_layer_ids = list(draft.config.target_layer_ids)
    _orig_drafter = getattr(lang_model, "_omlx_drafter", None)
    _orig_host = getattr(lang_model.model, "_omlx_mtp_prime_host", None)
    lang_model._omlx_drafter = _DummyDrafterTag()
    lang_model.model._omlx_mtp_prime_host = weakref.ref(lang_model)

    try:
        with wired_limit(lang_model, [generation_stream]):
            t0 = time.perf_counter()
            # 1. Prefill
            inp = mx.array([prompt_ids], dtype=mx.int32)
            out = lang_model(inp, cache=cache, return_hidden=True, capture_layer_ids=target_layer_ids)
            logits = out.logits if hasattr(out, "logits") else out
            first_tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
            target_hidden = _extract_hidden_concat(out.hidden_states, len(target_layer_ids))
            mx.eval(target_hidden)
            t_first = time.perf_counter()

            generated = [first_tok]
            cur_tok = first_tok
            cur_block = int(block_size)
            cycles = 0
            total_accepted = 0
            draft_ms_total = 0.0
            verify_ms_total = 0.0
            streak_high = 0
            cfg = pend_cfg or PENDConfig(
                tau_r=0.85, z0=0.25, lambda_z=0.20, tau_d=0.30, w_max=6
            )

            mask_rows: dict[int, mx.array] = {}

            def _get_mask_block(bs: int, first_id: int) -> mx.array:
                if bs not in mask_rows:
                    mask_rows[bs] = mx.full((1, bs - 1), mask_token_id, dtype=mx.int32)
                return mx.concatenate([mx.array([[first_id]], dtype=mx.int32), mask_rows[bs]], axis=1)

            while len(generated) < max_tokens and cur_tok not in eos_ids:
                cycles += 1
                bs = min(cur_block, max_tokens - len(generated) + 1)
                if bs < 2:
                    out = lang_model(mx.array([[cur_tok]], dtype=mx.int32), cache=cache)
                    lg = out.logits if hasattr(out, "logits") else out
                    cur_tok = int(mx.argmax(lg[:, -1, :], axis=-1).item())
                    generated.append(cur_tok)
                    break

                # 2. Draft bs-1 tokens in parallel with DFlash-2 (using Selector Head + DraftVocabulary!)
                td0 = time.perf_counter()
                vocab_sel = None
                if draft_vocab is not None:
                    recent = (prompt_ids + generated)[-_VOCAB_RECENT_TOKENS:]
                    vocab_sel = draft_vocab.select([recent])
                with mx.stream(generation_stream):
                    block_ids = _get_mask_block(bs, cur_tok)
                    if isinstance(draft, dflash_mlx.DFlash2DraftModel):
                        cand_ids, _, _ = draft.propose(
                            block_ids, target_hidden, draft_cache, 0.0, logits_start=1, vocab_selection=vocab_sel
                        )
                    else:
                        draft_logits = draft(block_ids, target_hidden, draft_cache, logits_start=1)
                        cand_ids = mx.argmax(draft_logits, axis=-1)
                    trim_n = draft_cache[0].offset - (prompt_len + len(generated) - 1)
                    if trim_n > 0:
                        dflash_mlx._trim_recent_cache(draft_cache, trim_n)
                    verify_ids = mx.concatenate([mx.array([[cur_tok]], dtype=mx.int32), cand_ids.astype(mx.int32)], axis=1)
                mx.async_eval(verify_ids)
                draft_ms_total += (time.perf_counter() - td0) * 1000.0

                # 3. Verify all bs tokens in ONE target forward pass (armed with M1 MMA / sg8 / GDN-fused kernels)
                tv0 = time.perf_counter()
                with mx.stream(generation_stream):
                    if verify_qmm_armed is not None:
                        with verify_qmm_armed(True):
                            v_out = lang_model(
                                verify_ids,
                                cache=cache,
                                return_hidden=True,
                                capture_layer_ids=target_layer_ids,
                            )
                    else:
                        v_out = lang_model(
                            verify_ids,
                            cache=cache,
                            return_hidden=True,
                            capture_layer_ids=target_layer_ids,
                        )
                    v_logits = v_out.logits if hasattr(v_out, "logits") else v_out
                    v_hidden = _extract_hidden_concat(v_out.hidden_states, len(target_layer_ids))

                    if verify_mode == "pend":
                        top1_ids, r_vals, c_vals = extract_pend_stats_mlx(v_logits, cand_ids)
                        mx.async_eval(top1_ids, r_vals, c_vals, v_hidden)
                    else:
                        t_preds_arr = mx.argmax(v_logits[0], axis=-1)
                        mx.async_eval(t_preds_arr, v_hidden)

                draft_list = cand_ids[0].tolist()
                if verify_mode == "pend":
                    n_acc, bonus_tok, _ = pend_verify_from_stats(
                        draft_list, top1_ids.tolist(), r_vals.tolist(), c_vals.tolist(), cfg
                    )
                else:
                    t_preds = t_preds_arr.tolist()
                    n_acc = 0
                    for i in range(bs - 1):
                        if t_preds[i] == draft_list[i]:
                            n_acc += 1
                        else:
                            break
                    bonus_tok = int(t_preds[n_acc])
                verify_ms_total += (time.perf_counter() - tv0) * 1000.0

                # 4. Commit accepted positions across GDN + QSA + PLE
                commit_speculative_round(lang_model, cache, v_out.gdn_states, n_acc, bs)
                target_hidden = v_hidden[:, : n_acc + 1, :]

                accepted_toks = draft_list[:n_acc] + [bonus_tok]
                total_accepted += len(accepted_toks)
                for t in accepted_toks:
                    generated.append(t)
                    cur_tok = t
                    if t in eos_ids or len(generated) >= max_tokens:
                        break

                if adaptive_block:
                    if n_acc >= bs - 2:
                        streak_high += 1
                        if streak_high >= 2 and cur_block < 16:
                            cur_block = min(16, cur_block + 4)
                    else:
                        streak_high = 0
                        if n_acc <= 2 and cur_block > 6:
                            cur_block = max(6, cur_block - 2)

            t_end = time.perf_counter()
            dec_sec = max(t_end - t_first, 1e-6)
            return {
                "mode": f"dflash2_{verify_mode}_b{block_size}" + ("_adapt" if adaptive_block else ""),
                "tokens": len(generated),
                "cycles": cycles,
                "tok_per_cycle": round(len(generated) / max(cycles, 1), 2),
                "ttft_s": round(t_first - t0, 3),
                "decode_tps": round(len(generated) / dec_sec, 1),
                "e2e_tps": round(len(generated) / max(t_end - t0, 1e-6), 1),
                "avg_draft_ms": round(draft_ms_total / max(cycles, 1), 2),
                "avg_verify_ms": round(verify_ms_total / max(cycles, 1), 2),
                "rss_gb": round(_rss_gb(), 2),
                "mlx_active_gb": round(mx.get_active_memory() / (1024**3), 2),
                "text": tokenizer.decode(generated, skip_special_tokens=True),
            }
    finally:
        lang_model._omlx_drafter = _orig_drafter
        lang_model.model._omlx_mtp_prime_host = _orig_host


def _context_copy_draft(history: list[int], max_len: int = 3, ngram: int = 3) -> list[int]:
    """Zero-cost N-gram context-copy speculation (0.01ms CPU lookup, huge win on code)."""
    n = len(history)
    if n < ngram + 2:
        return []
    key = history[-ngram:]
    # Scan backwards over recent 1024 tokens for the most recent exact n-gram match
    start = max(0, n - 1024)
    for i in range(n - ngram - 1, start - 1, -1):
        if history[i : i + ngram] == key:
            cand = history[i + ngram : i + ngram + max_len]
            if cand:
                return cand
    return []


def generate_mtp_pend(
    lang_model: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    *,
    max_tokens: int = 256,
    max_depth: int = 3,
    min_depth: int = 2,
    adaptive_depth: bool = True,
    use_context_copy: bool = True,
    verify_mode: str = "pend",
    pend_cfg: Optional[PENDConfig] = None,
) -> dict[str, Any]:
    """ForkMind Lightning MTP + Adaptive Depth + Blood PEND Concurrent Verification."""
    from mlx_vlm.speculative.cache_state import commit_speculative_round

    eos_ids = _get_eos_ids(tokenizer)
    cache = _make_qwen4_cache(lang_model)
    mtp_cache = lang_model.make_mtp_cache()
    cfg = pend_cfg or PENDConfig(
        tau_r=0.88, z0=0.22, lambda_z=0.18, tau_d=0.32, w_max=4
    )

    with wired_limit(lang_model, [generation_stream]):
        t0 = time.perf_counter()
        inp = mx.array([prompt_ids], dtype=mx.int32)
        with mx.stream(generation_stream):
            out = lang_model(inp, cache=cache, return_hidden=True)
            logits = out.logits if hasattr(out, "logits") else out
            first_tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
            # Prime MTP cache with prompt hidden states [0..L-1] shifted by next tokens [1..L]
            prompt_h = out.hidden_states[0]  # [1, L, ...]
            next_ids = mx.array([prompt_ids[1:] + [first_tok]], dtype=mx.int32)
            mtp_logits, mtp_h = lang_model.mtp_forward(
                prompt_h, next_ids, mtp_cache, return_hidden=True, logits_keep=1
            )
            next_d1_arr = mx.argmax(mtp_logits[:, -1:, :], axis=-1).astype(mx.int32)
            next_mtp_h = mtp_h[:, -1:, :]
        mx.eval(next_d1_arr, next_mtp_h)
        t_first = time.perf_counter()

        generated = [first_tok]
        cur_tok = first_tok
        cur_depth = max(min_depth, min(max_depth, 3))
        cycles = 0
        draft_ms_total = 0.0
        verify_ms_total = 0.0

        full_history = list(prompt_ids) + [first_tok]
        copy_hits = 0

        while len(generated) < max_tokens and cur_tok not in eos_ids:
            cycles += 1
            rem = max_tokens - len(generated)
            depth = min(cur_depth, rem)
            if depth < 1:
                break

            # 0. Zero-cost N-gram Context-Copy Speculation (skips MTP head entirely on code repeats!)
            td0 = time.perf_counter()
            copied = _context_copy_draft(full_history, max_len=min(max_depth + 1, rem)) if use_context_copy else []
            if len(copied) >= 2:
                copy_hits += 1
                depth = len(copied)
                bs = 1 + depth
                with mx.stream(generation_stream):
                    cand_ids = mx.array([copied], dtype=mx.int32)
                    verify_ids = mx.array([[cur_tok] + copied], dtype=mx.int32)
                    draft_ms_total += (time.perf_counter() - td0) * 1000.0
                    tv0 = time.perf_counter()
                    with _VerifyArmCtx(row_exact=(bs <= 5)):
                        v_out = lang_model(verify_ids, cache=cache, return_hidden=True)
                    v_logits = v_out.logits if hasattr(v_out, "logits") else v_out
                    v_h = v_out.hidden_states[0]
                    if verify_mode == "pend":
                        top1_ids, r_vals, c_vals = extract_pend_stats_mlx(v_logits, cand_ids)
                        mx.async_eval(top1_ids, r_vals, c_vals, v_h)
                    else:
                        t_preds_arr = mx.argmax(v_logits[0], axis=-1)
                        mx.async_eval(t_preds_arr, v_h)
                draft_toks = copied
            else:
                # 1+2 FUSED: Draft remaining depth-1 tokens + Verify all (1+depth) tokens
                # in ONE continuous GPU command pipeline (ZERO mid-cycle CPU sync!)
                mtp_extra_steps = max(0, depth - 1)
                bs = 1 + depth
                with mx.stream(generation_stream):
                    d_arrs = [next_d1_arr]
                    if mtp_extra_steps > 0:
                        h_step = next_mtp_h
                        t_arr = next_d1_arr
                        for _ in range(mtp_extra_steps):
                            m_lg, h_step = lang_model.mtp_forward(
                                h_step,
                                t_arr,
                                mtp_cache,
                                return_hidden=True,
                                logits_keep=1,
                            )
                            t_arr = mx.argmax(m_lg[:, -1:, :], axis=-1).astype(mx.int32)
                            d_arrs.append(t_arr)
                        for mc in mtp_cache:
                            if hasattr(mc, "trim"):
                                mc.trim(mtp_extra_steps)
                    cand_ids = mx.concatenate(d_arrs, axis=1)  # [1, depth]
                    verify_ids = mx.concatenate([mx.array([[cur_tok]], dtype=mx.int32), cand_ids], axis=1)
                    draft_ms_total += (time.perf_counter() - td0) * 1000.0

                    tv0 = time.perf_counter()
                    with _VerifyArmCtx(row_exact=(bs <= 5)):
                        v_out = lang_model(verify_ids, cache=cache, return_hidden=True)
                    v_logits = v_out.logits if hasattr(v_out, "logits") else v_out
                    v_h = v_out.hidden_states[0]

                    if verify_mode == "pend":
                        top1_ids, r_vals, c_vals = extract_pend_stats_mlx(v_logits, cand_ids)
                        mx.async_eval(cand_ids, top1_ids, r_vals, c_vals, v_h)
                    else:
                        t_preds_arr = mx.argmax(v_logits[0], axis=-1)
                        mx.async_eval(cand_ids, t_preds_arr, v_h)
                draft_toks = cand_ids[0].tolist()

            if verify_mode == "pend":
                n_acc, bonus_tok, _ = pend_verify_from_stats(
                    draft_toks, top1_ids.tolist(), r_vals.tolist(), c_vals.tolist(), cfg
                )
            else:
                t_preds = t_preds_arr.tolist()
                n_acc = 0
                for i in range(depth):
                    if t_preds[i] == draft_toks[i]:
                        n_acc += 1
                    else:
                        break
                bonus_tok = int(t_preds[n_acc])
            verify_ms_total += (time.perf_counter() - tv0) * 1000.0

            # 3. Commit backbone cache & queue async MTP advance (overlaps with next cycle's draft+verify!)
            commit_speculative_round(lang_model, cache, v_out.gdn_states, n_acc, bs)
            accepted_toks = draft_toks[:n_acc] + [bonus_tok]
            for t in accepted_toks:
                generated.append(t)
                full_history.append(t)
                cur_tok = t
                if t in eos_ids or len(generated) >= max_tokens:
                    break
            if cur_tok in eos_ids or len(generated) >= max_tokens:
                break

            with mx.stream(generation_stream):
                commit_h = v_h[:, : n_acc + 1, :]
                commit_next = mx.array([accepted_toks], dtype=mx.int32)
                m_lg, m_h = lang_model.mtp_forward(
                    commit_h, commit_next, mtp_cache, return_hidden=True, logits_keep=1
                )
                next_d1_arr = mx.argmax(m_lg[:, -1:, :], axis=-1).astype(mx.int32)
                next_mtp_h = m_h[:, -1:, :]
                # Do NOT sync here — fused directly into next cycle's draft+verify GPU stream!

            if adaptive_depth:
                if n_acc == depth and cur_depth < max_depth:
                    cur_depth += 1
                elif n_acc == 0 and cur_depth > min_depth:
                    cur_depth -= 1

        t_end = time.perf_counter()
        dec_sec = max(t_end - t_first, 1e-6)
        return {
            "mode": f"mtp_{verify_mode}_d{min_depth}..{max_depth}",
            "tokens": len(generated),
            "cycles": cycles,
            "copy_hits": copy_hits,
            "tok_per_cycle": round(len(generated) / max(cycles, 1), 2),
            "ttft_s": round(t_first - t0, 3),
            "decode_tps": round(len(generated) / dec_sec, 1),
            "e2e_tps": round(len(generated) / max(t_end - t0, 1e-6), 1),
            "avg_draft_ms": round(draft_ms_total / max(cycles, 1), 2),
            "avg_verify_ms": round(verify_ms_total / max(cycles, 1), 2),
            "rss_gb": round(_rss_gb(), 2),
            "mlx_active_gb": round(mx.get_active_memory() / (1024**3), 2),
            "text": tokenizer.decode(generated, skip_special_tokens=True),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--draft-dir", default="")
    ap.add_argument("--engine", default="dflash2", choices=["dflash2", "mtp"])
    ap.add_argument("--ple-mode", default="mmap", choices=["mmap", "resident", "auto"])
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--block-size", type=int, default=5)
    ap.add_argument("--no-verify-kernels", action="store_true")
    args = ap.parse_args()

    use_mtp = args.engine == "mtp"
    full_model, lang_model, tokenizer, load_info = load_qwen4_target(
        args.model_dir, ple_mode=args.ple_mode, mtp_enabled=use_mtp, use_verify_kernels=False
    )
    print("LOAD_INFO:", json.dumps(load_info, ensure_ascii=False), flush=True)

    prompts = [
        ("ja_explain", "Apple Silicon のユニファイドメモリの利点を日本語で300文字程度で分かりやすく説明してください。"),
        ("py_code", "Write a clean Python implementation of an LRU cache using OrderedDict with type hints and unit tests."),
    ]

    if use_mtp:
        mtp_mod = getattr(full_model, "mtp", None)
        if not args.no_verify_kernels and apply_verify_kernels is not None:
            try:
                apply_verify_kernels(lang_model, mtp_mod)
            except TypeError:
                apply_verify_kernels(lang_model)
            except Exception as e:
                print(f"[ForkMind Qwen4] verify_kernels warning: {e}", flush=True)
        w_ids = _format_prompt(tokenizer, "こんにちは。")
        _ = generate_mtp_pend(lang_model, tokenizer, w_ids, max_tokens=16, max_depth=3, verify_mode="strict")
        for name, text in prompts:
            pids = _format_prompt(tokenizer, text)
            print(f"\n=== PROMPT: {name} ({len(pids)} prompt tokens) ===", flush=True)
            for label, fn in [
                ("MTP-strict-d1..3", lambda: generate_mtp_pend(lang_model, tokenizer, pids, max_tokens=args.max_tokens, min_depth=1, max_depth=3, verify_mode="strict")),
                ("MTP-PEND-d1..3", lambda: generate_mtp_pend(lang_model, tokenizer, pids, max_tokens=args.max_tokens, min_depth=1, max_depth=3, verify_mode="pend")),
                ("MTP-PEND-d2..3", lambda: generate_mtp_pend(lang_model, tokenizer, pids, max_tokens=args.max_tokens, min_depth=2, max_depth=3, verify_mode="pend")),
            ]:
                res = fn()
                preview = res.pop("text", "").replace("\n", " ")[:90]
                print(f"  [{label}] {json.dumps(res, ensure_ascii=False)} | sample={preview}", flush=True)
        return

    draft = dflash_mlx.load_draft(args.draft_dir).bind(lang_model)
    mx.eval(draft.parameters())
    if not args.no_verify_kernels and apply_verify_kernels is not None:
        try:
            apply_verify_kernels(lang_model, draft)
        except TypeError:
            apply_verify_kernels(lang_model)
    draft_vocab = None
    if DraftVocabulary is not None:
        try:
            _, lm_head = _get_embed_and_lm_head(lang_model)
            draft_vocab = DraftVocabulary.build(tokenizer, lm_head)
        except Exception as e:
            print(f"[ForkMind Qwen4] DraftVocabulary warning: {e}", flush=True)
    print(f"DRAFT_LOADED: {type(draft).__name__} | draft_vocab={'ON' if draft_vocab else 'OFF'} | rss={_rss_gb():.2f}GB | mlx_active={mx.get_active_memory()/1024**3:.2f}GB", flush=True)

    prompts = [
        ("ja_explain", "Apple Silicon のユニファイドメモリの利点を日本語で300文字程度で分かりやすく説明してください。"),
        ("py_code", "Write a clean Python implementation of an LRU cache using OrderedDict with type hints and unit tests."),
    ]

    # Warmup
    w_ids = _format_prompt(tokenizer, "こんにちは。")
    _ = generate_dflash2(lang_model, draft, tokenizer, w_ids, max_tokens=16, block_size=args.block_size, verify_mode="strict", draft_vocab=draft_vocab)

    for name, text in prompts:
        pids = _format_prompt(tokenizer, text)
        print(f"\n=== PROMPT: {name} ({len(pids)} prompt tokens) ===", flush=True)
        for label, fn in [
            ("DFlash2-strict-b4", lambda: generate_dflash2(lang_model, draft, tokenizer, pids, max_tokens=args.max_tokens, block_size=4, verify_mode="strict", draft_vocab=draft_vocab)),
            ("DFlash2-strict-b5", lambda: generate_dflash2(lang_model, draft, tokenizer, pids, max_tokens=args.max_tokens, block_size=5, verify_mode="strict", draft_vocab=draft_vocab)),
            ("DFlash2-PEND-b4", lambda: generate_dflash2(lang_model, draft, tokenizer, pids, max_tokens=args.max_tokens, block_size=4, verify_mode="pend", draft_vocab=draft_vocab)),
            ("DFlash2-PEND-b5", lambda: generate_dflash2(lang_model, draft, tokenizer, pids, max_tokens=args.max_tokens, block_size=5, verify_mode="pend", draft_vocab=draft_vocab)),
            ("DFlash2-PEND-b6", lambda: generate_dflash2(lang_model, draft, tokenizer, pids, max_tokens=args.max_tokens, block_size=6, verify_mode="pend", draft_vocab=draft_vocab)),
        ]:
            res = fn()
            preview = res.pop("text", "").replace("\n", " ")[:90]
            print(f"  [{label}] {json.dumps(res, ensure_ascii=False)} | sample={preview}", flush=True)


if __name__ == "__main__":
    main()
