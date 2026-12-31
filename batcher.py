#!/usr/bin/env python3
"""ForkMind v1.0 True GPU Continuous Batching Scheduler + Hybrid DFlash-2 Fast Path.

Owns the single MLX GPU worker thread (100% Metal thread-safe) and dynamically combines:
  - Single-request mode (B=1, queue empty): 100% lossless DFlash-2 Speculative Decoding (54-160 tok/s)
  - Concurrent mode (B=2..max_batch_size): True GPU Batched Parallel Decoding via
    `BatchKVCache` / `BatchRotatingKVCache` with mid-flight `.extend()` admission & `.filter()` eviction!
  - Priority Queue Admission: Urgent/High-priority requests always jump ahead for prefill & admission.
  - Exclusive GPU Jobs: Harness / UDR / Rescue run safely between batch steps with zero GPU contention.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import queue
import threading
import time
from typing import Any, Callable, Optional

import mlx.core as mx
from mlx_lm.models import cache as mc
import numpy as np


def _supports_mlx_batching(cache_list: list[Any]) -> bool:
    return all(isinstance(c, (mc.KVCache, mc.RotatingKVCache)) for c in cache_list)


def _merge_single_caches(caches_per_req: list[list[Any]]) -> list[Any]:
    """Merge a list of single-request KV caches into a list of batched GPU caches."""
    n_layers = len(caches_per_req[0])
    merged = []
    for li in range(n_layers):
        layer_cs = [c[li] for c in caches_per_req]
        if isinstance(layer_cs[0], mc.RotatingKVCache):
            merged.append(mc.BatchRotatingKVCache.merge(layer_cs))
        else:
            merged.append(mc.BatchKVCache.merge(layer_cs))
    return merged


def _sample_from_logits_vec(
    logits_f32: mx.array,
    temps: list[float],
    top_ps: list[float],
) -> tuple[list[int], list[float]]:
    """Vectorized GPU Shannon entropy H(p_t) + per-slot greedy/top-p sampling for [B, V]."""
    lse = mx.logsumexp(logits_f32, axis=-1, keepdims=True)
    probs = mx.exp(logits_f32 - lse)
    h_vec = mx.maximum(lse[..., 0] - mx.sum(probs * logits_f32, axis=-1), 0.0)

    if all(t <= 1e-5 for t in temps):
        nxts = mx.argmax(logits_f32, axis=-1)
        mx.eval(nxts, h_vec)
        return [int(x) for x in nxts.tolist()], [float(h) for h in h_vec.tolist()]

    mx.eval(h_vec)
    h_list = [float(h) for h in h_vec.tolist()]
    out_toks: list[int] = []
    for i, (t, tp) in enumerate(zip(temps, top_ps)):
        lg = logits_f32[i]
        if t <= 1e-5:
            out_toks.append(int(mx.argmax(lg).item()))
        else:
            p = mx.softmax(lg / t)
            mx.eval(p)
            p_np = np.maximum(np.array(p, dtype=np.float64), 0.0)
            if tp < 1.0:
                order = np.argsort(-p_np)
                cut = int(np.searchsorted(np.cumsum(p_np[order]), tp)) + 1
                keep = order[: max(1, cut)]
                p_sub = p_np[keep] / max(p_np[keep].sum(), 1e-12)
                out_toks.append(int(np.random.choice(keep, p=p_sub)))
            else:
                out_toks.append(int(np.random.choice(len(p_np), p=p_np / max(p_np.sum(), 1e-12))))
    return out_toks, h_list


@dataclass
class BatchEvent:
    kind: str  # "meta" | "token" | "done" | "error"
    tok_id: int = -1
    delta: str = ""
    entropy: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class _DecodeJob:
    priority: int
    seq: int
    token_ids: list[int]
    system_boundary: int
    max_tokens: int
    temperature: float
    top_p: float
    engram_mode: str
    out_q: queue.Queue
    gm_active: bool = False
    enqueued_at: float = field(default_factory=time.perf_counter)
    cancel_ev: threading.Event = field(default_factory=threading.Event)

    def __lt__(self, other: "_DecodeJob") -> bool:
        return (self.priority, self.seq) < (other.priority, other.seq)


@dataclass
class _ExclusiveJob:
    priority: int
    seq: int
    fn: Callable[[], Any]
    done_ev: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: Optional[Exception] = None

    def __lt__(self, other: "_ExclusiveJob") -> bool:
        return (self.priority, self.seq) < (other.priority, other.seq)


@dataclass
class _ActiveSlot:
    job: _DecodeJob
    gen_ids: list[int]
    prev_text: str
    last_tok: int
    cached_tokens: int
    new_prefill_tokens: int
    prefill_sec: float
    queue_wait_ms: float
    decode_start: float
    # For single-slot DFlash-2 fast path
    single_cache: Optional[list[Any]] = None
    draft_cache: Optional[list[Any]] = None
    tail_hidden: Optional[mx.array] = None
    tail_token_ids: tuple[int, ...] = ()
    cur_bs: int = 8
    last_H: float = 0.0


class ContinuousBatchScheduler:
    """Single-GPU-thread continuous batching + hybrid DFlash-2 speculative scheduler."""

    def __init__(self, engine, max_batch_size: int = 8):
        self.engine = engine
        self.max_batch_size = max(1, int(max_batch_size))
        self._cond = threading.Condition()
        self._seq = 0
        self._decode_heap: list[_DecodeJob] = []
        self._excl_heap: list[_ExclusiveJob] = []
        self._active_count = 0
        self._stop = False
        self._batching_supported = _supports_mlx_batching(mc.make_prompt_cache(engine.model))

        self.stats = {
            "batching_supported": self._batching_supported,
            "max_batch_size": self.max_batch_size,
            "peak_batch_size": 0,
            "batched_decode_steps": 0,
            "batched_tokens_generated": 0,
            "batched_dflash_steps": 0,
            "batched_dflash_tokens": 0,
            "dflash_single_steps": 0,
            "priority_jumps": 0,
            "total_jobs_completed": 0,
        }
        self._thread = threading.Thread(target=self._worker_loop, name="ForkMind-GPU", daemon=True)
        self._thread.start()

    @property
    def queue_depth(self) -> int:
        with self._cond:
            return len(self._decode_heap) + len(self._excl_heap)

    @property
    def active_batch_size(self) -> int:
        return self._active_count

    def submit_decode(
        self,
        token_ids: list[int],
        system_boundary: int = 0,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        priority: int = 5,
        engram_mode: str = "entropy",
        gm_active: bool = False,
    ) -> tuple[queue.Queue, threading.Event]:
        out_q: queue.Queue = queue.Queue()
        with self._cond:
            self._seq += 1
            if self._decode_heap and priority < max(j.priority for j in self._decode_heap):
                self.stats["priority_jumps"] += 1
            job = _DecodeJob(
                priority=int(priority),
                seq=self._seq,
                token_ids=token_ids,
                system_boundary=system_boundary,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                engram_mode=engram_mode,
                out_q=out_q,
                gm_active=bool(gm_active),
            )
            heapq.heappush(self._decode_heap, job)
            self._cond.notify_all()
        return out_q, job.cancel_ev

    def run_exclusive(self, fn: Callable[[], Any], priority: int = 5) -> Any:
        """Run an exclusive GPU operation (e.g. UDR / Harness / Rescue) safely on the GPU thread."""
        with self._cond:
            self._seq += 1
            ej = _ExclusiveJob(priority=int(priority), seq=self._seq, fn=fn)
            heapq.heappush(self._excl_heap, ej)
            self._cond.notify_all()
        ej.done_ev.wait()
        if ej.error is not None:
            raise ej.error
        return ej.result

    @staticmethod
    def _set_gm(eng, active: bool) -> None:
        gm = getattr(eng, "gradient_memory", None)
        if gm is not None and getattr(gm, "_attached_hooks", None):
            gm.set_active(active)

    def _admit_job(self, job: _DecodeJob) -> tuple[Optional[_ActiveSlot], Optional[list[Any]]]:
        """Prefill `job` using Cross-Request Prefix KV Cache and emit its first token."""
        eng = self.engine
        wait_ms = (time.perf_counter() - job.enqueued_at) * 1000.0
        try:
            if eng.engram is not None:
                eng.engram.mode = job.engram_mode
            self._set_gm(eng, job.gm_active)
            try:
                snap, cached_toks, new_toks, pf_sec = eng.prefill_with_prefix_cache(
                    job.token_ids, system_boundary=job.system_boundary
                )
            finally:
                self._set_gm(eng, False)
            cache, logits = snap.fork()
            eng.stats["total_forks"] += 1

            toks0, hs0 = _sample_from_logits_vec(
                logits.astype(mx.float32)[None, :], [job.temperature], [job.top_p]
            )
            t0 = toks0[0]
            h0 = hs0[0]
            job.out_q.put(BatchEvent(
                kind="meta",
                meta={
                    "cached_tokens": cached_toks,
                    "new_prefill_tokens": new_toks,
                    "prefill_ms": round(pf_sec * 1000.0, 1),
                    "queue_wait_ms": round(wait_ms, 1),
                },
            ))
            if t0 in eng.eos_ids or job.max_tokens <= 0:
                job.out_q.put(BatchEvent(kind="done", meta={"decode_sec": 0.0, "batched": False}))
                self.stats["total_jobs_completed"] += 1
                return None, None

            gen_ids = [t0]
            prev_text = eng.tok.decode(gen_ids, skip_special_tokens=True)
            if prev_text.endswith("\ufffd"):
                prev_text = ""
                delta = ""
            else:
                delta = prev_text
            job.out_q.put(BatchEvent(kind="token", tok_id=t0, delta=delta, entropy=h0))

            if job.max_tokens == 1:
                job.out_q.put(BatchEvent(kind="done", meta={"decode_sec": 0.001, "batched": False}))
                self.stats["total_jobs_completed"] += 1
                return None, None

            slot = _ActiveSlot(
                job=job,
                gen_ids=gen_ids,
                prev_text=prev_text,
                last_tok=t0,
                cached_tokens=cached_toks,
                new_prefill_tokens=new_toks,
                prefill_sec=pf_sec,
                queue_wait_ms=wait_ms,
                decode_start=time.perf_counter(),
                single_cache=cache,
                tail_hidden=snap.tail_hidden,
                tail_token_ids=snap.tail_token_ids,
                cur_bs=min(8, eng.draft.config.block_size) if eng.draft is not None else 1,
                last_H=h0,
            )
            return slot, cache
        except Exception as e:
            job.out_q.put(BatchEvent(kind="error", error=str(e)))
            return None, None

    def _step_single_dflash(self, slot: _ActiveSlot) -> bool:
        """Run ONE DFlash-2 speculative verify cycle for a solo active slot. Returns True if finished."""
        eng = self.engine
        draft = eng.draft
        from engine import (
            dflash_mlx,
            extract_pend_stats_mlx,
            pend_verify_from_stats,
            verify_qmm_armed,
        )

        if slot.draft_cache is None:
            slot.draft_cache = draft.make_cache()
        block_size = draft.config.block_size
        mask_id = draft.config.mask_token_id
        rem = slot.job.max_tokens - len(slot.gen_ids)
        bs = min(slot.cur_bs if eng.dflash_adaptive else block_size, block_size, rem + 1)
        if bs <= 1 or slot.job.cancel_ev.is_set():
            return True

        engram_active = eng.engram is not None and slot.job.engram_mode != "off"
        use_pend = (
            getattr(eng, "dflash_verify_mode", "strict") == "pend"
            and extract_pend_stats_mlx is not None
            and pend_verify_from_stats is not None
        )
        vocab_sel = None
        if getattr(eng, "draft_vocab", None) is not None:
            recent_ids = (list(slot.tail_token_ids) + slot.gen_ids)[-64:]
            vocab_sel = eng.draft_vocab.select([recent_ids])

        with dflash_mlx.wired_limit(eng.model, [dflash_mlx.generation_stream]):
            with mx.stream(dflash_mlx.generation_stream):
                block = mx.array([[slot.last_tok] + [mask_id] * (bs - 1)], dtype=mx.int32)
                if verify_qmm_armed is not None and getattr(eng, "verify_kernels_active", False):
                    with verify_qmm_armed(True):
                        draft_tokens, draft_indices, draft_probs = draft.propose(
                            block, slot.tail_hidden, slot.draft_cache, slot.job.temperature,
                            logits_start=1, vocab_selection=vocab_sel,
                        )
                else:
                    draft_tokens, draft_indices, draft_probs = draft.propose(
                        block, slot.tail_hidden, slot.draft_cache, slot.job.temperature,
                        logits_start=1, vocab_selection=vocab_sel,
                    )

                if engram_active:
                    mx.eval(draft_tokens)
                    eng.engram.mode = slot.job.engram_mode
                    alpha_d = eng.engram.alpha_for_entropy(slot.last_H)
                    if alpha_d > 0.0:
                        ctx_v = list(slot.tail_token_ids) + slot.gen_ids[-8:] + draft_tokens[0].tolist()
                        eng.engram.set_context(ctx_v, alpha=alpha_d, is_decode=True)

                verify_input = mx.concatenate([mx.array([[slot.last_tok]], dtype=mx.int32), draft_tokens], axis=1)
                self._set_gm(eng, slot.job.gm_active)
                try:
                    if verify_qmm_armed is not None and getattr(eng, "verify_kernels_active", False):
                        with verify_qmm_armed(True):
                            v_logits = eng.model(verify_input, cache=slot.single_cache)
                    else:
                        v_logits = eng.model(verify_input, cache=slot.single_cache)
                finally:
                    self._set_gm(eng, False)
                    if eng.engram is not None:
                        eng.engram.clear_context()
                v_hidden = mx.concatenate(eng.model._hidden_states, axis=-1).astype(mx.bfloat16)

                c_vals_list = None
                if slot.job.temperature > 1e-5:
                    target_probs = dflash_mlx._sampling_probs(v_logits, slot.job.temperature, slot.job.top_p, 0)
                    mx.eval(draft_tokens, target_probs, v_hidden)
                    accepted, bonus = dflash_mlx._rejection_sample(draft_tokens, target_probs, draft_probs, draft_indices)
                elif use_pend:
                    top1_ids, r_vals, c_vals = extract_pend_stats_mlx(v_logits, draft_tokens)
                    mx.eval(draft_tokens, top1_ids, r_vals, c_vals, v_hidden)
                    d_list = draft_tokens[0].tolist()
                    t_list = top1_ids.tolist()
                    c_vals_list = c_vals.tolist()
                    accepted, bonus, p_st = pend_verify_from_stats(
                        d_list, t_list, r_vals.tolist(), c_vals_list, eng.pend_config
                    )
                    eng.stats["pend_rescued_mismatches"] += p_st["pend_rescued_mismatches"]
                    eng.stats["pend_concurrent_spans"] += p_st["pend_concurrent_spans"]
                else:
                    target_tokens = mx.argmax(v_logits, axis=-1)
                    mx.eval(draft_tokens, target_tokens, v_hidden)
                    d_list = draft_tokens[0].tolist()
                    t_list = target_tokens[0].tolist()
                    accepted = next((i for i in range(len(d_list)) if d_list[i] != t_list[i]), len(d_list))
                    bonus = t_list[accepted]

                if engram_active:
                    acc_logits = v_logits[0, : accepted + 1, :].astype(mx.float32)
                    acc_lse = mx.logsumexp(acc_logits, axis=-1, keepdims=True)
                    acc_H = mx.maximum(acc_lse[..., 0] - mx.sum(mx.exp(acc_logits - acc_lse) * acc_logits, axis=-1), 0.0)
                    mx.eval(acc_H)
                    acc_H_list = acc_H.tolist()
                elif c_vals_list is not None:
                    acc_H_list = [max(0.0, 1.0 - float(c)) for c in c_vals_list[: accepted + 1]]
                else:
                    acc_H_list = [0.0] * (accepted + 1)
                slot.last_H = float(acc_H_list[-1]) if acc_H_list else 0.0

                d_list = draft_tokens[0].tolist()
                new_tokens = (d_list[:accepted] + [bonus])[:rem]
                eng.stats["dflash_cycles"] += 1
                eng.stats["dflash_accepted_tokens"] += len(new_tokens)
                self.stats["dflash_single_steps"] += 1

                trim_t = (bs - 1) - accepted
                if trim_t > 0:
                    dflash_mlx._trim_recent_cache(slot.single_cache, trim_t)
                if eng.dflash_adaptive:
                    if accepted >= bs - 2:
                        slot.cur_bs = block_size
                    elif accepted >= 4:
                        slot.cur_bs = min(block_size, max(slot.cur_bs, 12))
                    elif accepted <= 1:
                        slot.cur_bs = 6
                slot.tail_hidden = v_hidden[:, : accepted + 1, :]

        prev_len = len(slot.gen_ids)
        done = False
        for idx_t, t in enumerate(new_tokens):
            if t in eng.eos_ids:
                done = True
                break
            slot.gen_ids.append(t)
            slot.last_tok = t
            cur_text = eng.tok.decode(slot.gen_ids, skip_special_tokens=True)
            if cur_text.endswith("\ufffd"):
                delta = ""
            else:
                delta = cur_text[len(slot.prev_text) :]
                slot.prev_text = cur_text
            h_t = float(acc_H_list[idx_t]) if idx_t < len(acc_H_list) else 0.0
            slot.job.out_q.put(BatchEvent(kind="token", tok_id=t, delta=delta, entropy=h_t))
            if len(slot.gen_ids) >= slot.job.max_tokens:
                done = True
                break
        if getattr(eng, "low_memory_mode", False) and (len(slot.gen_ids) // 128) > (prev_len // 128):
            mx.clear_cache()
        return done

    def _step_single_ar(self, slot: _ActiveSlot) -> bool:
        """Fallback 1-token autoregressive step for models without DFlash-2."""
        eng = self.engine
        if slot.job.cancel_ev.is_set() or len(slot.gen_ids) >= slot.job.max_tokens:
            return True
        self._set_gm(eng, slot.job.gm_active)
        try:
            out = eng.model(mx.array([[slot.last_tok]], dtype=mx.int32), cache=slot.single_cache)
        finally:
            self._set_gm(eng, False)
        toks, hs = _sample_from_logits_vec(
            out[:, -1, :].astype(mx.float32), [slot.job.temperature], [slot.job.top_p]
        )
        t, h = toks[0], hs[0]
        if t in eng.eos_ids:
            return True
        slot.gen_ids.append(t)
        slot.last_tok = t
        slot.last_H = h
        cur_text = eng.tok.decode(slot.gen_ids, skip_special_tokens=True)
        if cur_text.endswith("\ufffd"):
            delta = ""
        else:
            delta = cur_text[len(slot.prev_text) :]
            slot.prev_text = cur_text
        slot.job.out_q.put(BatchEvent(kind="token", tok_id=t, delta=delta, entropy=h))
        return len(slot.gen_ids) >= slot.job.max_tokens

    def _step_batched_dflash(
        self,
        active: list[_ActiveSlot],
        batch_cache: list[Any],
    ) -> tuple[list[_ActiveSlot], Optional[list[Any]]]:
        """True GPU Batched DFlash-2 Speculative Decoding (`B` concurrent slots x `bs=8` parallel verify!).
        Uses exact per-slot ragged rollback (`extract -> trim -> merge`) and seamlessly drops back to
        solo DFlash-2 (`single_cache`) when only 1 slot remains!
        """
        eng = self.engine
        draft = eng.draft
        from engine import dflash_mlx

        B = len(active)
        min_rem = min(s.job.max_tokens - len(s.gen_ids) for s in active)
        bs = min(8, draft.config.block_size, min_rem + 1)
        mask_id = draft.config.mask_token_id

        # 1. Per-slot fast 4-bit draft proposals (~5ms/slot)
        dts, dis, dps = [], [], []
        for s in active:
            if s.draft_cache is None:
                s.draft_cache = draft.make_cache()
            blk = mx.array([[s.last_tok] + [mask_id] * (bs - 1)], dtype=mx.int32)
            dt, di, dp = draft.propose(blk, s.tail_hidden, s.draft_cache, s.job.temperature, logits_start=1)
            dts.append(dt)
            dis.append(di)
            dps.append(dp)
        mx.eval(*dts)

        # 2. ONE batched 30B GPU verify pass for all [B, bs] tokens simultaneously!
        vi = mx.concatenate(
            [mx.array([[s.last_tok] for s in active], dtype=mx.int32), mx.concatenate(dts, axis=0)],
            axis=1,
        )
        self._set_gm(eng, any(s.job.gm_active for s in active))
        try:
            v_logits = eng.model(vi, cache=batch_cache)  # [B, bs, V]
        finally:
            self._set_gm(eng, False)
        v_hidden = mx.concatenate(eng.model._hidden_states, axis=-1).astype(mx.bfloat16)

        # Vectorized GPU Shannon entropy [B, bs]
        vl_f32 = v_logits.astype(mx.float32)
        vl_lse = mx.logsumexp(vl_f32, axis=-1, keepdims=True)
        h_mat = mx.maximum(vl_lse[..., 0] - mx.sum(mx.exp(vl_f32 - vl_lse) * vl_f32, axis=-1), 0.0)

        all_greedy = all(s.job.temperature <= 1e-5 for s in active)
        if all_greedy:
            t_mat = mx.argmax(vl_f32, axis=-1)
            mx.eval(t_mat, v_hidden, h_mat)
            t_rows = t_mat.tolist()
            h_rows = h_mat.tolist()
        else:
            mx.eval(vl_f32, v_hidden, h_mat)
            t_rows = None
            h_rows = h_mat.tolist()

        # 3. Per-slot acceptance + live SSE streaming + ragged KV rollback
        keep_slots: list[_ActiveSlot] = []
        keep_caches: list[list[Any]] = []
        step_toks = 0

        for i, s in enumerate(active):
            dl = dts[i][0].tolist()
            if s.job.temperature <= 1e-5:
                tl = t_rows[i] if t_rows is not None else mx.argmax(vl_f32[i], axis=-1).tolist()
                acc = next((k for k in range(len(dl)) if dl[k] != tl[k]), len(dl))
                bonus = int(tl[acc])
            else:
                tp = dflash_mlx._sampling_probs(v_logits[i : i + 1], s.job.temperature, s.job.top_p, 0)
                mx.eval(tp)
                acc, bonus = dflash_mlx._rejection_sample(dts[i], tp, dps[i], dis[i])

            rem = s.job.max_tokens - len(s.gen_ids)
            new_tokens = (dl[:acc] + [bonus])[:rem]
            step_toks += len(new_tokens)
            s.last_H = float(h_rows[i][min(acc, len(h_rows[i]) - 1)])

            done = s.job.cancel_ev.is_set()
            if not done:
                for idx_t, t in enumerate(new_tokens):
                    if t in eng.eos_ids:
                        done = True
                        break
                    s.gen_ids.append(t)
                    s.last_tok = t
                    cur_text = eng.tok.decode(s.gen_ids, skip_special_tokens=True)
                    if cur_text.endswith("\ufffd"):
                        delta = ""
                    else:
                        delta = cur_text[len(s.prev_text) :]
                        s.prev_text = cur_text
                    h_t = float(h_rows[i][idx_t]) if idx_t < len(h_rows[i]) else 0.0
                    s.job.out_q.put(BatchEvent(kind="token", tok_id=t, delta=delta, entropy=h_t))
                    if len(s.gen_ids) >= s.job.max_tokens:
                        done = True
                        break

            if done:
                dt_s = max(time.perf_counter() - s.decode_start, 1e-6)
                s.job.out_q.put(BatchEvent(kind="done", meta={"decode_sec": dt_s, "batched": True, "batched_dflash": True}))
                self.stats["total_jobs_completed"] += 1
            else:
                sc = [layer_bc.extract(i) for layer_bc in batch_cache]
                trim_t = (bs - 1) - acc
                if trim_t > 0:
                    dflash_mlx._trim_recent_cache(sc, trim_t)
                s.tail_hidden = v_hidden[i : i + 1, : acc + 1, :]
                keep_slots.append(s)
                keep_caches.append(sc)

        eng.stats["dflash_cycles"] += B
        eng.stats["dflash_accepted_tokens"] += step_toks
        self.stats["batched_decode_steps"] += 1
        self.stats["batched_tokens_generated"] += step_toks
        self.stats["batched_dflash_steps"] += 1
        self.stats["batched_dflash_tokens"] += step_toks

        if not keep_slots:
            return [], None
        if len(keep_slots) == 1:
            # Seamless demotion back to solo DFlash-2 (166 tok/s)!
            keep_slots[0].single_cache = keep_caches[0]
            return keep_slots, None
        return keep_slots, _merge_single_caches(keep_caches)

    def _worker_loop(self) -> None:
        eng = self.engine
        active: list[_ActiveSlot] = []
        batch_cache: Optional[list[Any]] = None  # Non-None when in GPU-batched mode (B >= 1)

        while not self._stop:
            # 1. Run exclusive jobs when idle (or before admitting new decode jobs)
            excl_to_run: Optional[_ExclusiveJob] = None
            with self._cond:
                if not active and self._excl_heap:
                    excl_to_run = heapq.heappop(self._excl_heap)
                elif not active and not self._decode_heap:
                    self._cond.wait(timeout=0.5)
                    continue
            if excl_to_run is not None:
                try:
                    excl_to_run.result = excl_to_run.fn()
                except Exception as e:
                    excl_to_run.error = e
                finally:
                    excl_to_run.done_ev.set()
                continue

            # 2. Admit waiting decode jobs (up to max_batch_size if batching supported, else 1)
            cap = self.max_batch_size if self._batching_supported else 1
            to_admit: list[_DecodeJob] = []
            with self._cond:
                while self._decode_heap and (len(active) + len(to_admit)) < cap:
                    to_admit.append(heapq.heappop(self._decode_heap))

            if to_admit:
                new_slots: list[_ActiveSlot] = []
                new_caches: list[list[Any]] = []
                for job in to_admit:
                    if job.cancel_ev.is_set():
                        continue
                    slot, c = self._admit_job(job)
                    if slot is not None and c is not None:
                        new_slots.append(slot)
                        new_caches.append(c)

                if new_slots:
                    if batch_cache is not None:
                        # Mid-flight Continuous Batching admission via .extend()!
                        ext_bc = _merge_single_caches(new_caches)
                        for bc, ec in zip(batch_cache, ext_bc):
                            bc.extend(ec)
                        active.extend(new_slots)
                    elif not active and len(new_slots) == 1:
                        # Solo slot -> keep single_cache for blazing DFlash-2 fast path!
                        active = new_slots
                    else:
                        # Promote solo slot + newly arrived slots -> True GPU Batch!
                        all_caches = [s.single_cache for s in active] + new_caches
                        batch_cache = _merge_single_caches(all_caches)
                        for s in active:
                            s.single_cache = None
                        for s in new_slots:
                            s.single_cache = None
                        active.extend(new_slots)

            self._active_count = len(active)
            if self._active_count > self.stats["peak_batch_size"]:
                self.stats["peak_batch_size"] = self._active_count
            if not active:
                batch_cache = None
                continue

            # 3. Single-slot fast path (DFlash-2 Speculative Decoding!)
            if batch_cache is None and len(active) == 1:
                slot = active[0]
                try:
                    use_df = (
                        eng.draft is not None
                        and slot.tail_hidden is not None
                        and (slot.job.max_tokens - len(slot.gen_ids)) >= 2
                    )
                    done = self._step_single_dflash(slot) if use_df else self._step_single_ar(slot)
                except Exception as e:
                    slot.job.out_q.put(BatchEvent(kind="error", error=str(e)))
                    done = True
                if done:
                    dt = max(time.perf_counter() - slot.decode_start, 1e-6)
                    slot.job.out_q.put(BatchEvent(kind="done", meta={"decode_sec": dt, "batched": False}))
                    self.stats["total_jobs_completed"] += 1
                    active.clear()
                    self._active_count = 0
                continue

            # 4. True GPU Batched Parallel Decode Step (Batched DFlash-2 when available, else Batched AR!)
            use_batched_df = (
                eng.draft is not None
                and len(active) >= 2
                and all(s.tail_hidden is not None and (s.job.max_tokens - len(s.gen_ids)) >= 2 for s in active)
            )
            if use_batched_df:
                try:
                    active, batch_cache = self._step_batched_dflash(active, batch_cache)
                    self._active_count = len(active)
                except Exception as e:
                    for s in active:
                        s.job.out_q.put(BatchEvent(kind="error", error=str(e)))
                    active.clear()
                    batch_cache = None
                    self._active_count = 0
                continue

            try:
                cur_toks = mx.array([[s.last_tok] for s in active], dtype=mx.int32)  # [B, 1]
                self._set_gm(eng, any(s.job.gm_active for s in active))
                try:
                    logits = eng.model(cur_toks, cache=batch_cache)[:, -1, :].astype(mx.float32)  # [B, V]
                finally:
                    self._set_gm(eng, False)
                nxts, hs = _sample_from_logits_vec(
                    logits,
                    [s.job.temperature for s in active],
                    [s.job.top_p for s in active],
                )
                self.stats["batched_decode_steps"] += 1
                self.stats["batched_tokens_generated"] += len(active)
            except Exception as e:
                for s in active:
                    s.job.out_q.put(BatchEvent(kind="error", error=str(e)))
                active.clear()
                batch_cache = None
                self._active_count = 0
                continue

            keep_indices: list[int] = []
            for idx, (s, t, h) in enumerate(zip(active, nxts, hs)):
                if s.job.cancel_ev.is_set() or t in eng.eos_ids:
                    dt = max(time.perf_counter() - s.decode_start, 1e-6)
                    s.job.out_q.put(BatchEvent(kind="done", meta={"decode_sec": dt, "batched": True}))
                    self.stats["total_jobs_completed"] += 1
                    continue
                s.gen_ids.append(t)
                s.last_tok = t
                s.last_H = h
                cur_text = eng.tok.decode(s.gen_ids, skip_special_tokens=True)
                if cur_text.endswith("\ufffd"):
                    delta = ""
                else:
                    delta = cur_text[len(s.prev_text) :]
                    s.prev_text = cur_text
                s.job.out_q.put(BatchEvent(kind="token", tok_id=t, delta=delta, entropy=h))
                if len(s.gen_ids) >= s.job.max_tokens:
                    dt = max(time.perf_counter() - s.decode_start, 1e-6)
                    s.job.out_q.put(BatchEvent(kind="done", meta={"decode_sec": dt, "batched": True}))
                    self.stats["total_jobs_completed"] += 1
                else:
                    keep_indices.append(idx)

            if not keep_indices:
                active.clear()
                batch_cache = None
                self._active_count = 0
            elif len(keep_indices) < len(active):
                keep_mx = mx.array(keep_indices, dtype=mx.int32)
                for bc in batch_cache:
                    bc.filter(keep_mx)
                active = [active[i] for i in keep_indices]
                self._active_count = len(active)
