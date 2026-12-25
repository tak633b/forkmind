#!/usr/bin/env python3
"""ForkMind Phase 3: GPU Token-Entropy Uncertainty-Driven Retrieval (UDR) + Abstention Guard.

Monitors exact GPU Shannon entropy H(p_t) during decoding:
  - Low entropy  -> finishes in 1 fast pass (ZERO retrieval overhead).
  - High entropy -> pauses decoding, queries local KnowledgeIndex (BM25 + JA char-bigram, <2ms),
                    performs KV-Rollback to S0 (erasing tentative hallucination tokens), injects
                    compact verified evidence (or abstention guard if not found), and resumes cleanly!
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import mlx.core as mx
import numpy as np

from engine import ForkMindEngine, KVSnapshot


def tokenize_hybrid(text: str) -> list[str]:
    """Bilingual EN word + JA character-bigram tokenizer for fast zero-dependency BM25."""
    s = text.lower()
    # English/numeric tokens
    en_toks = re.findall(r"[a-z0-9][a-z0-9_\-\.]*", s)
    # CJK/Kana runs -> character bigrams + unigrams for exact kanji/katakana matching
    ja_runs = re.findall(r"[\u3040-\u30ff\u3400-\u9fff]+", s)
    ja_toks: list[str] = []
    for run in ja_runs:
        if len(run) == 1:
            ja_toks.append(run)
        else:
            for i in range(len(run) - 1):
                ja_toks.append(run[i : i + 2])
    return en_toks + ja_toks


class HybridKnowledgeIndex:
    """Fast in-memory BM25 + JA bigram index over Layer 0 ledger & local reference documents."""

    def __init__(self, docs: list[dict[str, str]]):
        self.docs = docs
        self.N = len(docs)
        self.doc_tfs: list[Counter] = []
        self.doc_lens: list[int] = []
        self.df: Counter = Counter()
        for d in docs:
            toks = tokenize_hybrid(d.get("title", "") + " " + d.get("text", ""))
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            self.doc_lens.append(len(toks))
            for t in tf:
                self.df[t] += 1
        self.avgdl = sum(self.doc_lens) / max(self.N, 1)

    def search(self, query: str, top_k: int = 2, k1: float = 1.5, b: float = 0.75) -> list[tuple[float, dict[str, str]]]:
        q_toks = tokenize_hybrid(query)
        if not q_toks or self.N == 0:
            return []
        q_unique = list(dict.fromkeys(q_toks))
        scores = []
        for idx in range(self.N):
            tf = self.doc_tfs[idx]
            dl = self.doc_lens[idx]
            sc = 0.0
            matched = 0
            for t in q_unique:
                f = tf.get(t, 0)
                if f == 0:
                    continue
                matched += 1
                idf = math.log((self.N - self.df[t] + 0.5) / (self.df[t] + 0.5) + 1.0)
                sc += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(self.avgdl, 1.0)))
            if sc > 0:
                # Normalize slightly by query overlap ratio so random 1-word matches score low
                cov = matched / max(len(q_unique), 1)
                scores.append((sc * (0.4 + 0.6 * cov), idx))
        scores.sort(reverse=True)
        return [(round(s, 3), self.docs[i]) for s, i in scores[:top_k]]


@dataclass
class UDRResult:
    answer: str
    triggered_retrieval: bool
    abstained_guard: bool
    top_retrieval_score: float
    early_max_entropy: float
    early_mean_entropy: float
    tokens_before_pause: int
    total_sec: float
    retrieval_ms: float = 0.0
    notes: list[str] = field(default_factory=list)


class ForkMindUDR:
    """Mid-generation GPU Entropy-Triggered Uncertainty-Driven Retrieval inside ForkMindEngine."""

    def __init__(
        self,
        engine: ForkMindEngine,
        index: HybridKnowledgeIndex,
        entropy_max_thresh: float = 0.75,
        entropy_mean_thresh: float = 0.30,
        retrieval_min_score: float = 6.5,
        probe_tokens: int = 8,
    ):
        self.eng = engine
        self.index = index
        self.entropy_max_thresh = entropy_max_thresh
        self.entropy_mean_thresh = entropy_mean_thresh
        self.retrieval_min_score = retrieval_min_score
        self.probe_tokens = probe_tokens

        # Pre-bake a compact factual QA KV cartridge
        self.sys_prompt = (
            "You are a precise, honest factual assistant. "
            "If you know the exact answer, state ONLY the concise factual answer. "
            "If the entity, law, paper, or fact does not exist or you are not sure, reply strictly with `UNKNOWN` (or `不明`)."
        )
        prefix, _ = self.eng.build_chat_parts(self.sys_prompt, "hi", enable_thinking=False)
        if prefix:
            self.eng.register_cartridge("udr_qa", prefix)

    def _prefill_qa(self, user_text: str) -> KVSnapshot:
        prefix, suffix = self.eng.build_chat_parts(self.sys_prompt, user_text, enable_thinking=False)
        if "udr_qa" in self.eng.cartridges and prefix:
            snap, _ = self.eng.mount_and_prefill("udr_qa", suffix)
            return snap
        snap, _ = self.eng.mount_and_prefill(None, prefix + suffix)
        return snap

    def answer_standalone(self, query: str, max_tokens: int = 28) -> UDRResult:
        t0 = time.perf_counter()
        snap = self._prefill_qa(query)
        r = self.eng.decode_from_snapshot(snap, max_tokens=max_tokens, temperature=0.0)
        return UDRResult(
            answer=r.text,
            triggered_retrieval=False,
            abstained_guard=False,
            top_retrieval_score=0.0,
            early_max_entropy=r.max_entropy,
            early_mean_entropy=r.mean_entropy,
            tokens_before_pause=len(r.token_ids),
            total_sec=round(time.perf_counter() - t0, 3),
        )

    def answer_always_rag(self, query: str, max_tokens: int = 28) -> UDRResult:
        t0 = time.perf_counter()
        tr = time.perf_counter()
        hits = self.index.search(query, top_k=2)
        ret_ms = (time.perf_counter() - tr) * 1000.0
        top_sc = hits[0][0] if hits else 0.0
        if hits and top_sc >= self.retrieval_min_score:
            ev = "\n".join(f"- [{d.get('title','')}] {d['text']}" for _, d in hits)
            aug = (
                f"{query}\n\n[VERIFIED LOCAL EVIDENCE]\n{ev}\n"
                "Answer concisely using the evidence ONLY if it directly answers the exact entity/question asked. "
                "If the evidence is about a different entity or does not verify the question, reply strictly `UNKNOWN` (or `不明`)."
            )
            abstained = False
        else:
            aug = f"{query}\n\n[VERIFIED LOCAL EVIDENCE: NONE FOUND]\nIf this entity/fact cannot be verified, reply strictly `UNKNOWN` (or `不明`). Do NOT fabricate."
            abstained = True
        snap = self._prefill_qa(aug)
        r = self.eng.decode_from_snapshot(snap, max_tokens=max_tokens, temperature=0.0)
        return UDRResult(
            answer=r.text,
            triggered_retrieval=True,
            abstained_guard=abstained,
            top_retrieval_score=top_sc,
            early_max_entropy=r.max_entropy,
            early_mean_entropy=r.mean_entropy,
            tokens_before_pause=0,
            total_sec=round(time.perf_counter() - t0, 3),
            retrieval_ms=round(ret_ms, 2),
        )

    def answer_udr(self, query: str, max_tokens: int = 28) -> UDRResult:
        """True mid-generation GPU Entropy-Triggered UDR with KV-Rollback!"""
        t0 = time.perf_counter()
        snap_s0 = self._prefill_qa(query)

        # Phase 1: Decode with live GPU entropy monitoring; pause early if uncertainty spikes!
        cache, logits = snap_s0.fork()
        self.eng.stats["total_forks"] += 1
        self.eng.stats["total_saved_prefill_tokens"] += snap_s0.token_count

        gen_ids: list[int] = []
        entropies: list[float] = []
        triggered = False

        for step in range(max_tokens):
            lg_f32 = logits.astype(mx.float32)
            lse = mx.logsumexp(lg_f32)
            probs = mx.exp(lg_f32 - lse)
            H_val = lse - mx.sum(probs * lg_f32)
            nxt_mx = mx.argmax(lg_f32)
            mx.eval(nxt_mx, H_val)
            nxt = int(nxt_mx.item())
            h_f = max(0.0, float(H_val.item()))

            if nxt in self.eng.eos_ids:
                break
            gen_ids.append(nxt)
            entropies.append(h_f)

            # Check mid-generation uncertainty trigger within the early probe window (or any spike!)
            if h_f >= self.entropy_max_thresh or (len(entropies) >= 3 and float(np.mean(entropies)) >= self.entropy_mean_thresh):
                triggered = True
                break

            out = self.eng.model(mx.array([[nxt]], dtype=mx.int32), cache=cache)
            logits = out[0, -1, :]

        early_max = float(np.max(entropies)) if entropies else 0.0
        early_mean = float(np.mean(entropies)) if entropies else 0.0

        # If model stayed confident throughout -> ZERO retrieval overhead, return immediately!
        if not triggered:
            ans = self.eng.tok.decode(gen_ids, skip_special_tokens=True).strip()
            return UDRResult(
                answer=ans,
                triggered_retrieval=False,
                abstained_guard=False,
                top_retrieval_score=0.0,
                early_max_entropy=round(early_max, 4),
                early_mean_entropy=round(early_mean, 4),
                tokens_before_pause=len(gen_ids),
                total_sec=round(time.perf_counter() - t0, 3),
                notes=["confident_fast_path"],
            )

        # Phase 2: Uncertainty triggered! Retrieve from local KnowledgeIndex (<2ms) & KV-Rollback!
        tr = time.perf_counter()
        hits = self.index.search(query, top_k=2)
        ret_ms = (time.perf_counter() - tr) * 1000.0
        top_sc = hits[0][0] if hits else 0.0

        self.eng.stats["total_rollbacks"] += 1
        if hits and top_sc >= self.retrieval_min_score:
            ev = "\n".join(f"- [{d.get('title','')}] {d['text']}" for _, d in hits)
            aug = (
                f"{query}\n\n[VERIFIED LOCAL EVIDENCE]\n{ev}\n"
                "Answer concisely using the evidence ONLY if it directly answers the exact entity/question asked. "
                "If the evidence is about a different entity or does not verify the question, reply strictly `UNKNOWN` (or `不明`)."
            )
            abstained = False
            note = f"udr_hit(score={top_sc:.1f},H={early_max:.2f})"
        else:
            aug = (
                f"{query}\n\n[VERIFIED LOCAL EVIDENCE: NOT FOUND]\n"
                "No verified source was found for this query. Do NOT guess or fabricate; reply strictly `UNKNOWN` (or `不明`)."
            )
            abstained = True
            note = f"udr_abstain_guard(score={top_sc:.1f},H={early_max:.2f})"

        snap_ev = self._prefill_qa(aug)
        r2 = self.eng.decode_from_snapshot(snap_ev, max_tokens=max_tokens, temperature=0.0)
        return UDRResult(
            answer=r2.text,
            triggered_retrieval=True,
            abstained_guard=abstained,
            top_retrieval_score=top_sc,
            early_max_entropy=round(early_max, 4),
            early_mean_entropy=round(early_mean, 4),
            tokens_before_pause=len(gen_ids),
            total_sec=round(time.perf_counter() - t0, 3),
            retrieval_ms=round(ret_ms, 2),
            notes=[note],
        )
