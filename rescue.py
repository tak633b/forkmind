#!/usr/bin/env python3
"""ForkMind v0.8 Entropy-Triggered Knowledge Rescue (Local UDR + Generic Peer Oracle Escalation).

Monitors real-time GPU Shannon entropy H(p_t) and degenerate repetition loops during decoding:
  - Confident generations (low H, no loop) pay ZERO escalation cost.
  - Uncertain generations (early entropy spike or repetition loop) automatically escalate:
      Tier 1: Local HybridKnowledgeIndex (UDR) grounded regeneration
      Tier 2: Optional OpenAI-compatible Peer Oracle endpoint (e.g. a secondary local model)
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from typing import Optional, Sequence

from harness import strip_thinking
from udr import HybridKnowledgeIndex


def has_repetition_loop(token_ids: Sequence[int], ngram: int = 4, min_repeats: int = 3) -> bool:
    """Fast O(T) detector for degenerate n-gram repetition loops."""
    n = len(token_ids)
    if n < ngram * min_repeats:
        return False
    counts: dict[tuple[int, ...], int] = {}
    for i in range(n - ngram + 1):
        key = tuple(token_ids[i : i + ngram])
        c = counts.get(key, 0) + 1
        if c >= min_repeats:
            return True
        counts[key] = c
    return False


class PeerOracleClient:
    """Generic OpenAI-compatible HTTP client for optional peer-model escalation."""

    def __init__(
        self,
        base_url: str,
        model_id: Optional[str] = None,
        api_key: str = "",
        timeout_sec: float = 25.0,
    ):
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url += "/v1"
        self.api_key = api_key
        self.timeout_sec = timeout_sec
        self.model_id = model_id or self._discover_model()

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _discover_model(self) -> str:
        try:
            req = urllib.request.Request(f"{self.base_url}/models", headers=self._headers(), method="GET")
            with urllib.request.urlopen(req, timeout=5) as r:
                data = json.loads(r.read().decode("utf-8"))
                models = data.get("data") or []
                if models:
                    return str(models[0]["id"])
        except Exception:
            pass
        return "default"

    def query(self, messages: list[dict], max_tokens: int = 384, temperature: float = 0.0) -> Optional[str]:
        payload = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": max(int(max_tokens), 512),
            "temperature": float(temperature),
            "reasoning_effort": "low",
        }
        try:
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers=self._headers(),
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as r:
                obj = json.loads(r.read().decode("utf-8"))
            msg = obj["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            if not content:
                return None
            content = strip_thinking(content)
            content = re.sub(r"^(?:to=\w+\s*|<\|[^|]+\|>\s*)+", "", content).strip()
            return content or None
        except Exception:
            return None


class KnowledgeRescue:
    """Two-tier uncertainty-triggered rescue: Local UDR index -> Optional Peer Oracle."""

    def __init__(
        self,
        index: HybridKnowledgeIndex,
        peer: Optional[PeerOracleClient] = None,
        entropy_max_thresh: float = 2.20,
        entropy_mean_thresh: float = 0.65,
        udr_score_thresh: float = 8.0,
    ):
        self.index = index
        self.peer = peer
        self.entropy_max_thresh = entropy_max_thresh
        self.entropy_mean_thresh = entropy_mean_thresh
        self.udr_score_thresh = udr_score_thresh
        self.stats = {
            "rescue_checked": 0,
            "rescue_triggered": 0,
            "rescue_udr_hits": 0,
            "rescue_peer_hits": 0,
            "rescue_loops_caught": 0,
            "rescue_entropy_caught": 0,
        }

    def detect_uncertainty(
        self,
        entropies: Sequence[float],
        token_ids: Sequence[int],
        allow_entropy_trigger: bool = True,
    ) -> tuple[bool, str, float]:
        """Return (triggered, reason, early_max_H)."""
        self.stats["rescue_checked"] += 1
        early = list(entropies[:10])
        early_max = max(early) if early else 0.0
        early_mean = (sum(early) / len(early)) if early else 0.0

        if has_repetition_loop(token_ids):
            self.stats["rescue_loops_caught"] += 1
            return True, "repetition_loop", round(early_max, 4)

        if allow_entropy_trigger and early_max >= self.entropy_max_thresh and early_mean >= self.entropy_mean_thresh:
            self.stats["rescue_entropy_caught"] += 1
            return True, "entropy_spike", round(early_max, 4)

        return False, "confident", round(early_max, 4)

    def execute(
        self,
        engine,
        messages: list[dict],
        user_prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> tuple[Optional[str], str, float]:
        """Run Tier-1 UDR -> Tier-2 Peer Oracle rescue. Returns (text, source, elapsed_sec)."""
        t0 = time.perf_counter()
        self.stats["rescue_triggered"] += 1

        # Tier 1: Local UDR knowledge index
        if self.index is not None and self.index.N > 0 and user_prompt:
            hits = self.index.search(user_prompt, top_k=2)
            if hits and hits[0][0] >= self.udr_score_thresh:
                ctx = "\n".join(f"[{d['title']}] {d['text']}" for _, d in hits if d.get("text"))
                grounded_msgs = list(messages[:-1]) + [
                    {
                        "role": "user",
                        "content": (
                            f"Reference Context:\n{ctx}\n\n"
                            f"Question: {user_prompt}\n"
                            "Answer concisely based ONLY on the reference context. "
                            "If the reference context does not contain the exact answer, reply strictly with UNKNOWN."
                        ),
                    }
                ]
                tok = engine.tok
                try:
                    full = tok.apply_chat_template(grounded_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    full = tok.apply_chat_template(grounded_msgs, tokenize=False, add_generation_prompt=True)
                if full.endswith("<|start|>assistant"):
                    full += " to=user<|message|>"
                ids = list(tok.encode(full, add_special_tokens=False))
                snap, _, _, _ = engine.prefill_with_prefix_cache(ids)
                r = engine.decode_from_snapshot(snap, max_tokens=min(max_tokens, 256), temperature=temperature, top_p=top_p)
                ans_u = r.text.strip()
                if ans_u and "unknown" not in ans_u.lower() and "不明" not in ans_u:
                    self.stats["rescue_udr_hits"] += 1
                    return ans_u, "udr", round(time.perf_counter() - t0, 3)

        # Tier 2: Generic Peer Oracle endpoint
        if self.peer is not None:
            peer_ans = self.peer.query(messages, max_tokens=max_tokens, temperature=temperature)
            if peer_ans:
                self.stats["rescue_peer_hits"] += 1
                return peer_ans, "peer", round(time.perf_counter() - t0, 3)

        return None, "none", round(time.perf_counter() - t0, 3)
