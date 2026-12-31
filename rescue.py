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
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional, Sequence

from profiles import clean_model_output, format_chat_with_boundary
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


RESERVED_BODY_KEYS = frozenset({"model", "messages", "stream"})


def validate_extra_body(extra_body: Optional[dict]) -> dict:
    """Extra request fields for one endpoint, e.g. `{"chat_template_kwargs": {"enable_thinking": false}}`."""
    if extra_body is None:
        return {}
    if not isinstance(extra_body, dict):
        raise ValueError(f"extra_body must be a JSON object, got {type(extra_body).__name__}")
    clash = RESERVED_BODY_KEYS & extra_body.keys()
    if clash:
        raise ValueError(f"extra_body must not set {sorted(clash)}")
    return dict(extra_body)


def failure_reason(exc: BaseException) -> str:
    """Short, stable label for why a peer request failed (no URLs or paths, so it is safe to log)."""
    if isinstance(exc, urllib.error.HTTPError):
        return f"http_{exc.code}"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, urllib.error.URLError):
        return "timeout" if isinstance(exc.reason, TimeoutError) else "connection_error"
    if isinstance(exc, OSError):
        return "connection_error"
    if isinstance(exc, (ValueError, KeyError, IndexError, TypeError)):
        return "bad_response"
    return f"error:{type(exc).__name__}"


class PeerOracleClient:
    """Generic OpenAI-compatible HTTP client for optional peer-model escalation."""

    def __init__(
        self,
        base_url: str,
        model_id: Optional[str] = None,
        api_key: str = "",
        timeout_sec: float = 25.0,
        extra_body: Optional[dict] = None,
    ):
        self.extra_body = validate_extra_body(extra_body)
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

    @staticmethod
    def _clean_peer_text(content: str) -> Optional[str]:
        content = (content or "").strip()
        if not content:
            return None
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
        if "to=user" in content:
            content = content.split("to=user", 1)[1]
        content = re.sub(r"^(?:to=\w+\s*|<\|[^|]+\|>\s*)+", "", content).strip()
        return content or None

    def _post_chat(self, payload: dict) -> dict:
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as r:
            return json.loads(r.read().decode("utf-8"))

    def query(
        self,
        messages: list[dict],
        max_tokens: int = 384,
        temperature: float = 0.0,
        reasoning_effort: str = "none",
        think_budget: int = 2560,
    ) -> Optional[str]:
        return self.query_with_reason(messages, max_tokens, temperature, reasoning_effort, think_budget)[0]

    def query_with_reason(
        self,
        messages: list[dict],
        max_tokens: int = 384,
        temperature: float = 0.0,
        reasoning_effort: str = "none",
        think_budget: int = 2560,
    ) -> tuple[Optional[str], Optional[str]]:
        """Like `query`, but returns `(answer, None)` or `(None, reason)`.

        Reasons: `timeout`, `thinking_only` (reasoning but no answer), `empty`, `http_<code>`,
        `connection_error`, `bad_response`.
        """
        eff = (reasoning_effort or "none").strip().lower()
        req_effort = "high" if eff == "auto" else eff
        if req_effort == "high":
            first_max = int(think_budget) + max(int(max_tokens), 1024)
        else:
            first_max = max(int(max_tokens), 512)
        payload = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": first_max,
            "temperature": float(temperature),
            "reasoning_effort": req_effort,
        }
        if req_effort == "high":
            payload["thinking_token_budget"] = int(think_budget)
        payload.update(self.extra_body)
        try:
            obj = self._post_chat(payload)
            msg = obj["choices"][0]["message"]
            cleaned = self._clean_peer_text(msg.get("content") or "")
            if cleaned:
                return cleaned, None
            # Think-Budget Capping Rescue: if reasoning_effort="high"/"auto" exhausted max_tokens inside <think>,
            # feed the reasoning tail into a fast low-effort finalization pass so output is NEVER empty!
            reasoning = (msg.get("reasoning_content") or "").strip()
            if reasoning:
                tail = reasoning[-3500:]
                followup = list(messages) + [
                    {"role": "assistant", "content": f"Working analysis:\n{tail}"},
                    {
                        "role": "user",
                        "content": (
                            "Finalize now without further deliberation. Based on your analysis above, "
                            "output ONLY the final answer (or a single self-contained ```python ... ``` code block if code was requested)."
                        ),
                    },
                ]
                obj2 = self._post_chat({
                    "model": self.model_id,
                    "messages": followup,
                    "max_tokens": max(int(max_tokens), 768),
                    "temperature": 0.0,
                    "reasoning_effort": "low",
                    **self.extra_body,
                })
                final = self._clean_peer_text(obj2["choices"][0]["message"].get("content") or "")
                return final, None if final else "thinking_only"
            return None, "empty"
        except Exception as e:
            return None, failure_reason(e)


class SearXNGClient:
    """Generic local SearXNG JSON search client for Tier-1.5 live factual grounding."""

    _NOISE_RE = re.compile(
        r"(?:人名のみ|簡潔に|一言で|日本語で|英語で)*(?:答えて|教えてください|回答してください|回答せよ)[。．.!！?？]*$"
        r"|(?:Answer|Reply)\s+(?:concisely|briefly|in one word)[^.?!]*[.?!]*$",
        flags=re.I,
    )

    def __init__(self, base_url: str, max_results: int = 4, timeout_sec: float = 5.0):
        self.base_url = base_url.rstrip("/")
        self.max_results = max(1, int(max_results))
        self.timeout_sec = float(timeout_sec)

    def _clean_query(self, prompt: str) -> str:
        q = prompt.strip().splitlines()[0].strip()
        q = self._NOISE_RE.sub("", q).strip()
        return q[:160]

    def search(self, prompt: str) -> list[dict[str, str]]:
        q = self._clean_query(prompt)
        if not q:
            return []
        url = f"{self.base_url}/search?q={urllib.parse.quote(q)}&format=json"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ForkMind/1.1"}, method="GET")
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as r:
                data = json.loads(r.read().decode("utf-8"))
        except Exception:
            return []

        snippets: list[dict[str, str]] = []
        for ib in (data.get("infoboxes") or [])[:1]:
            txt = (ib.get("content") or "").strip()
            if txt:
                snippets.append({"title": ib.get("infobox", "Infobox"), "text": txt[:450]})
        for res in (data.get("results") or []):
            title = (res.get("title") or "").strip()
            content = (res.get("content") or "").strip()
            if title or content:
                snippets.append({"title": title[:120], "text": content[:400]})
            if len(snippets) >= self.max_results:
                break
        return snippets


class KnowledgeRescue:
    """Three-tier uncertainty-triggered rescue:
      Tier 1  : Local UDR knowledge index
      Tier 1.5: Optional local SearXNG web search grounding
      Tier 2  : Optional OpenAI-compatible Peer Oracle
    """

    def __init__(
        self,
        index: HybridKnowledgeIndex,
        search_client: Optional[SearXNGClient] = None,
        peer: Optional[PeerOracleClient] = None,
        entropy_max_thresh: float = 2.20,
        entropy_mean_thresh: float = 0.65,
        udr_score_thresh: float = 8.0,
    ):
        self.index = index
        self.search_client = search_client
        self.peer = peer
        self.entropy_max_thresh = entropy_max_thresh
        self.entropy_mean_thresh = entropy_mean_thresh
        self.udr_score_thresh = udr_score_thresh
        self.stats = {
            "rescue_checked": 0,
            "rescue_triggered": 0,
            "rescue_udr_hits": 0,
            "rescue_web_hits": 0,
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

    def _grounded_answer(
        self,
        engine,
        messages: list[dict],
        user_prompt: str,
        ctx: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> Optional[str]:
        grounded_msgs = list(messages[:-1]) + [
            {
                "role": "user",
                "content": (
                    f"Reference Evidence:\n{ctx}\n\n"
                    f"Question: {user_prompt}\n"
                    "Answer concisely and accurately based ONLY on the reference evidence above. "
                    "Match the language of the question. "
                    "If the reference evidence does not contain the exact answer, reply strictly with UNKNOWN."
                ),
            }
        ]
        ids, sb = format_chat_with_boundary(engine.tok, engine.profile, grounded_msgs, enable_think=False)
        snap, _, _, _ = engine.prefill_with_prefix_cache(ids, system_boundary=sb)
        r = engine.decode_from_snapshot(snap, max_tokens=min(max_tokens, 256), temperature=temperature, top_p=top_p)
        ans, _ = clean_model_output(r.text, engine.profile, keep_thinking=False)
        if ans and "unknown" not in ans.lower() and "不明" not in ans:
            return ans
        return None

    def execute(
        self,
        engine,
        messages: list[dict],
        user_prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> tuple[Optional[str], str, float]:
        """Run Tier-1 UDR -> Tier-1.5 SearXNG Web Search -> Tier-2 Peer Oracle rescue."""
        t0 = time.perf_counter()
        self.stats["rescue_triggered"] += 1

        # Tier 1: Local UDR knowledge index
        if self.index is not None and self.index.N > 0 and user_prompt:
            hits = self.index.search(user_prompt, top_k=2)
            if hits and hits[0][0] >= self.udr_score_thresh:
                ctx = "\n".join(f"[{d['title']}] {d['text']}" for _, d in hits if d.get("text"))
                ans_u = self._grounded_answer(engine, messages, user_prompt, ctx, max_tokens, temperature, top_p)
                if ans_u:
                    self.stats["rescue_udr_hits"] += 1
                    return ans_u, "udr", round(time.perf_counter() - t0, 3)

        # Tier 1.5: Local SearXNG live web search grounding
        if self.search_client is not None and user_prompt:
            web_hits = self.search_client.search(user_prompt)
            if web_hits:
                ctx = "\n".join(f"[{d['title']}] {d['text']}" for d in web_hits)
                ans_w = self._grounded_answer(engine, messages, user_prompt, ctx, max_tokens, temperature, top_p)
                if ans_w:
                    self.stats["rescue_web_hits"] += 1
                    return ans_w, "web_search", round(time.perf_counter() - t0, 3)

        # Tier 2: Generic Peer Oracle endpoint
        if self.peer is not None:
            peer_ans = self.peer.query(messages, max_tokens=max_tokens, temperature=temperature)
            if peer_ans:
                self.stats["rescue_peer_hits"] += 1
                return peer_ans, "peer", round(time.perf_counter() - t0, 3)

        return None, "none", round(time.perf_counter() - t0, 3)
