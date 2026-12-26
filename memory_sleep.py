#!/usr/bin/env python3
"""ForkMind v2.0 MemT Episodic Memory & Sleep Consolidation Engine (`memory_sleep.py`).

Provides:
  1. MemT Episodic Buffer (`add_episode`, `recall`):
     - Stores raw interaction/fact episodes persistently in JSONL (`memory_dir/episodes.jsonl`).
     - Retrieves top-k relevant consolidated memories + recent episodes via lexical + optional embedding similarity.
  2. Sleep Consolidation (`run_sleep`):
     - Compacts unconsolidated episodes into crisp, contradiction-free factual memory cards
       using a configured MemT/Sleep-capable peer (e.g. `qwen4-35b-a3b-ja-memt`) or fallback deterministic compressor.
     - Persists consolidated cards (`memory_dir/consolidated.json`) and exports them as markdown files
       so ForkMind's live UDR HybridKnowledgeIndex automatically indexes them for <1 ms recall!
"""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional


def _tokenize_simple(text: str) -> set[str]:
    text = (text or "").lower()
    words = set(re.findall(r"[a-z0-9_]{2,}", text))
    # Character 2-grams for CJK / Japanese matching
    cjk = re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]+", text)
    for seg in cjk:
        if len(seg) == 1:
            words.add(seg)
        else:
            for i in range(len(seg) - 1):
                words.add(seg[i : i + 2])
    return words


def _jaccard_overlap(q_toks: set[str], d_toks: set[str]) -> float:
    if not q_toks or not d_toks:
        return 0.0
    inter = len(q_toks & d_toks)
    return inter / max(1, min(len(q_toks), len(d_toks)))


class MemTSleepManager:
    """Persistent MemT episodic buffer + Sleep consolidation + UDR sync."""

    def __init__(
        self,
        memory_dir: str | Path,
        sleep_peer=None,
        on_consolidate: Optional[Callable[[list[dict[str, Any]]], None]] = None,
    ):
        self.dir = Path(memory_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.episodes_path = self.dir / "episodes.jsonl"
        self.cards_path = self.dir / "consolidated.json"
        self.udr_export_dir = self.dir / "udr_cards"
        self.udr_export_dir.mkdir(parents=True, exist_ok=True)
        self.sleep_peer = sleep_peer
        self.on_consolidate = on_consolidate
        self._lock = threading.Lock()

        self.episodes: list[dict[str, Any]] = []
        self.cards: list[dict[str, Any]] = []
        self.stats = {
            "episodes_total": 0,
            "episodes_pending": 0,
            "cards_total": 0,
            "sleep_runs": 0,
            "recalls": 0,
            "last_sleep_ts": None,
        }
        self._load()

    def _load(self) -> None:
        if self.episodes_path.is_file():
            for line in self.episodes_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    self.episodes.append(json.loads(line))
                except Exception:
                    pass
        if self.cards_path.is_file():
            try:
                self.cards = json.loads(self.cards_path.read_text(encoding="utf-8"))
            except Exception:
                self.cards = []
        self._refresh_stats()

    def _refresh_stats(self) -> None:
        self.stats["episodes_total"] = len(self.episodes)
        self.stats["episodes_pending"] = sum(1 for e in self.episodes if not e.get("consolidated"))
        self.stats["cards_total"] = len(self.cards)

    def add_episode(self, text: str, role: str = "user", tags: Optional[list[str]] = None) -> dict[str, Any]:
        text = (text or "").strip()
        if not text:
            return {"added": False}
        ep = {
            "id": f"ep_{int(time.time() * 1000)}_{len(self.episodes)}",
            "ts": time.time(),
            "role": role,
            "text": text,
            "tags": list(tags or []),
            "consolidated": False,
        }
        with self._lock:
            self.episodes.append(ep)
            with self.episodes_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(ep, ensure_ascii=False) + "\n")
            self._refresh_stats()
        return {"added": True, "episode": ep, "pending": self.stats["episodes_pending"]}

    def recall(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        """Retrieve top-k relevant consolidated cards + pending episodes."""
        q_toks = _tokenize_simple(query)
        scored: list[tuple[float, dict[str, Any]]] = []
        with self._lock:
            self.stats["recalls"] += 1
            for card in self.cards:
                body = f"{card.get('topic', '')} {card.get('fact', '')}"
                sc = _jaccard_overlap(q_toks, _tokenize_simple(body))
                if sc > 0.08:
                    scored.append((sc + 0.15, {"source": "consolidated", "score": round(sc, 3), **card}))
            for ep in self.episodes[-50:]:
                if ep.get("consolidated"):
                    continue
                sc = _jaccard_overlap(q_toks, _tokenize_simple(ep.get("text", "")))
                if sc > 0.12:
                    scored.append((sc, {"source": "episode", "score": round(sc, 3), "fact": ep["text"], "ts": ep["ts"]}))
        scored.sort(key=lambda x: -x[0])
        return [item for _, item in scored[:top_k]]

    def format_memory_context(self, query: str, top_k: int = 4) -> str:
        hits = self.recall(query, top_k=top_k)
        if not hits:
            return ""
        lines = ["[MemT Recalled Memory]"]
        for h in hits:
            topic = h.get("topic")
            prefix = f"- [{topic}] " if topic else "- "
            lines.append(f"{prefix}{h.get('fact', '')}")
        return "\n".join(lines)

    def _save_state(self) -> None:
        self.cards_path.write_text(json.dumps(self.cards, ensure_ascii=False, indent=2), encoding="utf-8")
        with self.episodes_path.open("w", encoding="utf-8") as f:
            for ep in self.episodes:
                f.write(json.dumps(ep, ensure_ascii=False) + "\n")
        # Export consolidated cards as markdown for UDR indexing
        md_lines = ["# Consolidated MemT Memory Cards\n"]
        for c in self.cards:
            md_lines.append(f"## {c.get('topic', 'Fact')}\n{c.get('fact', '')}\n")
        (self.udr_export_dir / "memt_consolidated.md").write_text("\n".join(md_lines), encoding="utf-8")
        self._refresh_stats()

    def run_sleep(self, force: bool = False) -> dict[str, Any]:
        """Run Sleep consolidation over pending episodes -> deduplicated factual memory cards."""
        t0 = time.perf_counter()
        with self._lock:
            pending = [e for e in self.episodes if not e.get("consolidated")]
            existing_cards = list(self.cards)

        if not pending and not force:
            return {
                "status": "skipped",
                "reason": "no_pending_episodes",
                "cards_total": len(existing_cards),
                "elapsed_sec": 0.0,
            }

        new_cards: list[dict[str, Any]] = []
        used_llm = False
        if self.sleep_peer is not None and pending:
            ep_block = "\n".join(f"- ({e.get('role', 'user')}) {e['text']}" for e in pending[-40:])
            existing_block = (
                "\n".join(f"- [{c.get('topic', 'fact')}] {c.get('fact', '')}" for c in existing_cards[-30:])
                if existing_cards
                else "(none)"
            )
            msgs = [
                {
                    "role": "system",
                    "content": (
                        "You are a Sleep Memory Consolidation engine (MemT + Drexpactor). "
                        "Distill the new raw episodes into concise, durable factual memory cards. "
                        "Merge duplicates, discard chatter/noise, and resolve contradictions by keeping the newest fact. "
                        "Return ONLY a JSON array of objects: [{\"topic\": \"short topic\", \"fact\": \"concise durable fact\"}]."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Existing Memory Cards:\n{existing_block}\n\nNew Raw Episodes:\n{ep_block}\n\nOutput the updated JSON array of consolidated memory cards:",
                },
            ]
            raw = self.sleep_peer.query(msgs, max_tokens=1024, temperature=0.0, reasoning_effort="low")
            if raw:
                m = re.search(r"\[.*\]", raw, flags=re.S)
                if m:
                    try:
                        parsed = json.loads(m.group(0))
                        if isinstance(parsed, list):
                            for item in parsed:
                                if isinstance(item, dict) and item.get("fact"):
                                    new_cards.append({
                                        "topic": str(item.get("topic") or "memory")[:60],
                                        "fact": str(item["fact"]).strip(),
                                        "updated_ts": time.time(),
                                    })
                            used_llm = bool(new_cards)
                    except Exception:
                        pass

        # Deterministic fallback compression if peer unavailable or JSON parse failed
        if not used_llm:
            merged = list(existing_cards)
            seen = {c.get("fact", "").strip().lower() for c in merged}
            for e in pending:
                txt = e["text"].strip()
                if txt.lower() not in seen:
                    seen.add(txt.lower())
                    merged.append({
                        "topic": (e["tags"][0] if e.get("tags") else "episode"),
                        "fact": txt,
                        "updated_ts": time.time(),
                    })
            new_cards = merged

        with self._lock:
            for e in pending:
                e["consolidated"] = True
            self.cards = new_cards
            self.stats["sleep_runs"] += 1
            self.stats["last_sleep_ts"] = time.time()
            self._save_state()

        if self.on_consolidate is not None:
            try:
                self.on_consolidate(new_cards)
            except Exception:
                pass

        return {
            "status": "ok",
            "used_llm": used_llm,
            "episodes_consolidated": len(pending),
            "cards_total": len(self.cards),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }
