#!/usr/bin/env python3
"""ForkMind Harness-Zero Module (`harness_zero.py`, inspired by arXiv:2609.24974v2).

"Harness-Zero: Harness Distillation via Agent-as-Harness"
Captures successful trajectories produced under heavy runtime harnesses (Web search/fetch loops,
ForkMind Council, UDR/Harness branching), canonicalizes them into clean single-pass target-harness
demonstrations, and exports ready-to-run `mlx_lm.lora` distillation datasets so specialized
harnesses can be removed at deployment while cutting inference token usage.
"""
from __future__ import annotations

import datetime as _dt
import json
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Optional

from memory_safety import scrub_secrets

_TOOL_TAG_RE = re.compile(r"\[\[\s*(?:SEARCH|FETCH)\s*:[^\]]+\]\]|<tool_call>[\s\S]*?</tool_call>", re.IGNORECASE)
_MEMORY_BLOCK_RE = re.compile(r"<forkmind_memory>[\s\S]*?</forkmind_memory>\s*", re.IGNORECASE)
_AUTO_FETCH_BLOCK_RE = re.compile(r"\n*\[添付URLの自動取得結果\][\s\S]*$", re.IGNORECASE)

DEFAULT_TARGET_SYSTEM_PROMPT = (
    "あなたは正確で簡潔な日本語AIアシスタントです。"
    "不要な前置きやツールタグを出力せず、根拠に基づいた分かりやすい回答を直接出力してください。"
)


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _est_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text) // 3)


def canonicalize_user_prompt(raw_prompt: str) -> str:
    """Strip runtime harness injections so the student sees the clean target-harness prompt."""
    out = _MEMORY_BLOCK_RE.sub("", raw_prompt or "")
    out = _AUTO_FETCH_BLOCK_RE.sub("", out)
    return scrub_secrets(out.strip())[0]


def canonicalize_assistant_response(raw_response: str) -> str:
    """Strip intermediate harness tool tags and normalize whitespace for single-pass deployment."""
    out = _TOOL_TAG_RE.sub("", raw_response or "")
    out = re.sub(r"\n{3,}", "\n\n", out)
    return scrub_secrets(out.strip())[0]


def score_trajectory(
    clean_prompt: str,
    clean_response: str,
    tool_events: list[dict[str, Any]],
) -> float:
    """Deterministic quality heuristic in [0.0, 1.0] for curating distillation candidates."""
    if not clean_prompt or not clean_response:
        return 0.0
    if len(clean_response) < 20:
        return 0.15

    score = 0.50
    if len(clean_response) >= 60:
        score += 0.15
    done_tools = [e for e in (tool_events or []) if e.get("status") == "done"]
    err_tools = [e for e in (tool_events or []) if e.get("status") == "error"]
    if done_tools:
        score += 0.15
    if err_tools and not done_tools:
        score -= 0.25
    if "](http" in clean_response:
        score += 0.10

    # Penalize obvious repetition collapse (e.g., 6-gram loop)
    if len(clean_response) >= 120:
        grams = [clean_response[i : i + 6] for i in range(len(clean_response) - 6)]
        unique_ratio = len(set(grams)) / max(len(grams), 1)
        if unique_ratio < 0.45:
            score -= 0.45
        elif unique_ratio >= 0.70:
            score += 0.10

    return round(max(0.0, min(1.0, score)), 3)


class HarnessZeroStore:
    """SQLite trajectory store + MLX LoRA dataset exporter for Harness Distillation."""

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.base_dir / "harness_zero.sqlite3"
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS trajectories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_harness TEXT NOT NULL,
                    model_id TEXT NOT NULL DEFAULT '',
                    user_prompt TEXT NOT NULL,
                    target_response TEXT NOT NULL,
                    reasoning_chars INTEGER NOT NULL DEFAULT 0,
                    tool_events_json TEXT NOT NULL DEFAULT '[]',
                    harness_tokens INTEGER NOT NULL DEFAULT 0,
                    distilled_tokens INTEGER NOT NULL DEFAULT 0,
                    token_savings_pct REAL NOT NULL DEFAULT 0.0,
                    quality_score REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'collected',
                    created_at TEXT NOT NULL
                );
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_hz_quality ON trajectories(quality_score DESC);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_hz_harness ON trajectories(source_harness);")
            self._conn.commit()

    def record_trajectory(
        self,
        *,
        source_harness: str,
        user_prompt: str,
        teacher_response: str,
        reasoning: str = "",
        tool_events: Optional[list[dict[str, Any]]] = None,
        model_id: str = "",
        extra_harness_tokens: int = 0,
    ) -> dict[str, Any]:
        """Record a harness-assisted run and canonicalize it for single-pass distillation."""
        clean_prompt = canonicalize_user_prompt(user_prompt)
        clean_response = canonicalize_assistant_response(teacher_response)
        if not clean_prompt or not clean_response:
            return {"recorded": False, "reason": "empty_after_canonicalize"}

        tools = list(tool_events or [])
        distilled_toks = _est_tokens(clean_response)
        tool_overhead_toks = sum(_est_tokens(json.dumps(t, ensure_ascii=False)) for t in tools) + extra_harness_tokens
        harness_toks = max(distilled_toks, distilled_toks + _est_tokens(reasoning) + tool_overhead_toks)
        savings_pct = round(max(0.0, (1.0 - distilled_toks / max(harness_toks, 1)) * 100.0), 1)
        q_score = score_trajectory(clean_prompt, clean_response, tools)
        status = "curated" if q_score >= 0.65 else "collected"
        ts = _now_iso()

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO trajectories(
                    source_harness, model_id, user_prompt, target_response,
                    reasoning_chars, tool_events_json, harness_tokens, distilled_tokens,
                    token_savings_pct, quality_score, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_harness,
                    model_id,
                    clean_prompt,
                    clean_response,
                    len(reasoning or ""),
                    json.dumps(tools, ensure_ascii=False),
                    harness_toks,
                    distilled_toks,
                    savings_pct,
                    q_score,
                    status,
                    ts,
                ),
            )
            row_id = int(cur.lastrowid)
            self._conn.commit()

        return {
            "recorded": True,
            "id": row_id,
            "status": status,
            "quality_score": q_score,
            "harness_tokens": harness_toks,
            "distilled_tokens": distilled_toks,
            "token_savings_pct": savings_pct,
        }

    def export_mlx_lora_dataset(
        self,
        *,
        out_dir: Optional[str | Path] = None,
        min_quality: float = 0.65,
        system_prompt: str = DEFAULT_TARGET_SYSTEM_PROMPT,
        valid_ratio: float = 0.1,
        base_model_path: str = "<MODEL_DIR>",
    ) -> dict[str, Any]:
        """Export curated trajectories as `train.jsonl` & `valid.jsonl` for `mlx_lm.lora`."""
        target_dir = Path(out_dir) if out_dir else (self.base_dir / "dataset")
        target_dir.mkdir(parents=True, exist_ok=True)

        with self._lock:
            cur = self._conn.cursor()
            rows = cur.execute(
                """
                SELECT id, user_prompt, target_response, source_harness, quality_score
                FROM trajectories
                WHERE quality_score >= ?
                ORDER BY id ASC
                """,
                (float(min_quality),),
            ).fetchall()

        examples: list[dict[str, Any]] = []
        ids: list[int] = []
        for r in rows:
            ids.append(int(r["id"]))
            examples.append(
                {
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": str(r["user_prompt"])},
                        {"role": "assistant", "content": str(r["target_response"])},
                    ]
                }
            )

        if not examples:
            return {
                "exported": 0,
                "train_count": 0,
                "valid_count": 0,
                "dataset_dir": str(target_dir),
                "message": "No trajectories matched min_quality threshold.",
            }

        n_valid = max(1, int(round(len(examples) * valid_ratio))) if len(examples) >= 5 else 0
        train_rows = examples[: len(examples) - n_valid] if n_valid else examples
        valid_rows = examples[len(examples) - n_valid :] if n_valid else examples[:1]

        train_path = target_dir / "train.jsonl"
        valid_path = target_dir / "valid.jsonl"
        train_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in train_rows) + "\n", encoding="utf-8")
        valid_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in valid_rows) + "\n", encoding="utf-8")

        adapter_out = self.base_dir / "adapters"
        lora_cmd = (
            f"python3 -m mlx_lm.lora --model {base_model_path} --train "
            f"--data {target_dir} --adapter-path {adapter_out} "
            f"--iters {max(100, len(train_rows) * 4)} --batch-size 1 --num-layers 16 --learning-rate 1e-5"
        )

        with self._lock:
            cur = self._conn.cursor()
            cur.executemany("UPDATE trajectories SET status = 'exported' WHERE id = ?", [(i,) for i in ids])
            self._conn.commit()

        return {
            "exported": len(examples),
            "train_count": len(train_rows),
            "valid_count": len(valid_rows),
            "dataset_dir": str(target_dir),
            "train_path": str(train_path),
            "valid_path": str(valid_path),
            "adapter_path": str(adapter_out),
            "mlx_lora_command": lora_cmd,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            cur = self._conn.cursor()
            total = int(cur.execute("SELECT COUNT(*) FROM trajectories").fetchone()[0])
            curated = int(cur.execute("SELECT COUNT(*) FROM trajectories WHERE quality_score >= 0.65").fetchone()[0])
            avg_sav = cur.execute("SELECT AVG(token_savings_pct) FROM trajectories").fetchone()[0]
            by_h = {
                str(r[0]): int(r[1])
                for r in cur.execute("SELECT source_harness, COUNT(*) FROM trajectories GROUP BY source_harness").fetchall()
            }
        return {
            "total_trajectories": total,
            "curated_ready": curated,
            "avg_token_savings_pct": round(float(avg_sav or 0.0), 1),
            "by_harness": by_h,
            "db_path": str(self.db_path),
        }
