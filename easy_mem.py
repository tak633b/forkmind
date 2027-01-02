#!/usr/bin/env python3
"""ForkMind EasyMem Module (`easy_mem.py`, inspired by arXiv:2612.50633v1).

"EasyMem: Making Long-Term Conversational Memory Easier for Smaller Language Models"
Unburdens small / low-bit local models by shifting heavy memory work to deterministic modules:
  1. Verbatim Turn Storage + Role-Selective Human Anchors (SQLite WAL + dual FTS5 views)
  2. LLM-Free Dual-View Reciprocal Rank Fusion (raw turns + human anchors + char-bigram fallback)
  3. Deterministic Temporal Alignment & Participant Scoping
  4. Lightweight Semantic Router + Conditional Symbolic Verifier (exact dates, elapsed days, sums/counts)
"""
from __future__ import annotations

import datetime as _dt
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Optional

from memory_safety import is_background_origin, scrub_secrets

_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)")
_JP_DATE_RE = re.compile(r"(\d{4})年(\d{1,2})月(\d{1,2})日")
_JP_YM_RE = re.compile(r"(\d{4})年(\d{1,2})月(?!\d)")
_DAYS_AGO_JP_RE = re.compile(r"(\d+)\s*日前")
_DAYS_AGO_EN_RE = re.compile(r"\b(\d+)\s+days?\s+ago\b", re.IGNORECASE)
_WEEKS_AGO_JP_RE = re.compile(r"(\d+)\s*週間前")
_WEEKS_AGO_EN_RE = re.compile(r"\b(\d+)\s+weeks?\s+ago\b", re.IGNORECASE)

_ANCHOR_SIGNAL_RE = re.compile(
    r"(?:決定|予定|約束|名前|好き|嫌い|禁止|原則|必ず|予算|円|ドル|%|https?://|"
    r"\d{4}[-/年]\d{1,2}|prefer|always|never|decided|deadline|budget|remember|my\s+name)",
    re.IGNORECASE,
)

_GREETING_ONLY_RE = re.compile(
    r"^(?:こんにちは|こんばんは|おはよう|ありがとう|よろしく|了解|ok|okay|hi|hello|hey|thanks|thx|テスト|test)[\s!！。.?？]*$",
    re.IGNORECASE,
)

_TEMPORAL_QUERY_RE = re.compile(
    r"(?:いつ|何日前|何日|先週|先月|昨日|おととい|一昨日|今年|去年|昨年|\d+日前|\d+週間前|"
    r"\d{4}[-/年]\d{1,2}|when|how\s+many\s+days|days?\s+ago|yesterday|last\s+week|last\s+month)",
    re.IGNORECASE,
)

_ARITH_QUERY_RE = re.compile(
    r"(?:合計|総計|全部で|何個|何件|いくつ|平均|差額|残り|total|sum|how\s+many|count|average|difference)",
    re.IGNORECASE,
)

_USER_SCOPE_RE = re.compile(
    r"(?:私が言った|僕が言った|俺が言った|自分が言った|ユーザーの発言|what\s+did\s+i\s+say|i\s+mentioned|my\s+previous)",
    re.IGNORECASE,
)

_ASSISTANT_SCOPE_RE = re.compile(
    r"(?:あなたが言った|君が言った|さっきの回答|アシスタントの|what\s+did\s+you\s+say|your\s+previous)",
    re.IGNORECASE,
)

_NUM_UNIT_RE = re.compile(r"(?<![A-Za-z0-9_])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(円|万円|ドル|USD|JPY|GB|MB|TB|個|件|人|回|分|時間|日|%|tok/s)?")


def _now_utc(now: Optional[_dt.datetime] = None) -> _dt.datetime:
    if now is None:
        return _dt.datetime.now(_dt.timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=_dt.timezone.utc)
    return now.astimezone(_dt.timezone.utc)


def _to_iso(dt: _dt.datetime) -> str:
    return _now_utc(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_date(ts_iso: str) -> Optional[_dt.date]:
    if not ts_iso:
        return None
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", ts_iso.strip())
    if not m:
        return None
    try:
        return _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def _tokenize_fts(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]{2,}|[\u3040-\u30ff\u4e00-\u9fff]{2,}", query or "")
    if not tokens:
        return ""
    seen: set[str] = set()
    uniq: list[str] = []
    for t in tokens:
        low = t.lower()
        if low not in seen:
            seen.add(low)
            uniq.append(f'"{t}"')
        if len(uniq) >= 12:
            break
    return " OR ".join(uniq)


def _char_bigrams(text: str) -> set[str]:
    norm = re.sub(r"\s+", "", (text or "").lower())
    if len(norm) < 2:
        return {norm} if norm else set()
    return {norm[i : i + 2] for i in range(len(norm) - 1)}


def _is_human_anchor(role: str, text: str) -> bool:
    """Role-selective human anchor detector (EasyMem: prioritize human turns with concrete content)."""
    if (role or "").lower() != "user":
        return False
    cleaned = (text or "").strip()
    if len(cleaned) < 8 or _GREETING_ONLY_RE.match(cleaned):
        return False
    if _ANCHOR_SIGNAL_RE.search(cleaned):
        return True
    return len(cleaned) >= 24


def extract_temporal_window(
    query: str,
    now: Optional[_dt.datetime] = None,
) -> dict[str, Optional[str]]:
    """Deterministically resolve all relative/explicit dates in query to a spanning [start_date, end_date]."""
    ref = _now_utc(now).date()
    q = query or ""
    low = q.lower()
    spans: list[tuple[_dt.date, _dt.date, str]] = []

    for m in _ISO_DATE_RE.finditer(q):
        try:
            d = _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            spans.append((d, d, d.isoformat()))
        except ValueError:
            pass

    for m in _JP_DATE_RE.finditer(q):
        try:
            d = _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            spans.append((d, d, d.isoformat()))
        except ValueError:
            pass

    for m in _JP_YM_RE.finditer(q):
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            start = _dt.date(y, mo, 1)
            next_m = _dt.date(y + (1 if mo == 12 else 0), 1 if mo == 12 else mo + 1, 1)
            spans.append((start, next_m - _dt.timedelta(days=1), f"{y}-{mo:02d}"))

    for rx in (_DAYS_AGO_JP_RE, _DAYS_AGO_EN_RE):
        for m in rx.finditer(q):
            n = min(int(m.group(1)), 3650)
            d = ref - _dt.timedelta(days=n)
            spans.append((d, d, f"{n}日前({d.isoformat()})"))

    for rx in (_WEEKS_AGO_JP_RE, _WEEKS_AGO_EN_RE):
        for m in rx.finditer(q):
            n = min(int(m.group(1)), 520)
            center = ref - _dt.timedelta(days=7 * n)
            spans.append((center - _dt.timedelta(days=3), center + _dt.timedelta(days=3), f"{n}週間前付近"))

    if "昨日" in q or "yesterday" in low:
        d = ref - _dt.timedelta(days=1)
        spans.append((d, d, f"昨日({d.isoformat()})"))
    if "おととい" in q or "一昨日" in q:
        d = ref - _dt.timedelta(days=2)
        spans.append((d, d, f"一昨日({d.isoformat()})"))
    if "今日" in q or "today" in low:
        spans.append((ref, ref, f"今日({ref.isoformat()})"))
    if "先週" in q or "last week" in low:
        start = ref - _dt.timedelta(days=ref.weekday() + 7)
        end = start + _dt.timedelta(days=6)
        spans.append((start, end, f"先週({start}〜{end})"))
    if "先月" in q or "last month" in low:
        first_this = ref.replace(day=1)
        end = first_this - _dt.timedelta(days=1)
        start = end.replace(day=1)
        spans.append((start, end, f"先月({start}〜{end})"))

    if not spans:
        return {"start_date": None, "end_date": None, "label": None}
    min_start = min(s[0] for s in spans)
    max_end = max(s[1] for s in spans)
    label = "・".join(dict.fromkeys(s[2] for s in spans))
    return {"start_date": min_start.isoformat(), "end_date": max_end.isoformat(), "label": label}


def detect_participant_scope(query: str) -> Optional[str]:
    if _USER_SCOPE_RE.search(query or ""):
        return "user"
    if _ASSISTANT_SCOPE_RE.search(query or ""):
        return "assistant"
    return None


def route_query(query: str) -> dict[str, Any]:
    """Lightweight deterministic 1-step semantic router (EasyMem front-end)."""
    q = (query or "").strip()
    if not q or _GREETING_ONLY_RE.match(q):
        return {"route": "SKIP", "temporal": False, "arithmetic": False, "role_scope": None}
    is_temp = bool(_TEMPORAL_QUERY_RE.search(q))
    is_arith = bool(_ARITH_QUERY_RE.search(q))
    scope = detect_participant_scope(q)
    if is_temp and is_arith:
        r = "TEMPORAL_ARITH"
    elif is_temp:
        r = "TEMPORAL"
    elif is_arith:
        r = "ARITHMETIC"
    else:
        r = "LOOKUP"
    return {"route": r, "temporal": is_temp, "arithmetic": is_arith, "role_scope": scope}


def run_symbolic_verifier(
    query: str,
    hits: list[dict[str, Any]],
    route_info: dict[str, Any],
    now: Optional[_dt.datetime] = None,
) -> list[str]:
    """Conditional symbolic verifier: exact date diffs and arithmetic counts/sums."""
    notes: list[str] = []
    ref_dt = _now_utc(now)
    ref_date = ref_dt.date()

    if route_info.get("temporal"):
        tw = extract_temporal_window(query, now=ref_dt)
        if tw.get("label"):
            notes.append(f"基準日={ref_date.isoformat()} / クエリ対象期間={tw['label']} ({tw['start_date']}..{tw['end_date']})")
        else:
            notes.append(f"基準日={ref_date.isoformat()}")
        for h in hits[:3]:
            d = _parse_iso_date(str(h.get("ts_iso") or ""))
            if d is not None:
                diff = (ref_date - d).days
                notes.append(f"ターン#{h['id']} ({d.isoformat()}): 基準日から {diff} 日前")

    if route_info.get("arithmetic") and hits:
        notes.append(f"一致した関連ターン数={len(hits)}件")
        unit_totals: dict[str, list[float]] = {}
        for h in hits[:5]:
            for m in _NUM_UNIT_RE.finditer(str(h.get("text") or "")):
                unit = m.group(2)
                if not unit:
                    continue
                try:
                    val = float(m.group(1).replace(",", ""))
                except ValueError:
                    continue
                unit_totals.setdefault(unit, []).append(val)
        for unit, vals in list(unit_totals.items())[:3]:
            if len(vals) >= 2:
                total = sum(vals)
                fmt_total = f"{int(total):,}" if total.is_integer() else f"{total:,.2f}"
                notes.append(f"抽出数値合計 ({unit}): {fmt_total}{unit} ({len(vals)}件)")

    return notes


class EasyMemStore:
    """SQLite-backed verbatim turn + human anchor store with LLM-free dual-view retrieval."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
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
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL DEFAULT 'default',
                    role TEXT NOT NULL,
                    speaker TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    ts_iso TEXT NOT NULL,
                    is_anchor INTEGER NOT NULL DEFAULT 0,
                    origin TEXT NOT NULL DEFAULT 'user'
                );
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_turns_ts ON turns(ts_iso);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_turns_role ON turns(role);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_turns_anchor ON turns(is_anchor);")
            cur.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
                    text,
                    content='turns',
                    content_rowid='id',
                    tokenize='unicode61'
                );
                """
            )
            self._conn.commit()

    def add_turn(
        self,
        role: str,
        text: str,
        *,
        session_id: str = "default",
        speaker: str = "",
        ts_iso: Optional[str] = None,
        origin: str = "user",
        is_anchor: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Store a conversation turn verbatim and optionally mark it as a human anchor."""
        if is_background_origin(origin):
            return {"stored": False, "reason": "background_origin_skipped"}
        cleaned = scrub_secrets((text or "").strip())[0]
        if not cleaned:
            return {"stored": False, "reason": "empty_text"}
        role_norm = (role or "user").strip().lower()
        spk = (speaker or role_norm).strip()
        ts = ts_iso or _to_iso(_now_utc())
        anchor_flag = int(_is_human_anchor(role_norm, cleaned) if is_anchor is None else bool(is_anchor))

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO turns(session_id, role, speaker, text, ts_iso, is_anchor, origin)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, role_norm, spk, cleaned, ts, anchor_flag, origin),
            )
            row_id = int(cur.lastrowid)
            cur.execute("INSERT INTO turns_fts(rowid, text) VALUES (?, ?)", (row_id, cleaned))
            self._conn.commit()
        return {"stored": True, "id": row_id, "is_anchor": bool(anchor_flag), "ts_iso": ts}

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 4,
        role_scope: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """LLM-free dual-view retrieval (verbatim turns + human anchors fused via RRF)."""
        q = (query or "").strip()
        if not q:
            return []

        where_clauses: list[str] = []
        params: list[Any] = []
        if role_scope in ("user", "assistant"):
            where_clauses.append("t.role = ?")
            params.append(role_scope)
        if start_date:
            where_clauses.append("substr(t.ts_iso, 1, 10) >= ?")
            params.append(start_date)
        if end_date:
            where_clauses.append("substr(t.ts_iso, 1, 10) <= ?")
            params.append(end_date)

        where_sql = (" AND " + " AND ".join(where_clauses)) if where_clauses else ""
        fts_q = _tokenize_fts(q)

        rrf_scores: dict[int, float] = {}
        rows_by_id: dict[int, dict[str, Any]] = {}

        with self._lock:
            cur = self._conn.cursor()
            # View 1: Raw-turn FTS5
            if fts_q:
                try:
                    cur.execute(
                        f"""
                        SELECT t.id, t.session_id, t.role, t.speaker, t.text, t.ts_iso, t.is_anchor
                        FROM turns_fts f
                        JOIN turns t ON t.id = f.rowid
                        WHERE turns_fts MATCH ? {where_sql}
                        ORDER BY bm25(turns_fts)
                        LIMIT 20
                        """,
                        [fts_q] + params,
                    )
                    for rank, row in enumerate(cur.fetchall(), 1):
                        rid = int(row["id"])
                        rows_by_id[rid] = dict(row)
                        rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 1.0 / (60.0 + rank)
                except sqlite3.OperationalError:
                    pass

                # View 2: Role-Selective Human Anchors FTS5 (boosted weight)
                try:
                    cur.execute(
                        f"""
                        SELECT t.id, t.session_id, t.role, t.speaker, t.text, t.ts_iso, t.is_anchor
                        FROM turns_fts f
                        JOIN turns t ON t.id = f.rowid
                        WHERE turns_fts MATCH ? AND t.is_anchor = 1 {where_sql}
                        ORDER BY bm25(turns_fts)
                        LIMIT 15
                        """,
                        [fts_q] + params,
                    )
                    for rank, row in enumerate(cur.fetchall(), 1):
                        rid = int(row["id"])
                        rows_by_id[rid] = dict(row)
                        rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 1.35 / (60.0 + rank)
                except sqlite3.OperationalError:
                    pass

            # View 3: Japanese/CJK char-bigram + keyword substring match over recent turns
            q_grams = _char_bigrams(q)
            q_terms = re.findall(r"[A-Za-z0-9_]{2,}|[\u4e00-\u9fff]{2,}|[\u30a0-\u30ff]{2,}", q)
            if q_grams or q_terms:
                base_where = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
                cur.execute(
                    f"""
                    SELECT t.id, t.session_id, t.role, t.speaker, t.text, t.ts_iso, t.is_anchor
                    FROM turns t
                    {base_where}
                    ORDER BY t.id DESC
                    LIMIT 250
                    """,
                    params,
                )
                scored_bg: list[tuple[float, dict[str, Any]]] = []
                for row in cur.fetchall():
                    d = dict(row)
                    text_val = d["text"]
                    t_grams = _char_bigrams(text_val)
                    overlap = len(q_grams & t_grams) if (q_grams and t_grams) else 0
                    sim = (overlap / (len(q_grams) ** 0.5 * len(t_grams) ** 0.5)) if overlap > 0 else 0.0
                    low_txt = text_val.lower()
                    term_hits = sum(1 for tm in q_terms if tm.lower() in low_txt)
                    sim += 0.15 * term_hits
                    if d["is_anchor"]:
                        sim *= 1.25
                    if sim >= 0.08 or term_hits >= 1:
                        scored_bg.append((sim, d))
                scored_bg.sort(key=lambda x: x[0], reverse=True)
                for rank, (_, d) in enumerate(scored_bg[:15], 1):
                    rid = int(d["id"])
                    rows_by_id[rid] = d
                    rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 1.0 / (60.0 + rank)

            # Temporal-only fallback: if a date window was explicitly requested and lexical hits are empty
            if not rows_by_id and (start_date or end_date):
                base_where = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
                cur.execute(
                    f"""
                    SELECT t.id, t.session_id, t.role, t.speaker, t.text, t.ts_iso, t.is_anchor
                    FROM turns t
                    {base_where}
                    ORDER BY t.is_anchor DESC, t.id DESC
                    LIMIT ?
                    """,
                    params + [top_k],
                )
                for rank, row in enumerate(cur.fetchall(), 1):
                    rid = int(row["id"])
                    rows_by_id[rid] = dict(row)
                    rrf_scores[rid] = 1.0 / (60.0 + rank)

        ranked_ids = sorted(rrf_scores.keys(), key=lambda rid: (-rrf_scores[rid], -rid))[:top_k]
        results: list[dict[str, Any]] = []
        for rid in ranked_ids:
            item = dict(rows_by_id[rid])
            item["score"] = round(rrf_scores[rid], 5)
            results.append(item)
        return results

    def build_memory_lines(
        self,
        query: str,
        *,
        top_k: int = 4,
        now: Optional[_dt.datetime] = None,
    ) -> tuple[list[tuple[str, str]], dict[str, Any]]:
        """Route query, retrieve dual-view verbatim turns, and attach symbolic verification."""
        route_info = route_query(query)
        meta: dict[str, Any] = {
            "route": route_info["route"],
            "role_scope": route_info["role_scope"],
            "temporal_window": None,
            "verbatim_hits": 0,
            "verifier_notes": 0,
        }
        if route_info["route"] == "SKIP":
            return [], meta

        tw = extract_temporal_window(query, now=now) if route_info["temporal"] else {"start_date": None, "end_date": None, "label": None}
        if tw.get("start_date") or tw.get("end_date"):
            meta["temporal_window"] = tw

        hits = self.retrieve(
            query,
            top_k=top_k,
            role_scope=route_info["role_scope"],
            start_date=tw.get("start_date"),
            end_date=tw.get("end_date"),
        )
        # If strict temporal window had zero hits, relax date filter once so recall doesn't drop to 0
        if not hits and (tw.get("start_date") or tw.get("end_date")):
            hits = self.retrieve(query, top_k=top_k, role_scope=route_info["role_scope"])

        lines: list[tuple[str, str]] = []
        verifier_notes = run_symbolic_verifier(query, hits, route_info, now=now)
        for vn in verifier_notes:
            lines.append(("verify", f"- verify: {vn}"))

        for h in hits:
            tag = "anchor" if h.get("is_anchor") else "turn"
            date_part = str(h.get("ts_iso") or "")[:10]
            txt = re.sub(r"\s+", " ", str(h.get("text") or "")).strip()
            if len(txt) > 180:
                txt = txt[:177] + "..."
            lines.append(("easymem", f"- {tag} [{date_part} {h.get('role')}]: {txt}"))

        meta["verbatim_hits"] = len(hits)
        meta["verifier_notes"] = len(verifier_notes)
        return lines, meta

    def stats(self) -> dict[str, Any]:
        with self._lock:
            cur = self._conn.cursor()
            total = int(cur.execute("SELECT COUNT(*) FROM turns").fetchone()[0])
            anchors = int(cur.execute("SELECT COUNT(*) FROM turns WHERE is_anchor = 1").fetchone()[0])
            sessions = int(cur.execute("SELECT COUNT(DISTINCT session_id) FROM turns").fetchone()[0])
        return {"turns": total, "human_anchors": anchors, "sessions": sessions, "db_path": str(self.db_path)}
