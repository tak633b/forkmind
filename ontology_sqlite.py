#!/usr/bin/env python3
"""ForkMind Ontology SQLite Store (`ontology_sqlite.py`).

Lightweight, zero-external-dependency (stdlib + NumPy only) bi-temporal
knowledge graph and hybrid FTS5 + char n-gram TF-IDF SVD retrieval engine.

Features:
  - SQLite WAL mode with `threading.RLock()` thread safety
  - 17-class ontology hierarchy + 20 typed relations (inverse, symmetric, transitive, functional)
  - Bi-temporal facts (`valid_from`, `valid_to`, `recorded_at`) with trust hierarchy protection
  - SQLite `WITH RECURSIVE` CTE inference for inverse, symmetric, and bounded transitive closure
  - Hybrid FTS5 + pure-NumPy char 2-3 gram TF-IDF -> truncated SVD (64d) cosine search
  - MemT consolidated card ingestion and Rule/Failure mitigation analytics
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np

from memory_safety import TRUTH_RANK, normalize_truth_state, scrub_secrets

# 17-class ontology hierarchy rooted at Entity
DEFAULT_CLASSES: list[tuple[str, Optional[str], str]] = [
    ("Entity", None, "Root class for all ontology entities."),
    ("Agent", "Entity", "Autonomous actor capable of performing tasks or owning resources."),
    ("Person", "Agent", "Human individual."),
    ("Organization", "Entity", "Formal or informal group or institution."),
    ("Team", "Organization", "Collaborative sub-group within an organization."),
    ("Artifact", "Entity", "Created tangible or digital work product."),
    ("Document", "Artifact", "Written specification, note, or text artifact."),
    ("Tool", "Artifact", "Software utility, library, or instrument."),
    ("Model", "Tool", "Machine learning or inference model."),
    ("Project", "Entity", "Planned endeavor or workstream."),
    ("Event", "Entity", "Time-anchored occurrence or state transition."),
    ("Task", "Event", "Actionable unit of work."),
    ("Decision", "Event", "Recorded choice or policy resolution."),
    ("Failure", "Event", "Observed error, fault, or incident."),
    ("Concept", "Entity", "Abstract idea, topic, or knowledge item."),
    ("Rule", "Concept", "Constraint, invariant, or mitigation policy."),
    ("Preference", "Concept", "User or system preference setting."),
]

# 20 typed relations:
# (name, domain_class, range_class, inverse_of, is_transitive, is_symmetric, is_functional, description)
DEFAULT_RELATIONS: list[tuple[str, Optional[str], Optional[str], Optional[str], int, int, int, str]] = [
    ("worksOn", "Agent", "Project", "hasWorker", 0, 0, 0, "Agent contributes to or works on a project."),
    ("hasWorker", "Project", "Agent", "worksOn", 0, 0, 0, "Project has an assigned agent."),
    ("createdBy", "Artifact", "Agent", "created", 0, 0, 0, "Artifact was created by an agent."),
    ("created", "Agent", "Artifact", "createdBy", 0, 0, 0, "Agent created an artifact."),
    ("dependsOn", "Entity", "Entity", "requiredBy", 1, 0, 0, "Entity transitively depends on another entity."),
    ("requiredBy", "Entity", "Entity", "dependsOn", 1, 0, 0, "Entity is transitively required by another entity."),
    ("causedBy", "Event", "Entity", "causes", 1, 0, 0, "Event was transitively caused by an entity."),
    ("causes", "Entity", "Event", "causedBy", 1, 0, 0, "Entity transitively causes an event."),
    ("preventedBy", "Failure", "Rule", "prevents", 0, 0, 0, "Failure is mitigated or prevented by a rule."),
    ("prevents", "Rule", "Failure", "preventedBy", 0, 0, 0, "Rule mitigates or prevents a failure."),
    ("partOf", "Entity", "Entity", "hasPart", 1, 0, 0, "Entity is transitively part of another entity."),
    ("hasPart", "Entity", "Entity", "partOf", 1, 0, 0, "Entity transitively contains another entity."),
    ("uses", "Entity", "Entity", "usedBy", 0, 0, 0, "Entity uses another entity."),
    ("usedBy", "Entity", "Entity", "uses", 0, 0, 0, "Entity is used by another entity."),
    ("relatesTo", "Entity", "Entity", None, 0, 1, 0, "Symmetric general association between entities."),
    ("supersedes", "Entity", "Entity", None, 1, 0, 0, "Entity transitively replaces or supersedes an older entity."),
    ("conflictsWith", "Entity", "Entity", None, 0, 1, 0, "Symmetric conflict between entities."),
    ("hasName", "Entity", None, None, 0, 0, 1, "Functional primary name attribute."),
    ("hasStatus", "Entity", None, None, 0, 0, 1, "Functional current status or state literal."),
    ("owns", "Agent", "Entity", None, 0, 0, 0, "Agent owns or maintains an entity."),
]

_TRUST_MAP: dict[str, int] = {
    "system": 3,
    "user": 3,
    "tool": 2,
    "assistant": 1,
}


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ts_to_iso(ts: float) -> str:
    return _dt.datetime.fromtimestamp(float(ts), tz=_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slug(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_\u3040-\u30ff\u4e00-\u9fff]+", "_", (text or "").strip().lower()).strip("_")
    return s[:64] or "item"


def _char_ngrams(text: str) -> list[str]:
    norm = re.sub(r"\s+", " ", (text or "").lower().strip())
    if not norm:
        return []
    grams: list[str] = []
    n = len(norm)
    if n < 2:
        return [norm]
    for size in (2, 3):
        if n >= size:
            for i in range(n - size + 1):
                g = norm[i : i + size]
                if g.strip():
                    grams.append(g)
    return grams


def _fts_query_from_text(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]+|[\u3040-\u30ff\u4e00-\u9fff]+", query or "")
    if not tokens:
        return ""
    quoted = [f'"{tok}"' for tok in tokens[:12]]
    return " OR ".join(quoted)


class OntologySQLiteStore:
    """Thread-safe SQLite WAL bi-temporal ontology store with CTE inference & SVD search."""

    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row

        # SVD index state
        self._svd_dim: int = 64
        self._svd_dirty: bool = True
        self._svd_entity_ids: list[str] = []
        self._svd_vocab: dict[str, int] = {}
        self._svd_idf: Optional[np.ndarray] = None
        self._svd_vt: Optional[np.ndarray] = None
        self._svd_doc_vecs: Optional[np.ndarray] = None

        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS classes (
                    name TEXT PRIMARY KEY,
                    parent TEXT,
                    description TEXT
                );

                CREATE TABLE IF NOT EXISTS relations (
                    name TEXT PRIMARY KEY,
                    domain_class TEXT,
                    range_class TEXT,
                    inverse_of TEXT,
                    is_transitive INTEGER NOT NULL DEFAULT 0,
                    is_symmetric INTEGER NOT NULL DEFAULT 0,
                    is_functional INTEGER NOT NULL DEFAULT 0,
                    description TEXT
                );

                CREATE TABLE IF NOT EXISTS entities (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    class_name TEXT NOT NULL DEFAULT 'Entity',
                    summary TEXT NOT NULL DEFAULT '',
                    aliases_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS entities_fts USING fts5(
                    id UNINDEXED,
                    name,
                    class_name,
                    summary,
                    aliases
                );

                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    subject_id TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    object_id TEXT,
                    object_literal TEXT,
                    valid_from TEXT NOT NULL,
                    valid_to TEXT,
                    recorded_at TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'user',
                    trust INTEGER NOT NULL DEFAULT 3,
                    confidence REAL NOT NULL DEFAULT 1.0,
                    truth_state TEXT DEFAULT 'observed'
                );

                CREATE INDEX IF NOT EXISTS idx_facts_subj_rel_open
                    ON facts (subject_id, relation, valid_to);
                CREATE INDEX IF NOT EXISTS idx_facts_obj_rel_open
                    ON facts (object_id, relation, valid_to);
                CREATE INDEX IF NOT EXISTS idx_facts_validity
                    ON facts (valid_from, valid_to);
                CREATE INDEX IF NOT EXISTS idx_entities_class
                    ON entities (class_name);
                """
            )
            # Safe migration for existing databases created prior to truth_state column
            fact_cols = {
                str(r["name"])
                for r in cur.execute("PRAGMA table_info(facts)").fetchall()
            }
            if "truth_state" not in fact_cols:
                cur.execute("ALTER TABLE facts ADD COLUMN truth_state TEXT DEFAULT 'observed'")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_facts_truth_state ON facts (truth_state)")
            cur.executemany(
                "INSERT OR IGNORE INTO classes (name, parent, description) VALUES (?, ?, ?)",
                DEFAULT_CLASSES,
            )
            cur.executemany(
                """
                INSERT OR IGNORE INTO relations
                    (name, domain_class, range_class, inverse_of, is_transitive, is_symmetric, is_functional, description)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                DEFAULT_RELATIONS,
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def upsert_entity(
        self,
        entity_id: str,
        name: str,
        class_name: str = "Entity",
        summary: str = "",
        aliases: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        eid = str(entity_id).strip()
        if not eid:
            raise ValueError("entity_id must be non-empty")
        ename, _ = scrub_secrets(str(name or eid).strip())
        eclass = str(class_name or "Entity").strip()
        esum, _ = scrub_secrets(str(summary or "").strip())
        alias_list: list[str] = []
        seen: set[str] = set()
        for a in (aliases or []):
            s, _ = scrub_secrets(str(a).strip())
            if s and s not in seen:
                seen.add(s)
                alias_list.append(s)
        aliases_json = json.dumps(alias_list, ensure_ascii=False)
        aliases_str = " ".join(alias_list)
        now = _now_iso()

        with self._lock:
            row = self._conn.execute(
                "SELECT created_at FROM entities WHERE id = ?",
                (eid,),
            ).fetchone()
            created_at = row["created_at"] if row else now
            self._conn.execute(
                """
                INSERT INTO entities (id, name, class_name, summary, aliases_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    class_name = excluded.class_name,
                    summary = excluded.summary,
                    aliases_json = excluded.aliases_json,
                    updated_at = excluded.updated_at
                """,
                (eid, ename, eclass, esum, aliases_json, created_at, now),
            )
            self._conn.execute("DELETE FROM entities_fts WHERE id = ?", (eid,))
            self._conn.execute(
                "INSERT INTO entities_fts (id, name, class_name, summary, aliases) VALUES (?, ?, ?, ?, ?)",
                (eid, ename, eclass, esum, aliases_str),
            )
            self._conn.commit()
            self._svd_dirty = True

        return {
            "id": eid,
            "name": ename,
            "class_name": eclass,
            "summary": esum,
            "aliases": alias_list,
            "status": "updated" if row else "inserted",
        }

    def assert_fact(
        self,
        subject_id: str,
        relation: str,
        object_id: Optional[str] = None,
        object_literal: Optional[str] = None,
        valid_from: Optional[str] = None,
        recorded_at: Optional[str] = None,
        source: str = "user",
        trust: int = 3,
        confidence: float = 1.0,
        supersede: Optional[bool] = None,
        truth_state: str = "observed",
    ) -> dict[str, Any]:
        subj = str(subject_id).strip()
        rel = str(relation).strip()
        obj_id = str(object_id).strip() if object_id is not None else None
        obj_lit = str(object_literal) if object_literal is not None else None
        if obj_lit is not None:
            obj_lit, _ = scrub_secrets(obj_lit)
        if not subj or not rel:
            raise ValueError("subject_id and relation must be non-empty")
        if obj_id is None and obj_lit is None:
            raise ValueError("Either object_id or object_literal must be provided")

        vf = str(valid_from or _now_iso())
        rec = str(recorded_at or _now_iso())
        src = str(source or "user")
        tr = int(trust)
        conf = max(0.0, min(1.0, float(confidence)))
        t_state = normalize_truth_state(truth_state)

        with self._lock:
            rel_row = self._conn.execute(
                "SELECT is_functional FROM relations WHERE name = ?",
                (rel,),
            ).fetchone()
            is_functional = bool(rel_row["is_functional"]) if rel_row else False
            should_supersede = is_functional if supersede is None else bool(supersede)

            open_rows = self._conn.execute(
                """
                SELECT id, object_id, object_literal, trust, valid_from,
                       COALESCE(truth_state, 'observed') AS truth_state
                FROM facts
                WHERE subject_id = ? AND relation = ? AND valid_to IS NULL
                """,
                (subj, rel),
            ).fetchall()

            different_open = [
                r for r in open_rows if (r["object_id"] != obj_id or r["object_literal"] != obj_lit)
            ]
            same_open = [
                r for r in open_rows if (r["object_id"] == obj_id and r["object_literal"] == obj_lit)
            ]

            if same_open and not different_open:
                existing = same_open[0]
                if tr < int(existing["trust"]):
                    return {
                        "status": "blocked_by_trust_hierarchy",
                        "subject_id": subj,
                        "relation": rel,
                        "existing_trust": int(existing["trust"]),
                        "attempted_trust": tr,
                    }
                existing_ts = normalize_truth_state(existing["truth_state"])
                if existing_ts == "verified" and t_state == "hypothesis":
                    return {
                        "status": "blocked_by_truth_state",
                        "subject_id": subj,
                        "relation": rel,
                        "existing_truth_state": existing_ts,
                        "attempted_truth_state": t_state,
                    }
                self._conn.execute(
                    """
                    UPDATE facts
                    SET recorded_at = ?, source = ?, trust = ?, confidence = ?, truth_state = ?
                    WHERE id = ?
                    """,
                    (rec, src, tr, conf, t_state, existing["id"]),
                )
                self._conn.commit()
                self._svd_dirty = True
                return {
                    "status": "unchanged",
                    "fact_id": int(existing["id"]),
                    "superseded": 0,
                    "truth_state": t_state,
                }

            closed_ids: list[int] = []
            if should_supersede and different_open:
                max_existing_trust = max(int(r["trust"]) for r in different_open)
                if tr < max_existing_trust:
                    return {
                        "status": "blocked_by_trust_hierarchy",
                        "subject_id": subj,
                        "relation": rel,
                        "existing_trust": max_existing_trust,
                        "attempted_trust": tr,
                    }
                if t_state == "hypothesis" and any(
                    normalize_truth_state(r["truth_state"]) == "verified" for r in different_open
                ):
                    return {
                        "status": "blocked_by_truth_state",
                        "subject_id": subj,
                        "relation": rel,
                        "existing_truth_state": "verified",
                        "attempted_truth_state": t_state,
                    }
                for r in different_open:
                    self._conn.execute(
                        "UPDATE facts SET valid_to = ?, truth_state = 'obsolete' WHERE id = ?",
                        (vf, r["id"]),
                    )
                    closed_ids.append(int(r["id"]))

            cur = self._conn.execute(
                """
                INSERT INTO facts
                    (subject_id, relation, object_id, object_literal, valid_from, valid_to, recorded_at, source, trust, confidence, truth_state)
                VALUES (?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?)
                """,
                (subj, rel, obj_id, obj_lit, vf, rec, src, tr, conf, t_state),
            )
            self._conn.commit()
            self._svd_dirty = True
            return {
                "status": "asserted",
                "fact_id": int(cur.lastrowid),
                "superseded": len(closed_ids),
                "closed_fact_ids": closed_ids,
                "truth_state": t_state,
            }

    def query_facts(
        self,
        subject_id: Optional[str] = None,
        relation: Optional[str] = None,
        object_id: Optional[str] = None,
        as_of: Optional[str] = None,
        include_inferred: bool = True,
        max_hops: int = 3,
    ) -> list[dict[str, Any]]:
        hops_limit = max(1, int(max_hops))
        params: list[Any] = []
        if as_of is None:
            temporal_cond = "f.valid_to IS NULL"
        else:
            temporal_cond = "f.valid_from <= ? AND (f.valid_to IS NULL OR f.valid_to > ?)"
            params.extend([str(as_of), str(as_of)])

        outer_filters: list[str] = []
        outer_params: list[Any] = []
        if subject_id is not None:
            outer_filters.append("subject_id = ?")
            outer_params.append(str(subject_id))
        if relation is not None:
            outer_filters.append("relation = ?")
            outer_params.append(str(relation))
        if object_id is not None:
            outer_filters.append("object_id = ?")
            outer_params.append(str(object_id))
        where_outer = ("WHERE " + " AND ".join(outer_filters)) if outer_filters else ""

        if not include_inferred:
            sql = f"""
            SELECT id AS fact_id, subject_id, relation, object_id, object_literal,
                   valid_from, valid_to, recorded_at, source, trust, confidence,
                   COALESCE(truth_state, 'observed') AS truth_state,
                   1 AS hop, 0 AS inferred, 'direct' AS derivation
            FROM facts f
            WHERE {temporal_cond}
            """
            if outer_filters:
                sql = f"SELECT * FROM ({sql}) {where_outer}"
            sql += " ORDER BY fact_id ASC"
            with self._lock:
                rows = self._conn.execute(sql, params + outer_params).fetchall()
            return [self._row_to_fact(r) for r in rows]

        sql = f"""
        WITH RECURSIVE
        active_facts AS (
            SELECT f.id, f.subject_id, f.relation, f.object_id, f.object_literal,
                   f.valid_from, f.valid_to, f.recorded_at, f.source, f.trust, f.confidence,
                   COALESCE(f.truth_state, 'observed') AS truth_state
            FROM facts f
            WHERE {temporal_cond}
        ),
        base_edges AS (
            SELECT af.id AS fact_id, af.subject_id, af.relation, af.object_id, af.object_literal,
                   af.valid_from, af.valid_to, af.recorded_at, af.source, af.trust, af.confidence,
                   af.truth_state,
                   1 AS hop, 0 AS inferred, 'direct' AS derivation,
                   '|' || af.subject_id || '|' || COALESCE(af.object_id, '') || '|' AS path
            FROM active_facts af
            UNION ALL
            SELECT af.id AS fact_id, af.object_id AS subject_id, r.inverse_of AS relation,
                   af.subject_id AS object_id, NULL AS object_literal,
                   af.valid_from, af.valid_to, af.recorded_at, af.source, af.trust,
                   af.confidence, af.truth_state,
                   1 AS hop, 1 AS inferred, 'inverse' AS derivation,
                   '|' || af.object_id || '|' || af.subject_id || '|' AS path
            FROM active_facts af
            JOIN relations r ON af.relation = r.name
            WHERE r.inverse_of IS NOT NULL AND af.object_id IS NOT NULL
            UNION ALL
            SELECT af.id AS fact_id, af.object_id AS subject_id, af.relation AS relation,
                   af.subject_id AS object_id, NULL AS object_literal,
                   af.valid_from, af.valid_to, af.recorded_at, af.source, af.trust,
                   af.confidence, af.truth_state,
                   1 AS hop, 1 AS inferred, 'symmetric' AS derivation,
                   '|' || af.object_id || '|' || af.subject_id || '|' AS path
            FROM active_facts af
            JOIN relations r ON af.relation = r.name
            WHERE r.is_symmetric = 1 AND af.object_id IS NOT NULL
        ),
        reach(fact_id, subject_id, relation, object_id, object_literal,
              valid_from, valid_to, recorded_at, source, trust,
              confidence, truth_state, hop, inferred, derivation, path) AS (
            SELECT fact_id, subject_id, relation, object_id, object_literal,
                   valid_from, valid_to, recorded_at, source, trust,
                   confidence, truth_state, hop, inferred, derivation, path
            FROM base_edges
            UNION ALL
            SELECT rc.fact_id, rc.subject_id, rc.relation, be.object_id, NULL AS object_literal,
                   rc.valid_from, rc.valid_to, rc.recorded_at, rc.source,
                   MIN(rc.trust, be.trust) AS trust,
                   MIN(rc.confidence, be.confidence) * 0.85 AS confidence,
                   CASE
                       WHEN (CASE rc.truth_state WHEN 'verified' THEN 5 WHEN 'observed' THEN 4 WHEN 'hypothesis' THEN 3 WHEN 'disputed' THEN 2 WHEN 'obsolete' THEN 1 ELSE 0 END)
                         <= (CASE be.truth_state WHEN 'verified' THEN 5 WHEN 'observed' THEN 4 WHEN 'hypothesis' THEN 3 WHEN 'disputed' THEN 2 WHEN 'obsolete' THEN 1 ELSE 0 END)
                       THEN rc.truth_state
                       ELSE be.truth_state
                   END AS truth_state,
                   rc.hop + 1 AS hop,
                   1 AS inferred,
                   'transitive' AS derivation,
                   rc.path || be.object_id || '|' AS path
            FROM reach rc
            JOIN relations r ON rc.relation = r.name
            JOIN base_edges be ON rc.relation = be.relation AND rc.object_id = be.subject_id
            WHERE r.is_transitive = 1
              AND rc.hop < ?
              AND rc.object_id IS NOT NULL
              AND be.object_id IS NOT NULL
              AND be.hop = 1
              AND instr(rc.path, '|' || be.object_id || '|') = 0
        ),
        dedup AS (
            SELECT fact_id, subject_id, relation, object_id, object_literal,
                   valid_from, valid_to, recorded_at, source, trust,
                   confidence, truth_state, hop, inferred, derivation,
                   ROW_NUMBER() OVER (
                       PARTITION BY subject_id, relation, COALESCE(object_id, ''), COALESCE(object_literal, '')
                       ORDER BY inferred ASC, hop ASC, confidence DESC, fact_id ASC
                   ) AS rn
            FROM reach
            {where_outer}
        )
        SELECT fact_id, subject_id, relation, object_id, object_literal,
               valid_from, valid_to, recorded_at, source, trust,
               confidence, truth_state, hop, inferred, derivation
        FROM dedup
        WHERE rn = 1
        ORDER BY inferred ASC, hop ASC, subject_id ASC, relation ASC, fact_id ASC
        """
        full_params = params + [hops_limit] + outer_params
        with self._lock:
            rows = self._conn.execute(sql, full_params).fetchall()
        return [self._row_to_fact(r) for r in rows]

    @staticmethod
    def _row_to_fact(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(r["fact_id"]),
            "subject_id": r["subject_id"],
            "relation": r["relation"],
            "object_id": r["object_id"],
            "object_literal": r["object_literal"],
            "valid_from": r["valid_from"],
            "valid_to": r["valid_to"],
            "recorded_at": r["recorded_at"],
            "source": r["source"],
            "trust": int(r["trust"]),
            "confidence": round(float(r["confidence"]), 6),
            "truth_state": normalize_truth_state(r["truth_state"]),
            "hop": int(r["hop"]),
            "inferred": bool(r["inferred"]),
            "derivation": r["derivation"],
        }

    def class_ancestors(self, class_name: str) -> list[str]:
        sql = """
        WITH RECURSIVE anc(name, parent, depth, path) AS (
            SELECT name, parent, 0, '|' || name || '|'
            FROM classes
            WHERE name = ?
            UNION ALL
            SELECT c.name, c.parent, anc.depth + 1, anc.path || c.name || '|'
            FROM classes c
            JOIN anc ON c.name = anc.parent
            WHERE anc.depth < 32
              AND instr(anc.path, '|' || c.name || '|') = 0
        )
        SELECT name FROM anc ORDER BY depth ASC
        """
        with self._lock:
            rows = self._conn.execute(sql, (str(class_name),)).fetchall()
        return [str(r["name"]) for r in rows]

    def _entity_corpus(self) -> tuple[list[str], list[str]]:
        with self._lock:
            ent_rows = self._conn.execute(
                "SELECT id, name, class_name, summary, aliases_json FROM entities ORDER BY id ASC"
            ).fetchall()
            fact_rows = self._conn.execute(
                """
                SELECT subject_id, relation, object_id, object_literal
                FROM facts
                WHERE valid_to IS NULL
                """
            ).fetchall()

        fact_texts: dict[str, list[str]] = {}
        for fr in fact_rows:
            sid = fr["subject_id"]
            val = fr["object_literal"] if fr["object_literal"] is not None else (fr["object_id"] or "")
            fact_texts.setdefault(sid, []).append(f"{fr['relation']} {val}")

        ids: list[str] = []
        docs: list[str] = []
        for er in ent_rows:
            eid = str(er["id"])
            try:
                aliases = json.loads(er["aliases_json"] or "[]")
            except Exception:
                aliases = []
            parts = [
                str(er["name"]),
                str(er["class_name"]),
                str(er["summary"]),
                " ".join(str(a) for a in aliases),
                " ".join(fact_texts.get(eid, [])),
            ]
            ids.append(eid)
            docs.append(" ".join(p for p in parts if p).strip())
        return ids, docs

    def rebuild_svd_index(self, dim: int = 64) -> dict[str, Any]:
        target_dim = max(1, int(dim))
        with self._lock:
            ids, docs = self._entity_corpus()
            n_docs = len(ids)
            if n_docs == 0:
                self._svd_dim = target_dim
                self._svd_entity_ids = []
                self._svd_vocab = {}
                self._svd_idf = None
                self._svd_vt = None
                self._svd_doc_vecs = None
                self._svd_dirty = False
                return {"entities": 0, "vocab": 0, "dims": 0}

            doc_grams: list[dict[str, int]] = []
            df: dict[str, int] = {}
            for doc in docs:
                counts: dict[str, int] = {}
                for g in _char_ngrams(doc):
                    counts[g] = counts.get(g, 0) + 1
                doc_grams.append(counts)
                for g in counts:
                    df[g] = df.get(g, 0) + 1

            if not df:
                self._svd_dim = target_dim
                self._svd_entity_ids = ids
                self._svd_vocab = {}
                self._svd_idf = None
                self._svd_vt = None
                self._svd_doc_vecs = None
                self._svd_dirty = False
                return {"entities": n_docs, "vocab": 0, "dims": 0}

            # Cap vocab at 8192 most informative grams if very large
            sorted_terms = sorted(df.items(), key=lambda kv: (-kv[1], kv[0]))[:8192]
            vocab = {term: idx for idx, (term, _) in enumerate(sorted_terms)}
            n_vocab = len(vocab)

            idf = np.zeros(n_vocab, dtype=np.float64)
            for term, idx in vocab.items():
                idf[idx] = math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0

            tfidf = np.zeros((n_docs, n_vocab), dtype=np.float64)
            for r_idx, counts in enumerate(doc_grams):
                for term, cnt in counts.items():
                    c_idx = vocab.get(term)
                    if c_idx is not None:
                        tfidf[r_idx, c_idx] = (1.0 + math.log(cnt)) * idf[c_idx]

            norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            tfidf_norm = tfidf / norms

            k = min(target_dim, n_docs, n_vocab)
            _, _, vt = np.linalg.svd(tfidf_norm, full_matrices=False)
            vt_k = vt[:k, :]

            doc_vecs = tfidf_norm @ vt_k.T
            d_norms = np.linalg.norm(doc_vecs, axis=1, keepdims=True)
            d_norms = np.where(d_norms > 1e-12, d_norms, 1.0)
            doc_vecs_norm = doc_vecs / d_norms

            self._svd_dim = target_dim
            self._svd_entity_ids = ids
            self._svd_vocab = vocab
            self._svd_idf = idf
            self._svd_vt = vt_k
            self._svd_doc_vecs = doc_vecs_norm
            self._svd_dirty = False
            return {"entities": n_docs, "vocab": n_vocab, "dims": int(k)}

    def _svd_query_scores(self, query: str) -> dict[str, float]:
        if self._svd_dirty:
            self.rebuild_svd_index(dim=self._svd_dim)
        if not self._svd_entity_ids or self._svd_doc_vecs is None or self._svd_vt is None or self._svd_idf is None:
            return {}
        counts: dict[str, int] = {}
        for g in _char_ngrams(query):
            counts[g] = counts.get(g, 0) + 1
        if not counts:
            return {}
        q_vec = np.zeros(len(self._svd_vocab), dtype=np.float64)
        for term, cnt in counts.items():
            idx = self._svd_vocab.get(term)
            if idx is not None:
                q_vec[idx] = (1.0 + math.log(cnt)) * self._svd_idf[idx]
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm <= 1e-12:
            return {}
        q_vec /= q_norm
        q_svd = q_vec @ self._svd_vt.T
        q_svd_norm = float(np.linalg.norm(q_svd))
        if q_svd_norm <= 1e-12:
            return {}
        q_svd /= q_svd_norm
        sims = self._svd_doc_vecs @ q_svd
        return {
            eid: max(0.0, float(sims[i]))
            for i, eid in enumerate(self._svd_entity_ids)
        }

    def search(
        self,
        query: str,
        top_k: int = 5,
        as_of: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        k = max(1, int(top_k))
        q_str = (query or "").strip()
        if not q_str:
            return []

        with self._lock:
            fts_scores: dict[str, float] = {}
            fts_q = _fts_query_from_text(q_str)
            if fts_q:
                try:
                    rows = self._conn.execute(
                        "SELECT id, bm25(entities_fts) AS rank FROM entities_fts WHERE entities_fts MATCH ? LIMIT ?",
                        (fts_q, max(k * 4, 20)),
                    ).fetchall()
                    for r in rows:
                        raw = max(0.0, -float(r["rank"]))
                        fts_scores[str(r["id"])] = raw / (1.0 + raw) if raw > 0 else 0.5
                except sqlite3.OperationalError:
                    fts_scores = {}

            svd_scores = self._svd_query_scores(q_str)
            cand_ids = set(fts_scores.keys()) | set(svd_scores.keys())
            if not cand_ids:
                return []

            scored: list[tuple[float, str, float, float]] = []
            for eid in cand_ids:
                fs = fts_scores.get(eid, 0.0)
                ss = svd_scores.get(eid, 0.0)
                comb = 0.4 * fs + 0.6 * ss
                if comb > 1e-6:
                    scored.append((comb, eid, fs, ss))

            scored.sort(key=lambda x: (-x[0], x[1]))
            top_items = scored[:k]
            if not top_items:
                return []

            placeholders = ",".join("?" for _ in top_items)
            ent_rows = self._conn.execute(
                f"SELECT id, name, class_name, summary, aliases_json FROM entities WHERE id IN ({placeholders})",
                [item[1] for item in top_items],
            ).fetchall()
            ent_map = {str(r["id"]): r for r in ent_rows}

            results: list[dict[str, Any]] = []
            for comb, eid, fs, ss in top_items:
                er = ent_map.get(eid)
                if er is None:
                    continue
                try:
                    aliases = json.loads(er["aliases_json"] or "[]")
                except Exception:
                    aliases = []
                facts = self.query_facts(subject_id=eid, as_of=as_of, include_inferred=True)
                results.append(
                    {
                        "id": eid,
                        "name": str(er["name"]),
                        "class_name": str(er["class_name"]),
                        "summary": str(er["summary"]),
                        "aliases": aliases,
                        "score": round(comb, 4),
                        "fts_score": round(fs, 4),
                        "svd_score": round(ss, 4),
                        "facts": facts,
                    }
                )
            return results

    def render_hot_index(self, max_lines: int = 50) -> str:
        limit = max(1, int(max_lines))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, name, class_name, summary
                FROM entities
                ORDER BY updated_at DESC, id ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        lines: list[str] = []
        for r in rows:
            summary_1line = re.sub(r"\s+", " ", str(r["summary"] or "")).strip()
            if len(summary_1line) > 100:
                summary_1line = summary_1line[:97] + "..."
            suffix = f": {summary_1line}" if summary_1line else ""
            lines.append(f"- [{r['class_name']}] {r['name']} ({r['id']}){suffix}")
        return "\n".join(lines)

    def render_stable_prefix(self, max_lines: int = 40) -> str:
        """Render ONLY verified (or pinned) Rule and Preference facts/entities sorted by ID.

        Designed for KV-cache prefix stability (HOUSHO pattern): dynamic writes to
        Project, Task, Failure, or hypothesis facts change 0 bytes of this output.
        """
        limit = max(1, int(max_lines))
        with self._lock:
            ent_rows = self._conn.execute(
                """
                WITH RECURSIVE stable_classes(name) AS (
                    SELECT 'Rule'
                    UNION ALL
                    SELECT 'Preference'
                    UNION ALL
                    SELECT c.name FROM classes c JOIN stable_classes sc ON c.parent = sc.name
                )
                SELECT id, name, class_name, summary, aliases_json
                FROM entities
                WHERE class_name IN (SELECT name FROM stable_classes)
                ORDER BY id ASC
                """
            ).fetchall()

            fact_rows = self._conn.execute(
                """
                SELECT id, subject_id, relation, object_id, object_literal
                FROM facts
                WHERE valid_to IS NULL AND COALESCE(truth_state, 'observed') = 'verified'
                ORDER BY subject_id ASC, id ASC
                """
            ).fetchall()

        verified_by_subj: dict[str, list[sqlite3.Row]] = {}
        for fr in fact_rows:
            verified_by_subj.setdefault(str(fr["subject_id"]), []).append(fr)

        lines: list[str] = []
        for er in ent_rows:
            if len(lines) >= limit:
                break
            eid = str(er["id"])
            ename = re.sub(r"\s+", " ", str(er["name"] or eid)).strip()
            eclass = str(er["class_name"])
            try:
                aliases = json.loads(er["aliases_json"] or "[]")
            except Exception:
                aliases = []
            is_pinned = any(str(a).strip().lower() == "pinned" for a in aliases)
            v_facts = verified_by_subj.get(eid, [])
            if v_facts:
                for fr in v_facts:
                    if len(lines) >= limit:
                        break
                    val = fr["object_literal"] if fr["object_literal"] is not None else (
                        f"[[{fr['object_id']}]]" if fr["object_id"] else ""
                    )
                    val_clean = re.sub(r"\s+", " ", str(val or "")).strip()
                    lines.append(f"- [{eclass}] [[{eid}]] {ename} ({fr['relation']}): {val_clean}")
            elif is_pinned:
                summary_1line = re.sub(r"\s+", " ", str(er["summary"] or "")).strip()
                suffix = f": {summary_1line}" if summary_1line else ""
                lines.append(f"- [{eclass}] [[{eid}]] {ename}{suffix}")

        return "\n".join(lines)

    def render_dynamic_delta(self, max_bytes: int = 2048) -> str:
        """Render compact category counts + active Project/Task/Failure/hypothesis wikilinks capped under max_bytes."""
        budget = int(max_bytes)
        if budget <= 0:
            return ""

        with self._lock:
            class_counts = self._conn.execute(
                "SELECT class_name, COUNT(*) AS cnt FROM entities GROUP BY class_name ORDER BY class_name ASC"
            ).fetchall()
            hyp_count = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM facts WHERE valid_to IS NULL AND truth_state = 'hypothesis'"
                ).fetchone()[0]
            )
            active_entities = self._conn.execute(
                """
                SELECT id, name, class_name, summary
                FROM entities
                WHERE class_name IN ('Project', 'Task', 'Failure')
                ORDER BY updated_at DESC, id ASC
                """
            ).fetchall()
            hyp_facts = self._conn.execute(
                """
                SELECT f.id, f.subject_id, f.relation, f.object_id, f.object_literal
                FROM facts f
                WHERE f.valid_to IS NULL AND f.truth_state = 'hypothesis'
                ORDER BY f.id DESC
                """
            ).fetchall()

        count_parts = [f"{r['class_name']}={int(r['cnt'])}" for r in class_counts]
        count_parts.append(f"hypotheses={hyp_count}")
        header = f"Counts: {', '.join(count_parts)}"

        candidates: list[str] = [header]
        for er in active_entities:
            summary_1line = re.sub(r"\s+", " ", str(er["summary"] or "")).strip()
            if len(summary_1line) > 80:
                summary_1line = summary_1line[:77] + "..."
            suffix = f": {summary_1line}" if summary_1line else ""
            candidates.append(f"- [{er['class_name']}] [[{er['id']}]] {er['name']}{suffix}")

        for hf in hyp_facts:
            target = (
                re.sub(r"\s+", " ", str(hf["object_literal"])).strip()
                if hf["object_literal"] is not None
                else f"[[{hf['object_id']}]]"
            )
            if len(target) > 80:
                target = target[:77] + "..."
            candidates.append(f"- [hypothesis] [[{hf['subject_id']}]] {hf['relation']} {target}")

        selected: list[str] = []
        for line in candidates:
            trial = "\n".join(selected + [line])
            if len(trial.encode("utf-8")) <= budget:
                selected.append(line)
            else:
                if not selected:
                    raw = line.encode("utf-8")[:budget]
                    return raw.decode("utf-8", errors="ignore")
                break
        return "\n".join(selected)

    def rule_failure_stats(self) -> dict[str, int]:
        sql = """
        WITH RECURSIVE
        failure_classes(name) AS (
            SELECT 'Failure'
            UNION ALL
            SELECT c.name FROM classes c JOIN failure_classes fc ON c.parent = fc.name
        ),
        rule_classes(name) AS (
            SELECT 'Rule'
            UNION ALL
            SELECT c.name FROM classes c JOIN rule_classes rc ON c.parent = rc.name
        ),
        failure_entities AS (
            SELECT id FROM entities WHERE class_name IN (SELECT name FROM failure_classes)
        ),
        rule_entities AS (
            SELECT id FROM entities WHERE class_name IN (SELECT name FROM rule_classes)
        ),
        prevented AS (
            SELECT DISTINCT fe.id AS failure_id
            FROM failure_entities fe
            JOIN facts f ON f.valid_to IS NULL
             AND (
                 (f.subject_id = fe.id AND f.relation = 'preventedBy' AND f.object_id IN (SELECT id FROM rule_entities))
                 OR
                 (f.object_id = fe.id AND f.relation = 'prevents' AND f.subject_id IN (SELECT id FROM rule_entities))
             )
        )
        SELECT
            (SELECT COUNT(*) FROM failure_entities) AS total_failures,
            (SELECT COUNT(*) FROM prevented) AS prevented_failures,
            (SELECT COUNT(*) FROM rule_entities) AS total_rules
        """
        with self._lock:
            row = self._conn.execute(sql).fetchone()
        total_f = int(row["total_failures"])
        prev_f = int(row["prevented_failures"])
        return {
            "total_failures": total_f,
            "prevented_failures": prev_f,
            "unmitigated_failures": max(0, total_f - prev_f),
            "total_rules": int(row["total_rules"]),
        }

    def ingest_memt_cards(
        self,
        cards: list[dict[str, Any]],
        recorded_at: Optional[str] = None,
    ) -> dict[str, Any]:
        rec_ts = recorded_at or _now_iso()
        ingested = 0
        superseded = 0
        blocked = 0
        with self._lock:
            for card in cards or []:
                if not isinstance(card, dict):
                    continue
                topic = str(card.get("topic") or "memory").strip()
                fact_text = str(card.get("fact") or "").strip()
                if not fact_text:
                    continue
                role = str(card.get("role") or "user").strip().lower()
                trust = int(card.get("trust", _TRUST_MAP.get(role, 1)))
                vf = recorded_at or (_ts_to_iso(card["updated_ts"]) if card.get("updated_ts") else rec_ts)

                entity_id = f"memt:{_slug(topic)}"
                low = f"{topic} {fact_text}".lower()
                if any(k in low for k in ("rule", "policy", "always", "never", "must", "ルール", "禁止", "必須")):
                    cls = "Rule"
                elif any(k in low for k in ("prefer", "preference", "style", "好み", "設定")):
                    cls = "Preference"
                else:
                    cls = "Concept"

                self.upsert_entity(
                    entity_id=entity_id,
                    name=topic,
                    class_name=cls,
                    summary=fact_text,
                    aliases=[topic],
                )
                res = self.assert_fact(
                    subject_id=entity_id,
                    relation="hasStatus",
                    object_literal=fact_text,
                    valid_from=vf,
                    recorded_at=rec_ts,
                    source=f"memt:{role}",
                    trust=trust,
                    confidence=1.0,
                    supersede=True,
                )
                if res.get("status") == "blocked_by_trust_hierarchy":
                    blocked += 1
                else:
                    ingested += 1
                    superseded += int(res.get("superseded", 0))

            svd_info = self.rebuild_svd_index(dim=self._svd_dim)

        return {
            "status": "ok",
            "ingested": ingested,
            "superseded": superseded,
            "blocked": blocked,
            "svd": svd_info,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            n_classes = int(self._conn.execute("SELECT COUNT(*) FROM classes").fetchone()[0])
            n_relations = int(self._conn.execute("SELECT COUNT(*) FROM relations").fetchone()[0])
            n_entities = int(self._conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0])
            n_active = int(self._conn.execute("SELECT COUNT(*) FROM facts WHERE valid_to IS NULL").fetchone()[0])
            n_hist = int(self._conn.execute("SELECT COUNT(*) FROM facts WHERE valid_to IS NOT NULL").fetchone()[0])
            inferred_all = self.query_facts(include_inferred=True)
            n_inferred = sum(1 for f in inferred_all if f["inferred"])
            rf_stats = self.rule_failure_stats()
            svd_dims = int(self._svd_vt.shape[0]) if self._svd_vt is not None else 0
            svd_vocab = len(self._svd_vocab)
        return {
            "classes": n_classes,
            "relations": n_relations,
            "entities": n_entities,
            "active_facts": n_active,
            "historical_facts": n_hist,
            "total_facts": n_active + n_hist,
            "inferred_facts": n_inferred,
            "svd_dims": svd_dims,
            "svd_vocab_size": svd_vocab,
            "rule_failure_stats": rf_stats,
        }
