#!/usr/bin/env python3
"""ForkMind Phase 2 — Preemptible 7-State Autonomous SleepController (`sleep_controller.py`).

Implements a 7-state cognitive lifecycle:
  ACTIVE -> IDLE -> REFLECTING -> RUMINATING -> MEDITATING -> DREAMING -> VALIDATING

Key properties:
  - Sub-5ms user-request preemption via `threading.Event` (`_preempt_event`)
  - Anti-self-ingestion: all background-generated notes/facts/skills are tagged `origin="background"`
    and skipped by `ruminate()` and `MemTSleepManager.run_sleep()`
  - Persistent state (`sleep_state.json`) tracking `ruminate_cursor`, `daily_tokens_used`,
    `daily_date`, and per-phase `runs` counters
  - Stdlib-only + local ForkMind modules (`memory_safety`, `memory_sleep`, `ontology_sqlite`,
    `brain_vault`, `skill_store`)
"""
from __future__ import annotations

import datetime as _dt
import json
import re
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional

from memory_safety import is_background_origin, normalize_truth_state, scrub_secrets
from skill_store import check_skill_safety

if TYPE_CHECKING:
    from brain_vault import BrainVault
    from memory_sleep import MemTSleepManager
    from ontology_sqlite import OntologySQLiteStore
    from skill_store import SkillStore

SLEEP_STATES: tuple[str, ...] = (
    "ACTIVE",
    "IDLE",
    "REFLECTING",
    "RUMINATING",
    "MEDITATING",
    "DREAMING",
    "VALIDATING",
)

DEFAULT_IDLE_THRESHOLDS: dict[str, float] = {
    "reflect": 60.0,
    "ruminate": 180.0,
    "meditate": 600.0,
    "dream": 1800.0,
    "validate": 3600.0,
}

_PHASE_ORDER: tuple[tuple[str, str], ...] = (
    ("reflect", "REFLECTING"),
    ("ruminate", "RUMINATING"),
    ("meditate", "MEDITATING"),
    ("dream", "DREAMING"),
    ("validate", "VALIDATING"),
)

_PREF_RULE_RE = re.compile(
    r"(?:\b(?:prefer|always|avoid|must|never|should\s+not|don't|correct|instead\s+of)\b"
    r"|原則|必ず|禁止|優先|常に|避ける|修正|訂正)",
    re.IGNORECASE,
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "this",
        "that",
        "with",
        "from",
        "have",
        "will",
        "would",
        "could",
        "should",
        "there",
        "their",
        "about",
        "which",
        "when",
        "where",
        "what",
        "they",
        "them",
        "then",
        "than",
        "into",
        "only",
        "also",
        "some",
        "more",
        "very",
        "just",
        "like",
        "user",
        "assistant",
        "system",
    }
)


def _today_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d")


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slug(text: str) -> str:
    s = re.sub(
        r"[^a-zA-Z0-9_\-\u3040-\u30ff\u4e00-\u9fff]+",
        "_",
        (text or "").strip().lower(),
    ).strip("._-")
    return s[:64] or "item"


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text) // 4)


def _extract_keywords(text: str) -> list[str]:
    low = (text or "").lower()
    words = [w for w in re.findall(r"[a-z0-9_]{4,}", low) if w not in _STOPWORDS]
    cjk = re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]{2,}", low)
    return words + cjk


class SleepController:
    """Preemptible 7-state autonomous cognitive lifecycle controller."""

    def __init__(
        self,
        memory: MemTSleepManager,
        ontology: OntologySQLiteStore,
        vault: BrainVault,
        skills: SkillStore,
        state_path: Optional[str | Path] = None,
        idle_thresholds: Optional[dict[str, float]] = None,
        daily_token_budget: int = 50000,
    ) -> None:
        self.memory = memory
        self.ontology = ontology
        self.vault = vault
        self.skills = skills
        self.state_path: Optional[Path] = Path(state_path) if state_path is not None else None

        thresholds = dict(DEFAULT_IDLE_THRESHOLDS)
        if idle_thresholds:
            for k, v in idle_thresholds.items():
                if k in thresholds:
                    thresholds[k] = max(0.0, float(v))
        self.idle_thresholds: dict[str, float] = thresholds
        self.daily_token_budget: int = max(0, int(daily_token_budget))

        # Preemption & concurrency primitives
        self._preempt_event = threading.Event()
        self._stop_event = threading.Event()
        self._phase_exited = threading.Event()
        self._phase_exited.set()
        self._ctrl_lock = threading.Lock()
        self._phase_lock = threading.Lock()
        self._persist_lock = threading.Lock()

        self._active_users: int = 0
        self._in_phase: bool = False
        self.state: str = "IDLE"
        self.last_user_activity_ts: float = time.time()
        self.last_preempt_ms: float = 0.0

        # Persistent cognitive state
        self.ruminate_cursor: int = 0
        self.daily_tokens_used: int = 0
        self.daily_date: str = _today_utc()
        self.runs: dict[str, int] = {
            "reflect": 0,
            "ruminate": 0,
            "meditate": 0,
            "dream": 0,
            "validate": 0,
        }
        self._tag_counts: dict[str, int] = {}
        self._keyword_counts: dict[str, int] = {}
        self._last_phase_run_ts: dict[str, float] = {name: 0.0 for name, _ in _PHASE_ORDER}

        self._bg_thread: Optional[threading.Thread] = None
        self._load_state()

    # ------------------------------------------------------------------
    # State Persistence & Daily Budget
    # ------------------------------------------------------------------

    def _load_state(self) -> None:
        if self.state_path is None or not self.state_path.is_file():
            return
        with self._persist_lock:
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    return
                self.ruminate_cursor = max(0, int(data.get("ruminate_cursor", 0)))
                self.daily_tokens_used = max(0, int(data.get("daily_tokens_used", 0)))
                self.daily_date = str(data.get("daily_date") or _today_utc())
                loaded_runs = data.get("runs")
                if isinstance(loaded_runs, dict):
                    for k in self.runs:
                        if k in loaded_runs:
                            self.runs[k] = max(0, int(loaded_runs[k]))
                loaded_tags = data.get("tag_counts")
                if isinstance(loaded_tags, dict):
                    self._tag_counts = {str(k): int(v) for k, v in loaded_tags.items()}
                self._rollover_daily_budget_unlocked()
            except Exception:
                pass

    def _save_state(self) -> None:
        if self.state_path is None:
            return
        with self._persist_lock:
            self._rollover_daily_budget_unlocked()
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "ruminate_cursor": self.ruminate_cursor,
                "daily_tokens_used": self.daily_tokens_used,
                "daily_date": self.daily_date,
                "runs": dict(self.runs),
                "tag_counts": dict(self._tag_counts),
                "updated_at": _now_iso(),
            }
            tmp_path = self.state_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp_path.replace(self.state_path)

    def _rollover_daily_budget_unlocked(self) -> None:
        today = _today_utc()
        if self.daily_date != today:
            self.daily_date = today
            self.daily_tokens_used = 0

    def _has_budget(self) -> bool:
        with self._persist_lock:
            self._rollover_daily_budget_unlocked()
            if self.daily_token_budget <= 0:
                return True
            return self.daily_tokens_used < self.daily_token_budget

    def _consume_tokens(self, tokens: int) -> None:
        if tokens <= 0:
            return
        with self._persist_lock:
            self._rollover_daily_budget_unlocked()
            self.daily_tokens_used += int(tokens)

    # ------------------------------------------------------------------
    # Preemption Primitives
    # ------------------------------------------------------------------

    def on_user_request_start(self) -> float:
        """Preempt any active background sleep phase immediately and mark state ACTIVE."""
        t0 = time.perf_counter()
        with self._ctrl_lock:
            self._active_users += 1
            self._preempt_event.set()
            wait_needed = self._in_phase
            self.state = "ACTIVE"
        if wait_needed:
            self._phase_exited.wait(timeout=0.05)
        latency_ms = (time.perf_counter() - t0) * 1000.0 if wait_needed else 0.0
        with self._ctrl_lock:
            self.state = "ACTIVE"
            if wait_needed:
                self.last_preempt_ms = latency_ms
        return latency_ms

    def on_user_request_end(self) -> None:
        """Record end of a user request; return to IDLE when no active requests remain."""
        with self._ctrl_lock:
            if self._active_users > 0:
                self._active_users -= 1
            self.last_user_activity_ts = time.time()
            if self._active_users == 0:
                self.state = "IDLE"

    @contextmanager
    def user_request_guard(self) -> Iterator[None]:
        """Context manager ensuring user requests preempt sleep and cleanly restore IDLE."""
        self.on_user_request_start()
        try:
            yield
        finally:
            self.on_user_request_end()

    def wake(self) -> dict[str, Any]:
        """Immediately interrupt any running sleep phase and set state to ACTIVE."""
        t0 = time.perf_counter()
        with self._ctrl_lock:
            self._preempt_event.set()
            wait_needed = self._in_phase
            self.state = "ACTIVE"
            self.last_user_activity_ts = time.time()
        if wait_needed:
            self._phase_exited.wait(timeout=0.05)
        latency_ms = (time.perf_counter() - t0) * 1000.0 if wait_needed else 0.0
        with self._ctrl_lock:
            self.state = "ACTIVE"
            if wait_needed:
                self.last_preempt_ms = latency_ms
        return {
            "status": "awake",
            "state": self.state,
            "preempted_phase": wait_needed,
            "preempt_ms": round(latency_ms, 3),
        }

    def _begin_phase(self, phase_state: str) -> bool:
        with self._ctrl_lock:
            if self._active_users > 0:
                self.state = "ACTIVE"
                return False
            self._preempt_event.clear()
            self._phase_exited.clear()
            self._in_phase = True
            self.state = phase_state
            return True

    def _end_phase(self) -> None:
        with self._ctrl_lock:
            self._in_phase = False
            if self._active_users > 0 or self._preempt_event.is_set():
                self.state = "ACTIVE"
            else:
                self.state = "IDLE"
            self._phase_exited.set()

    def _is_preempted(self) -> bool:
        return self._preempt_event.is_set()

    # ------------------------------------------------------------------
    # 5 Cognitive Phases
    # ------------------------------------------------------------------

    def reflect(self, force: bool = False) -> dict[str, Any]:
        """Phase: REFLECTING — consolidate episodes, ingest into ontology, sync BrainVault."""
        t0 = time.perf_counter()
        with self._phase_lock:
            if not self._begin_phase("REFLECTING"):
                return {"status": "preempted", "phase": "reflect", "preempted": True}
            preempted = False
            sleep_res: dict[str, Any] = {}
            ont_res: dict[str, Any] = {}
            vault_res: dict[str, Any] = {}
            try:
                if self._is_preempted():
                    preempted = True
                else:
                    sleep_res = self.memory.run_sleep(force=force)

                if not preempted and self._is_preempted():
                    preempted = True
                elif not preempted:
                    cards = list(getattr(self.memory, "cards", []) or [])
                    if cards:
                        ont_res = self.ontology.ingest_memt_cards(cards)
                        self._consume_tokens(sum(_estimate_tokens(c.get("fact", "")) for c in cards))

                if not preempted and self._is_preempted():
                    preempted = True
                elif not preempted:
                    vault_res = self.vault.sync_from_ontology(self.ontology)

                with self._persist_lock:
                    self.runs["reflect"] += 1
                    self._last_phase_run_ts["reflect"] = time.time()
                self._save_state()
            finally:
                self._end_phase()

            return {
                "status": "preempted" if preempted else sleep_res.get("status", "ok"),
                "phase": "reflect",
                "preempted": preempted,
                "sleep": sleep_res,
                "ontology": ont_res,
                "vault": vault_res,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

    def ruminate(self) -> dict[str, Any]:
        """Phase: RUMINATING — scan new non-background episodes for patterns & write observed facts/notes."""
        t0 = time.perf_counter()
        with self._phase_lock:
            if not self._begin_phase("RUMINATING"):
                return {"status": "preempted", "phase": "ruminate", "preempted": True}

            preempted = False
            scanned = 0
            skipped_background = 0
            patterns_detected = 0
            facts_written = 0
            notes_written = 0
            pending_vault_notes: list[tuple[str, str, str, str, list[str]]] = []

            try:
                episodes = list(getattr(self.memory, "episodes", []) or [])
                if self.ruminate_cursor > len(episodes):
                    self.ruminate_cursor = len(episodes)

                cursor = self.ruminate_cursor
                n_total = len(episodes)
                seen_batch_keys: set[str] = set()

                while cursor < n_total:
                    if self._is_preempted():
                        preempted = True
                        break

                    ep = episodes[cursor]
                    cursor += 1
                    scanned += 1

                    # Anti-self-ingestion: never ruminate over background-origin outputs
                    if is_background_origin(ep.get("origin")):
                        skipped_background += 1
                        continue

                    raw_text = str(ep.get("text") or "").strip()
                    clean_text, _ = scrub_secrets(raw_text)
                    if not clean_text:
                        continue

                    self._consume_tokens(_estimate_tokens(clean_text))

                    tags = [str(t).strip() for t in (ep.get("tags") or []) if str(t).strip()]
                    repeated_tag: Optional[str] = None
                    for tag in tags:
                        t_key = tag.lower()
                        self._tag_counts[t_key] = self._tag_counts.get(t_key, 0) + 1
                        if self._tag_counts[t_key] >= 2 and repeated_tag is None:
                            repeated_tag = tag

                    repeated_kw: Optional[str] = None
                    for kw in set(_extract_keywords(clean_text)):
                        self._keyword_counts[kw] = self._keyword_counts.get(kw, 0) + 1
                        if self._keyword_counts[kw] >= 3 and repeated_kw is None:
                            repeated_kw = kw

                    has_cue = bool(_PREF_RULE_RE.search(clean_text))
                    if not (has_cue or repeated_tag or repeated_kw):
                        continue

                    patterns_detected += 1
                    topic_label = repeated_tag or repeated_kw or (tags[0] if tags else clean_text[:40])
                    slug = _slug(topic_label)
                    obs_id = f"ruminate:{slug}"

                    # Deduplicate identical ontology/vault writes within a single ruminate batch
                    if obs_id in seen_batch_keys:
                        continue
                    seen_batch_keys.add(obs_id)

                    category = "preferences" if "prefer" in clean_text.lower() or "好み" in clean_text else "knowledge"
                    cls_name = "Preference" if category == "preferences" else "Concept"
                    summary = clean_text[:280]

                    self.ontology.upsert_entity(
                        entity_id=obs_id,
                        name=str(topic_label)[:80],
                        class_name=cls_name,
                        summary=summary,
                        aliases=[t for t in tags[:4]],
                    )
                    res = self.ontology.assert_fact(
                        subject_id=obs_id,
                        relation="hasStatus",
                        object_literal=summary,
                        source="background",
                        trust=1,
                        confidence=0.8,
                        supersede=True,
                        truth_state="observed",
                    )
                    if res.get("status") in ("asserted", "unchanged"):
                        facts_written += 1

                    note_body = (
                        f"Observed pattern (`{topic_label}`) from non-background episodes.\n\n"
                        f"Observation: {summary}\n"
                    )
                    pending_vault_notes.append((category, f"ruminate_{slug}", str(topic_label)[:80], note_body, []))

                if pending_vault_notes and not self._is_preempted():
                    with self.vault._lock:
                        for cat, slug, title, body, links in pending_vault_notes:
                            if self._is_preempted():
                                preempted = True
                                break
                            self.vault._write_note_unlocked(
                                category=cat,
                                slug=slug,
                                title=title,
                                body=body,
                                truth_state="observed",
                                origin="background",
                                links=links,
                                rebuild_index=False,
                            )
                            notes_written += 1
                        self.vault._rebuild_index_and_search_cache()

                self.ruminate_cursor = cursor
                with self._persist_lock:
                    self.runs["ruminate"] += 1
                    self._last_phase_run_ts["ruminate"] = time.time()
                self._save_state()
            finally:
                self._end_phase()

            return {
                "status": "preempted" if preempted else "ok",
                "phase": "ruminate",
                "preempted": preempted,
                "scanned": scanned,
                "skipped_background": skipped_background,
                "patterns_detected": patterns_detected,
                "facts_written": facts_written,
                "notes_written": notes_written,
                "ruminate_cursor": self.ruminate_cursor,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

    def _find_unmitigated_failures(self) -> list[dict[str, str]]:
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
            SELECT id, name, summary FROM entities WHERE class_name IN (SELECT name FROM failure_classes)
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
        SELECT fe.id, fe.name, fe.summary
        FROM failure_entities fe
        WHERE fe.id NOT IN (SELECT failure_id FROM prevented)
        ORDER BY fe.id ASC
        """
        with self.ontology._lock:
            rows = self.ontology._conn.execute(sql).fetchall()
        return [
            {
                "id": str(r["id"]),
                "name": str(r["name"] or r["id"]),
                "summary": str(r["summary"] or ""),
            }
            for r in rows
        ]

    def _archive_obsolete_vault_notes(self) -> int:
        archived = 0
        with self.vault._lock:
            notes = self.vault._scan_notes()
            to_archive = [
                n
                for n in notes.values()
                if n["truth_state"] == "obsolete" and n["category"] != "archive"
            ]
            for n in to_archive:
                if self._is_preempted():
                    break
                old_path = Path(n["path"])
                self.vault._write_note_unlocked(
                    category="archive",
                    slug=f"{n['category']}_{n['slug']}",
                    title=n["title"],
                    body=n["body"],
                    truth_state="archived",
                    origin="background",
                    links=n["links"],
                    valid_from=n.get("valid_from"),
                    valid_to=_now_iso(),
                    confidence=float(n.get("confidence", 0.5)),
                    rebuild_index=False,
                )
                if old_path.exists():
                    old_path.unlink(missing_ok=True)
                archived += 1
            if archived:
                self.vault._rebuild_index_and_search_cache()
        return archived

    def meditate(self) -> dict[str, Any]:
        """Phase: MEDITATING — audit failure mitigation, propose preventive skills, archive obsolete notes."""
        t0 = time.perf_counter()
        with self._phase_lock:
            if not self._begin_phase("MEDITATING"):
                return {"status": "preempted", "phase": "meditate", "preempted": True}

            preempted = False
            rf_stats: dict[str, int] = {}
            unmitigated: list[dict[str, str]] = []
            proposed: list[dict[str, Any]] = []
            archived_obsolete = 0

            try:
                rf_stats = self.ontology.rule_failure_stats()
                unmitigated = self._find_unmitigated_failures()

                existing = self.skills.list_skills()
                existing_names = {
                    s["name"]
                    for tier in ("active", "candidates", "rejected")
                    for s in existing.get(tier, [])
                }

                for fail in unmitigated:
                    if self._is_preempted():
                        preempted = True
                        break
                    fid = fail["id"]
                    fname, _ = scrub_secrets(fail["name"])
                    fsum, _ = scrub_secrets(fail["summary"])
                    cand_name = f"prevent-{_slug(fid)}"
                    if cand_name in existing_names:
                        continue

                    body = (
                        f"Preventive guardrail for failure `{fid}` ({fname}).\n\n"
                        f"Context: {fsum or fname}\n\n"
                        "Checklist:\n"
                        "1. Validate inputs, boundaries, and prerequisites before execution.\n"
                        "2. Enforce explicit timeouts and safe fallback handling.\n"
                        "3. Verify output invariants and record structured failure telemetry.\n"
                    )
                    res = self.skills.propose(
                        name=cand_name,
                        title=f"Preventive Guard: {fname}",
                        body=body,
                        trigger=f"When handling tasks involving {fname}",
                        origin="background",
                        source_failures=[fid],
                    )
                    proposed.append(res)
                    existing_names.add(cand_name)
                    self._consume_tokens(_estimate_tokens(body))

                if not preempted and not self._is_preempted():
                    archived_obsolete = self._archive_obsolete_vault_notes()
                elif not preempted:
                    preempted = True

                with self._persist_lock:
                    self.runs["meditate"] += 1
                    self._last_phase_run_ts["meditate"] = time.time()
                self._save_state()
            finally:
                self._end_phase()

            return {
                "status": "preempted" if preempted else "ok",
                "phase": "meditate",
                "preempted": preempted,
                "rule_failure_stats": rf_stats,
                "unmitigated_failures": [f["id"] for f in unmitigated],
                "proposed_skills": proposed,
                "archived_obsolete": archived_obsolete,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

    def dream(self, max_hypotheses: int = 5) -> dict[str, Any]:
        """Phase: DREAMING — generate falsifiable 8-field hypotheses strictly in truth_state='hypothesis'."""
        t0 = time.perf_counter()
        with self._phase_lock:
            if not self._begin_phase("DREAMING"):
                return {"status": "preempted", "phase": "dream", "preempted": True}

            preempted = False
            created: list[dict[str, Any]] = []
            try:
                with self.ontology._lock:
                    targets = self.ontology._conn.execute(
                        """
                        SELECT id, name, class_name, summary
                        FROM entities
                        WHERE class_name IN ('Failure', 'Project')
                        ORDER BY CASE class_name WHEN 'Failure' THEN 0 ELSE 1 END, updated_at DESC, id ASC
                        LIMIT ?
                        """,
                        (max(1, int(max_hypotheses)),),
                    ).fetchall()

                vault_writes: list[tuple[str, str, str, list[str]]] = []
                for row in targets:
                    if self._is_preempted():
                        preempted = True
                        break

                    eid = str(row["id"])
                    ename, _ = scrub_secrets(str(row["name"] or eid))
                    eclass = str(row["class_name"])
                    esum, _ = scrub_secrets(str(row["summary"] or ename))

                    facts = self.ontology.query_facts(subject_id=eid, include_inferred=False)
                    ev_snippets = [
                        f"{f['relation']}={f['object_literal'] or f['object_id']}"
                        for f in facts[:3]
                    ]
                    evidence_str = esum + (f" ({'; '.join(ev_snippets)})" if ev_snippets else "")

                    if eclass == "Failure":
                        claim = f"Adding an explicit pre-flight invariant check prevents recurrence of {ename}."
                        prediction = f"Failure incidents linked to {eid} drop by >= 50% across subsequent test runs."
                        test_plan = f"Execute regression suite scenarios exercising {eid} before and after enabling the check."
                        falsification = f"Refuted if {eid} continues to trigger at baseline rate or new regressions appear."
                    else:
                        claim = f"Precomputing deterministic checks for {ename} improves execution stability."
                        prediction = f"Task completion variance and error rate on {eid} decrease measurably."
                        test_plan = f"Benchmark {eid} across repeated runs comparing baseline vs. guarded path."
                        falsification = f"Refuted if error rate does not improve or latency overhead exceeds 10%."

                    hyp_obj: dict[str, Any] = {
                        "claim": claim,
                        "prediction": prediction,
                        "test": test_plan,
                        "falsification_criteria": falsification,
                        "evidence": evidence_str,
                        "scope": f"{eclass}:{eid}",
                        "risk": "Low: hypothesis remains isolated until verified by regression tests.",
                        "origin": "background",
                    }

                    hyp_slug = f"hyp_{_slug(eid)}"
                    hyp_id = f"hyp:{_slug(eid)}"
                    body_lines = [
                        f"- **claim**: {hyp_obj['claim']}",
                        f"- **prediction**: {hyp_obj['prediction']}",
                        f"- **test**: {hyp_obj['test']}",
                        f"- **falsification_criteria**: {hyp_obj['falsification_criteria']}",
                        f"- **evidence**: {hyp_obj['evidence']}",
                        f"- **scope**: {hyp_obj['scope']}",
                        f"- **risk**: {hyp_obj['risk']}",
                        f"- **origin**: {hyp_obj['origin']}",
                        "",
                        "```json",
                        json.dumps(hyp_obj, ensure_ascii=False, indent=2),
                        "```",
                    ]
                    body_text = "\n".join(body_lines)
                    self._consume_tokens(_estimate_tokens(body_text))

                    self.ontology.upsert_entity(
                        entity_id=hyp_id,
                        name=f"Hypothesis: {ename}",
                        class_name="Concept",
                        summary=claim,
                        aliases=[eid, "hypothesis"],
                    )
                    self.ontology.assert_fact(
                        subject_id=hyp_id,
                        relation="relatesTo",
                        object_id=eid,
                        source="background",
                        trust=1,
                        confidence=0.6,
                        truth_state="hypothesis",
                    )
                    self.ontology.assert_fact(
                        subject_id=hyp_id,
                        relation="hasStatus",
                        object_literal=json.dumps(hyp_obj, ensure_ascii=False),
                        source="background",
                        trust=1,
                        confidence=0.6,
                        supersede=True,
                        truth_state="hypothesis",
                    )

                    vault_writes.append((hyp_slug, f"Hypothesis: {ename}", body_text, [eid]))
                    created.append({"id": hyp_id, "slug": hyp_slug, "truth_state": "hypothesis", **hyp_obj})

                if vault_writes and not self._is_preempted():
                    with self.vault._lock:
                        for hyp_slug, title, body_text, links in vault_writes:
                            if self._is_preempted():
                                preempted = True
                                break
                            self.vault._write_note_unlocked(
                                category="hypotheses",
                                slug=hyp_slug,
                                title=title,
                                body=body_text,
                                truth_state="hypothesis",
                                origin="background",
                                links=links,
                                confidence=0.6,
                                rebuild_index=False,
                            )
                        self.vault._rebuild_index_and_search_cache()

                with self._persist_lock:
                    self.runs["dream"] += 1
                    self._last_phase_run_ts["dream"] = time.time()
                self._save_state()
            finally:
                self._end_phase()

            return {
                "status": "preempted" if preempted else "ok",
                "phase": "dream",
                "preempted": preempted,
                "hypotheses_created": len(created),
                "hypotheses": created,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

    def validate(
        self,
        regression_fn: Optional[Callable[[dict[str, Any]], bool]] = None,
    ) -> dict[str, Any]:
        """Phase: VALIDATING — verify skill candidates and promote if `regression_fn` passes."""
        t0 = time.perf_counter()
        with self._phase_lock:
            if not self._begin_phase("VALIDATING"):
                return {"status": "preempted", "phase": "validate", "preempted": True}

            preempted = False
            checked = 0
            promoted: list[str] = []
            rejected: list[str] = []
            blocked: list[str] = []
            pending_regression: list[str] = []

            try:
                candidates = self.skills.list_skills().get("candidates", [])
                for cand in candidates:
                    if self._is_preempted():
                        preempted = True
                        break
                    checked += 1
                    name = str(cand.get("name") or "")
                    cand_path = Path(str(cand.get("path") or ""))
                    body_text = cand_path.read_text(encoding="utf-8") if cand_path.is_file() else ""
                    self._consume_tokens(_estimate_tokens(body_text))

                    if regression_fn is not None:
                        res = self.skills.promote(name, regression_fn=regression_fn)
                        st = res.get("status")
                        if st == "promoted":
                            promoted.append(name)
                        elif st == "blocked":
                            blocked.append(name)
                        else:
                            rejected.append(name)
                    else:
                        is_safe, _ = check_skill_safety(
                            body_text,
                            origin=str(cand.get("origin") or "user"),
                        )
                        if not is_safe:
                            rejected.append(name)
                        else:
                            pending_regression.append(name)

                with self._persist_lock:
                    self.runs["validate"] += 1
                    self._last_phase_run_ts["validate"] = time.time()
                self._save_state()
            finally:
                self._end_phase()

            return {
                "status": "preempted" if preempted else "ok",
                "phase": "validate",
                "preempted": preempted,
                "candidates_checked": checked,
                "promoted": promoted,
                "rejected": rejected,
                "blocked": blocked,
                "pending_regression": pending_regression,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

    # ------------------------------------------------------------------
    # Background Scheduler & Status
    # ------------------------------------------------------------------

    @property
    def background_running(self) -> bool:
        return self._bg_thread is not None and self._bg_thread.is_alive()

    def start_background(self, poll_interval: float = 1.0) -> dict[str, Any]:
        """Start the autonomous background idle scheduler (default OFF until called)."""
        interval = max(0.05, float(poll_interval))
        with self._ctrl_lock:
            if self.background_running:
                return {"status": "already_running", "poll_interval": interval}
            self._stop_event.clear()

            def _loop() -> None:
                while not self._stop_event.is_set():
                    self._stop_event.wait(timeout=interval)
                    if self._stop_event.is_set():
                        break
                    with self._ctrl_lock:
                        active = self._active_users
                        idle_sec = time.time() - self.last_user_activity_ts
                    if active > 0 or not self._has_budget():
                        continue
                    now = time.time()
                    for phase_name, _ in _PHASE_ORDER:
                        if self._stop_event.is_set():
                            break
                        with self._ctrl_lock:
                            if self._active_users > 0:
                                break
                        threshold = self.idle_thresholds.get(phase_name, 60.0)
                        last_ts = self._last_phase_run_ts.get(phase_name, 0.0)
                        if idle_sec >= threshold and (now - last_ts) >= max(threshold, interval):
                            if not self._has_budget():
                                break
                            getattr(self, phase_name)()

            self._bg_thread = threading.Thread(
                target=_loop,
                name="forkmind-sleep-controller",
                daemon=True,
            )
            self._bg_thread.start()
        return {"status": "started", "poll_interval": interval}

    def stop_background(self) -> dict[str, Any]:
        """Stop the autonomous background scheduler and interrupt any running phase."""
        self._stop_event.set()
        self._preempt_event.set()
        thread = self._bg_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._bg_thread = None
        return {"status": "stopped", "state": self.state}

    def status(self) -> dict[str, Any]:
        """Return current SleepController state, preemption metrics, and budget counters."""
        with self._ctrl_lock:
            cur_state = self.state
            active_users = self._active_users
            last_preempt_ms = self.last_preempt_ms
            idle_sec = max(0.0, time.time() - self.last_user_activity_ts)
        with self._persist_lock:
            self._rollover_daily_budget_unlocked()
            return {
                "state": cur_state,
                "active_users": active_users,
                "ruminate_cursor": self.ruminate_cursor,
                "daily_tokens_used": self.daily_tokens_used,
                "daily_token_budget": self.daily_token_budget,
                "daily_date": self.daily_date,
                "last_preempt_ms": round(last_preempt_ms, 3),
                "runs": dict(self.runs),
                "background_running": self.background_running,
                "idle_seconds": round(idle_sec, 3),
            }
