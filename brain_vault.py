#!/usr/bin/env python3
"""ForkMind BrainVault (`brain_vault.py`).

Brainmaxxing + HOUSHO Obsidian-compatible Markdown Vault:
  - 10 categorized subdirectories (`principles`, `knowledge`, `preferences`, `projects`,
    `failures`, `decisions`, `hypotheses`, `rules`, `plans`, `archive`)
  - YAML frontmatter + `[[wikilink]]` edges + 1-line-per-note `index.md`
  - Secret scrubbing via `memory_safety.scrub_secrets`
  - Zero-dependency in-memory inverted-index + `[[wikilink]]` neighbor boost search
  - KV-cache friendly stable prefix / dynamic index split
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import re
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from memory_safety import TRUTH_RANK, normalize_truth_state, scrub_secrets

if TYPE_CHECKING:
    from ontology_sqlite import OntologySQLiteStore

VAULT_CATEGORIES: tuple[str, ...] = (
    "principles",
    "knowledge",
    "preferences",
    "projects",
    "failures",
    "decisions",
    "hypotheses",
    "rules",
    "plans",
    "archive",
)

_CATEGORY_ALIASES: dict[str, str] = {
    "principle": "principles",
    "principles": "principles",
    "knowledge": "knowledge",
    "concept": "knowledge",
    "document": "knowledge",
    "artifact": "knowledge",
    "entity": "knowledge",
    "tool": "knowledge",
    "model": "knowledge",
    "agent": "knowledge",
    "person": "knowledge",
    "organization": "knowledge",
    "team": "knowledge",
    "event": "knowledge",
    "preference": "preferences",
    "preferences": "preferences",
    "project": "projects",
    "projects": "projects",
    "failure": "failures",
    "failures": "failures",
    "decision": "decisions",
    "decisions": "decisions",
    "hypothesis": "hypotheses",
    "hypotheses": "hypotheses",
    "rule": "rules",
    "rules": "rules",
    "plan": "plans",
    "plans": "plans",
    "task": "plans",
    "archive": "archive",
    "archived": "archive",
}

_STABLE_CATEGORIES: frozenset[str] = frozenset(("principles", "rules", "preferences"))
_WIKILINK_RE = re.compile(r"\[\[([^\[\]|]+)(?:\|[^\[\]]+)?\]\]")


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_slug(slug: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_\-\u3040-\u30ff\u4e00-\u9fff]+", "_", (slug or "").strip())
    s = s.strip("._-")
    return s[:96] or "note"


def _normalize_category(category: Optional[str], truth_state: str) -> str:
    if truth_state == "hypothesis":
        return "hypotheses"
    raw = (category or "").strip().lower()
    mapped = _CATEGORY_ALIASES.get(raw)
    if mapped in VAULT_CATEGORIES:
        return mapped
    return "knowledge"


def _clean_link_target(target: str) -> str:
    s = (target or "").strip()
    if s.startswith("[[") and s.endswith("]]"):
        s = s[2:-2].strip()
    if "|" in s:
        s = s.split("|", 1)[0].strip()
    s, _ = scrub_secrets(s)
    return _safe_slug(s) if s else ""


def _tokenize(text: str) -> list[str]:
    low = (text or "").lower()
    tokens: list[str] = re.findall(r"[a-z0-9_]{2,}", low)
    for seg in re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]+", low):
        if len(seg) == 1:
            tokens.append(seg)
        else:
            for i in range(len(seg) - 1):
                tokens.append(seg[i : i + 2])
    return tokens


def _parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 4)
    if end == -1:
        return {}, text
    raw_fm = text[4:end]
    body = text[end + 5 :]
    meta: dict[str, Any] = {}
    for line in raw_fm.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        key = k.strip()
        val = v.strip()
        if not val or val == "null":
            meta[key] = None
        elif val.startswith("[") and val.endswith("]"):
            try:
                meta[key] = json.loads(val)
            except Exception:
                inner = val[1:-1].strip()
                meta[key] = [x.strip().strip("\"'") for x in inner.split(",") if x.strip()] if inner else []
        elif val.startswith('"') and val.endswith('"'):
            try:
                meta[key] = json.loads(val)
            except Exception:
                meta[key] = val[1:-1]
        else:
            meta[key] = val
    return meta, body


class BrainVault:
    """Obsidian-compatible Markdown vault with truth-state routing, scrubbing, and wikilink search."""

    def __init__(self, root_dir: str | Path):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        for cat in VAULT_CATEGORIES:
            (self.root_dir / cat).mkdir(parents=True, exist_ok=True)
        self.index_path = self.root_dir / "index.md"
        self._lock = threading.RLock()

        # In-memory search index state
        self._index_dirty: bool = True
        self._notes_cache: dict[str, dict[str, Any]] = {}
        self._inverted_index: dict[str, dict[str, int]] = {}
        self._idf: dict[str, float] = {}
        self._backlinks: dict[str, set[str]] = {}

    def _note_key(self, category: str, slug: str) -> str:
        return f"{category}/{slug}"

    def _render_note_markdown(
        self,
        category: str,
        slug: str,
        title: str,
        body: str,
        truth_state: str,
        origin: str,
        links: list[str],
        valid_from: Optional[str],
        valid_to: Optional[str],
        confidence: float,
    ) -> str:
        vf_val = json.dumps(valid_from) if valid_from is not None else "null"
        vt_val = json.dumps(valid_to) if valid_to is not None else "null"
        links_json = json.dumps(links, ensure_ascii=False)
        fm_lines = [
            "---",
            f"title: {json.dumps(title, ensure_ascii=False)}",
            f"category: {category}",
            f"slug: {slug}",
            f"truth_state: {truth_state}",
            f"origin: {json.dumps(origin, ensure_ascii=False)}",
            f"confidence: {round(float(confidence), 4)}",
            f"valid_from: {vf_val}",
            f"valid_to: {vt_val}",
            f"links: {links_json}",
            "---",
            "",
            f"# {title}",
            "",
            body.rstrip(),
        ]
        if links:
            fm_lines.extend(["", "## Links"])
            for lnk in links:
                fm_lines.append(f"- [[{lnk}]]")
        fm_lines.append("")
        return "\n".join(fm_lines)

    def _write_note_unlocked(
        self,
        category: str,
        slug: str,
        title: str,
        body: str,
        truth_state: str = "observed",
        origin: str = "user",
        links: Optional[list[str]] = None,
        valid_from: Optional[str] = None,
        valid_to: Optional[str] = None,
        confidence: float = 1.0,
        rebuild_index: bool = True,
    ) -> Path:
        t_state = normalize_truth_state(truth_state)
        cat = _normalize_category(category, t_state)
        safe_slug = _safe_slug(slug)
        clean_title, _ = scrub_secrets(str(title or safe_slug).strip())
        clean_body, _ = scrub_secrets(str(body or "").strip())
        clean_origin = (origin or "user").strip() or "user"
        conf = max(0.0, min(1.0, float(confidence)))

        norm_links: list[str] = []
        seen_links: set[str] = set()
        for raw_link in (links or []):
            target = _clean_link_target(str(raw_link))
            if target and target not in seen_links:
                seen_links.add(target)
                norm_links.append(target)

        # Also preserve explicit [[wikilink]] targets already embedded in body
        for m in _WIKILINK_RE.findall(clean_body):
            target = _clean_link_target(m)
            if target and target not in seen_links:
                seen_links.add(target)
                norm_links.append(target)

        note_path = self.root_dir / cat / f"{safe_slug}.md"
        content = self._render_note_markdown(
            category=cat,
            slug=safe_slug,
            title=clean_title,
            body=clean_body,
            truth_state=t_state,
            origin=clean_origin,
            links=norm_links,
            valid_from=valid_from,
            valid_to=valid_to,
            confidence=conf,
        )
        note_path.write_text(content, encoding="utf-8")
        self._index_dirty = True
        if rebuild_index:
            self._rebuild_index_and_search_cache()
        return note_path

    def write_note(
        self,
        category: str,
        slug: str,
        title: str,
        body: str,
        truth_state: str = "observed",
        origin: str = "user",
        links: Optional[list[str]] = None,
        valid_from: Optional[str] = None,
        valid_to: Optional[str] = None,
        confidence: float = 1.0,
    ) -> Path:
        """Write a scrubbed, frontmatter-annotated Markdown note and update `index.md`."""
        with self._lock:
            return self._write_note_unlocked(
                category=category,
                slug=slug,
                title=title,
                body=body,
                truth_state=truth_state,
                origin=origin,
                links=links,
                valid_from=valid_from,
                valid_to=valid_to,
                confidence=confidence,
                rebuild_index=True,
            )

    def _scan_notes(self) -> dict[str, dict[str, Any]]:
        notes: dict[str, dict[str, Any]] = {}
        for cat in VAULT_CATEGORIES:
            cat_dir = self.root_dir / cat
            if not cat_dir.is_dir():
                continue
            for md_path in sorted(cat_dir.glob("*.md")):
                slug = md_path.stem
                raw = md_path.read_text(encoding="utf-8")
                meta, body = _parse_frontmatter(raw)
                title = str(meta.get("title") or slug).strip()
                t_state = normalize_truth_state(meta.get("truth_state"))
                origin = str(meta.get("origin") or "user")
                try:
                    conf = float(meta.get("confidence", 1.0))
                except Exception:
                    conf = 1.0
                links: list[str] = []
                seen_l: set[str] = set()
                for item in (meta.get("links") or []):
                    t = _clean_link_target(str(item))
                    if t and t not in seen_l:
                        seen_l.add(t)
                        links.append(t)
                for m in _WIKILINK_RE.findall(body):
                    t = _clean_link_target(m)
                    if t and t not in seen_l:
                        seen_l.add(t)
                        links.append(t)
                key = self._note_key(cat, slug)
                notes[key] = {
                    "key": key,
                    "category": cat,
                    "slug": slug,
                    "title": title,
                    "truth_state": t_state,
                    "origin": origin,
                    "confidence": conf,
                    "valid_from": meta.get("valid_from"),
                    "valid_to": meta.get("valid_to"),
                    "links": links,
                    "body": body.strip(),
                    "path": md_path,
                }
        return notes

    def _rebuild_index_and_search_cache(self) -> None:
        notes = self._scan_notes()
        index_lines: list[str] = []
        for key in sorted(notes.keys()):
            n = notes[key]
            title_1line = re.sub(r"\s+", " ", n["title"]).strip()
            index_lines.append(
                f"- [{n['category']}] [[{n['slug']}]] {title_1line} | truth={n['truth_state']}"
            )
        self.index_path.write_text(
            ("\n".join(index_lines) + "\n") if index_lines else "",
            encoding="utf-8",
        )

        # Build inverted index + backlink graph
        inv: dict[str, dict[str, int]] = {}
        df: dict[str, int] = {}
        slug_to_keys: dict[str, list[str]] = {}
        for key, n in notes.items():
            slug_to_keys.setdefault(n["slug"], []).append(key)
            # Weight title and slug slightly higher by repeating once
            full_text = f"{n['slug']} {n['title']} {n['title']} {n['category']} {n['body']}"
            tf_counts: dict[str, int] = {}
            for tok in _tokenize(full_text):
                tf_counts[tok] = tf_counts.get(tok, 0) + 1
            for tok, cnt in tf_counts.items():
                inv.setdefault(tok, {})[key] = cnt
                df[tok] = df.get(tok, 0) + 1

        n_docs = max(1, len(notes))
        idf = {tok: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0 for tok, freq in df.items()}

        backlinks: dict[str, set[str]] = {}
        for key, n in notes.items():
            for target_slug in n["links"]:
                for target_key in slug_to_keys.get(target_slug, []):
                    if target_key != key:
                        backlinks.setdefault(target_key, set()).add(key)

        self._notes_cache = notes
        self._inverted_index = inv
        self._idf = idf
        self._backlinks = backlinks
        self._index_dirty = False

    def _ensure_index(self) -> None:
        if self._index_dirty:
            self._rebuild_index_and_search_cache()

    def sync_from_ontology(self, ontology: OntologySQLiteStore) -> dict[str, Any]:
        """Export active entities/facts into categorized Markdown notes and rebuild `index.md`."""
        with self._lock:
            with ontology._lock:
                ent_rows = ontology._conn.execute(
                    """
                    SELECT id, name, class_name, summary, aliases_json, created_at, updated_at
                    FROM entities
                    ORDER BY id ASC
                    """
                ).fetchall()
            active_facts = ontology.query_facts(as_of=None, include_inferred=False)

            facts_by_subj: dict[str, list[dict[str, Any]]] = {}
            for f in active_facts:
                facts_by_subj.setdefault(str(f["subject_id"]), []).append(f)

            cat_counts: dict[str, int] = {}
            written = 0
            for er in ent_rows:
                eid = str(er["id"])
                ename = str(er["name"] or eid)
                eclass = str(er["class_name"] or "Entity")
                esum = str(er["summary"] or "").strip()
                try:
                    aliases = json.loads(er["aliases_json"] or "[]")
                except Exception:
                    aliases = []

                subj_facts = facts_by_subj.get(eid, [])
                if subj_facts:
                    best_fact = max(
                        subj_facts,
                        key=lambda f: TRUTH_RANK.get(normalize_truth_state(f.get("truth_state")), 4),
                    )
                    note_truth = normalize_truth_state(best_fact.get("truth_state"))
                    note_origin = str(best_fact.get("source") or "user")
                    note_vf = best_fact.get("valid_from")
                    note_conf = float(best_fact.get("confidence", 1.0))
                else:
                    note_truth = "observed"
                    note_origin = "user"
                    note_vf = str(er["created_at"] or _now_iso())
                    note_conf = 1.0

                target_cat = _normalize_category(eclass, note_truth)
                body_lines: list[str] = []
                if esum:
                    body_lines.append(esum)
                if aliases:
                    body_lines.append(f"Aliases: {', '.join(str(a) for a in aliases)}")
                links: list[str] = []
                if subj_facts:
                    if body_lines:
                        body_lines.append("")
                    body_lines.append("## Facts")
                    for f in subj_facts:
                        ft = normalize_truth_state(f.get("truth_state"))
                        if f.get("object_id"):
                            target_slug = _safe_slug(str(f["object_id"]))
                            links.append(target_slug)
                            body_lines.append(f"- {f['relation']}: [[{target_slug}]] ({ft})")
                        else:
                            lit = str(f.get("object_literal") or "")
                            body_lines.append(f"- {f['relation']}: {lit} ({ft})")

                self._write_note_unlocked(
                    category=target_cat,
                    slug=eid,
                    title=ename,
                    body="\n".join(body_lines) if body_lines else ename,
                    truth_state=note_truth,
                    origin=note_origin,
                    links=links,
                    valid_from=note_vf,
                    valid_to=None,
                    confidence=note_conf,
                    rebuild_index=False,
                )
                actual_cat = _normalize_category(target_cat, note_truth)
                cat_counts[actual_cat] = cat_counts.get(actual_cat, 0) + 1
                written += 1

            self._rebuild_index_and_search_cache()
            return {
                "status": "ok",
                "notes_written": written,
                "categories": cat_counts,
                "index_path": str(self.index_path),
            }

    def search_notes(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Fast in-memory inverted-index search with `[[wikilink]]` neighbor boost."""
        k = max(1, int(top_k))
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        with self._lock:
            self._ensure_index()
            if not self._notes_cache:
                return []

            q_tf: dict[str, int] = {}
            for tok in q_tokens:
                q_tf[tok] = q_tf.get(tok, 0) + 1

            q_weights: dict[str, float] = {}
            q_norm_sq = 0.0
            for tok, cnt in q_tf.items():
                idf = self._idf.get(tok)
                if idf is None:
                    continue
                w = (1.0 + math.log(cnt)) * idf
                q_weights[tok] = w
                q_norm_sq += w * w

            if not q_weights or q_norm_sq <= 1e-12:
                return []
            q_norm = math.sqrt(q_norm_sq)

            base_scores: dict[str, float] = {}
            for tok, qw in q_weights.items():
                idf = self._idf[tok]
                for note_key, cnt in self._inverted_index.get(tok, {}).items():
                    dw = (1.0 + math.log(cnt)) * idf
                    base_scores[note_key] = base_scores.get(note_key, 0.0) + (qw * dw) / q_norm

            # Normalize base scores gently by log document length
            for note_key in list(base_scores.keys()):
                note = self._notes_cache[note_key]
                doc_len = max(1, len(_tokenize(f"{note['title']} {note['body']}")))
                base_scores[note_key] = base_scores[note_key] / (1.0 + 0.15 * math.log1p(doc_len))

            # Wikilink neighbor boost (outgoing links + incoming backlinks)
            slug_to_keys: dict[str, list[str]] = {}
            for note_key, note in self._notes_cache.items():
                slug_to_keys.setdefault(note["slug"], []).append(note_key)

            neighbor_boost: dict[str, float] = {}
            for note_key, sc in base_scores.items():
                if sc <= 0.0:
                    continue
                neighbors: set[str] = set(self._backlinks.get(note_key, set()))
                for target_slug in self._notes_cache[note_key]["links"]:
                    for target_key in slug_to_keys.get(target_slug, []):
                        if target_key != note_key:
                            neighbors.add(target_key)
                if not neighbors:
                    continue
                boost = 0.35 * sc / max(1, len(neighbors))
                for nb in neighbors:
                    neighbor_boost[nb] = neighbor_boost.get(nb, 0.0) + boost

            all_candidates = set(base_scores.keys()) | set(neighbor_boost.keys())
            ranked: list[tuple[float, str, float, float]] = []
            for note_key in all_candidates:
                bs = base_scores.get(note_key, 0.0)
                nb = neighbor_boost.get(note_key, 0.0)
                total = bs + nb
                if total > 1e-6:
                    ranked.append((total, note_key, bs, nb))

            ranked.sort(key=lambda item: (-item[0], item[1]))
            results: list[dict[str, Any]] = []
            for total, note_key, bs, nb in ranked[:k]:
                n = self._notes_cache[note_key]
                snippet = re.sub(r"\s+", " ", n["body"]).strip()
                if len(snippet) > 180:
                    snippet = snippet[:177] + "..."
                results.append(
                    {
                        "slug": n["slug"],
                        "category": n["category"],
                        "title": n["title"],
                        "truth_state": n["truth_state"],
                        "origin": n["origin"],
                        "path": str(n["path"]),
                        "score": round(total, 4),
                        "base_score": round(bs, 4),
                        "neighbor_boost": round(nb, 4),
                        "links": list(n["links"]),
                        "snippet": snippet,
                    }
                )
            return results

    def read_stable_prefix(self) -> str:
        """Read verified principles/rules/preferences sorted deterministically for KV-cache stability."""
        with self._lock:
            self._ensure_index()
            lines: list[str] = []
            for key in sorted(self._notes_cache.keys()):
                n = self._notes_cache[key]
                if n["category"] not in _STABLE_CATEGORIES:
                    continue
                if n["truth_state"] != "verified":
                    continue
                body_1line = re.sub(r"\s+", " ", n["body"]).strip()
                if len(body_1line) > 160:
                    body_1line = body_1line[:157] + "..."
                lines.append(f"- [{n['category']}] [[{n['slug']}]] {n['title']}: {body_1line}")
            return "\n".join(lines)

    def read_dynamic_index(self, max_bytes: int = 2048) -> str:
        """Read compact category counts + active non-stable/hypothesis notes capped under max_bytes."""
        budget = int(max_bytes)
        if budget <= 0:
            return ""

        with self._lock:
            self._ensure_index()
            cat_counts: dict[str, int] = {cat: 0 for cat in VAULT_CATEGORIES}
            dynamic_notes: list[dict[str, Any]] = []
            for key in sorted(self._notes_cache.keys()):
                n = self._notes_cache[key]
                cat_counts[n["category"]] = cat_counts.get(n["category"], 0) + 1
                is_stable = n["category"] in _STABLE_CATEGORIES and n["truth_state"] == "verified"
                if not is_stable:
                    dynamic_notes.append(n)

        count_parts = [f"{cat}={cat_counts[cat]}" for cat in VAULT_CATEGORIES if cat_counts.get(cat, 0) > 0]
        header = "Vault: " + (", ".join(count_parts) if count_parts else "empty")
        candidates: list[str] = [header]
        for n in dynamic_notes:
            candidates.append(f"- [{n['category']}|{n['truth_state']}] [[{n['slug']}]] {n['title']}")

        selected: list[str] = []
        for line in candidates:
            trial = "\n".join(selected + [line])
            if len(trial.encode("utf-8")) <= budget:
                selected.append(line)
            else:
                if not selected:
                    return line.encode("utf-8")[:budget].decode("utf-8", errors="ignore")
                break
        return "\n".join(selected)
