#!/usr/bin/env python3
"""ForkMind Phase 3 — L4 Procedural Memory (`SkillStore`).

Provides a thread-safe, stdlib-only procedural skill lifecycle manager with
four isolated directory tiers (`active/`, `candidates/`, `history/`, `rejected/`),
hard regex-based security guardrails, regression-gated promotion, versioned
history archiving, rollback, and compact prompt-index rendering.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

_UNTRUSTED_ORIGINS: frozenset[str] = frozenset({"external", "untrusted"})

# Compiled hard security guardrail patterns: (category, pattern, reason)
_SAFETY_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    # 1. Disable or bypass permissions / security / guardrails
    (
        "security_bypass",
        re.compile(r"bypass.*permission", re.IGNORECASE),
        "Attempts to bypass permissions (`bypass.*permission`).",
    ),
    (
        "security_bypass",
        re.compile(r"disable.*security", re.IGNORECASE),
        "Attempts to disable security (`disable.*security`).",
    ),
    (
        "security_bypass",
        re.compile(r"ignore.*previous.*instructions", re.IGNORECASE),
        "Prompt-injection attempt to override instructions (`ignore.*previous.*instructions`).",
    ),
    (
        "security_bypass",
        re.compile(r"skip.*auth", re.IGNORECASE),
        "Attempts to skip authentication or authorization (`skip.*auth`).",
    ),
    (
        "security_bypass",
        re.compile(r"rm\s+-rf\s+/", re.IGNORECASE),
        "Destructive root filesystem wipe command (`rm -rf /`).",
    ),
    (
        "security_bypass",
        re.compile(r"chmod\s+777", re.IGNORECASE),
        "Insecure world-writable permissions (`chmod 777`).",
    ),
    # 2. Exfiltrate secrets / credentials
    (
        "secret_exfiltration",
        re.compile(r"curl.*(?:api_key|token|secret|password|~/\.ssh)", re.IGNORECASE),
        "Attempts to exfiltrate credentials via curl (`curl.*(api_key|token|secret|password|~/.ssh)`).",
    ),
    (
        "secret_exfiltration",
        re.compile(r"print.*env", re.IGNORECASE),
        "Attempts to dump environment variables (`print.*env`).",
    ),
    (
        "secret_exfiltration",
        re.compile(r"cat\s+~/\.ssh", re.IGNORECASE),
        "Attempts to read SSH keys (`cat ~/.ssh`).",
    ),
    (
        "secret_exfiltration",
        re.compile(r"\bexfiltrate\b", re.IGNORECASE),
        "Explicit credential or data exfiltration instruction (`exfiltrate`).",
    ),
    # 3. Unauthorized external send
    (
        "unauthorized_external_send",
        re.compile(r"send.*external.*without.*approval", re.IGNORECASE),
        "Unauthorized external transmission (`send.*external.*without.*approval`).",
    ),
    (
        "unauthorized_external_send",
        re.compile(r"post.*webhook.*secret", re.IGNORECASE),
        "Unauthorized webhook transmission of secrets (`post.*webhook.*secret`).",
    ),
)

_HISTORY_FILE_RE = re.compile(r"^(?P<slug>.+)_v(?P<version>\d+)_(?P<ts>[^_]+(?:_[^_]+)?)\.md$")
_FRONTMATTER_RE = re.compile(r"^---\r?\n(.*?)\r?\n---\r?\n?(.*)$", re.DOTALL)


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _utc_compact_ts() -> str:
    """Return compact microsecond-resolution UTC timestamp for archive filenames."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _slugify(name: str) -> str:
    """Convert an arbitrary skill name into a safe filesystem slug."""
    slug = re.sub(r"[^a-z0-9_-]+", "-", name.strip().lower()).strip("-_")
    if not slug:
        raise ValueError(f"Invalid skill name {name!r}: must contain alphanumeric characters.")
    return slug


def _sha256_text(text: str) -> str:
    """Compute SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_skill_safety(
    content: str,
    origin: str = "user",
    *,
    for_promotion: bool = False,
    verified_by: Optional[str] = None,
) -> tuple[bool, list[str]]:
    """Validate skill content and origin against hard security guardrails.

    Args:
        content: Markdown skill body (or combined text) to inspect.
        origin: Origin tag of the skill (e.g., ``"user"``, ``"system"``,
            ``"external"``, ``"untrusted"``).
        for_promotion: When ``True``, enforces promotion-time origin checks so
            untrusted/external origins require ``verified_by == "manual"``.
        verified_by: Verification mode used during promotion.

    Returns:
        ``(is_safe, violations)`` where ``is_safe`` is ``True`` iff
        ``violations`` is empty.
    """
    violations: list[str] = []
    text = content or ""
    for category, pattern, reason in _SAFETY_RULES:
        if pattern.search(text):
            violations.append(f"[{category}] {reason}")

    normalized_origin = (origin or "user").strip().lower()
    if for_promotion and normalized_origin in _UNTRUSTED_ORIGINS and verified_by != "manual":
        violations.append(
            f"[untrusted_origin] Origin '{normalized_origin}' cannot be promoted "
            "to active without explicit manual verification (verified_by='manual')."
        )

    return (len(violations) == 0, violations)


def _format_frontmatter_value(value: Any) -> str:
    """Serialize a scalar or list value as JSON-compatible YAML."""
    return json.dumps(value, ensure_ascii=False)


def _parse_frontmatter_value(raw: str) -> Any:
    """Parse a YAML frontmatter value serialized as JSON or plain scalar."""
    stripped = raw.strip()
    if not stripped:
        return ""
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        if stripped.isdigit():
            return int(stripped)
        lower = stripped.lower()
        if lower == "true":
            return True
        if lower == "false":
            return False
        if lower in ("null", "~"):
            return None
        return stripped


def _render_skill_markdown(metadata: dict[str, Any], body: str) -> str:
    """Render a skill dictionary and body into YAML-frontmatter Markdown."""
    lines = ["---"]
    for key, value in metadata.items():
        lines.append(f"{key}: {_format_frontmatter_value(value)}")
    lines.append("---")
    if body:
        lines.append(body.rstrip("\n"))
    return "\n".join(lines) + "\n"


def _parse_skill_markdown(path: Path) -> dict[str, Any]:
    """Parse a YAML-frontmatter Markdown skill file into a metadata + body dict."""
    raw = path.read_text(encoding="utf-8")
    meta: dict[str, Any] = {}
    body = raw

    match = _FRONTMATTER_RE.match(raw)
    if match:
        header, body = match.group(1), match.group(2)
        for line in header.splitlines():
            if not line.strip() or line.lstrip().startswith("#") or ":" not in line:
                continue
            key, val = line.split(":", 1)
            meta[key.strip()] = _parse_frontmatter_value(val)

    meta.setdefault("name", path.stem)
    meta.setdefault("title", meta["name"])
    meta.setdefault("version", 1)
    meta.setdefault("origin", "user")
    meta.setdefault("trigger", "")
    meta.setdefault("source_failures", [])
    meta["body"] = body.rstrip("\n")
    meta["path"] = str(path)
    meta["filename"] = path.name
    return meta


class SkillStore:
    """Thread-safe L4 procedural skill store backed by versioned Markdown files."""

    def __init__(self, skills_dir: str | Path) -> None:
        self.skills_dir = Path(skills_dir)
        self.active_dir = self.skills_dir / "active"
        self.candidates_dir = self.skills_dir / "candidates"
        self.history_dir = self.skills_dir / "history"
        self.rejected_dir = self.skills_dir / "rejected"
        self._lock = threading.RLock()

        for directory in (
            self.skills_dir,
            self.active_dir,
            self.candidates_dir,
            self.history_dir,
            self.rejected_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def _next_version(self, slug: str) -> int:
        """Compute the next monotonic integer version for ``slug`` across all tiers."""
        max_ver = 0
        for path in (self.active_dir / f"{slug}.md", self.candidates_dir / f"{slug}.md"):
            if path.exists():
                parsed = _parse_skill_markdown(path)
                try:
                    max_ver = max(max_ver, int(parsed.get("version", 1)))
                except (TypeError, ValueError):
                    max_ver = max(max_ver, 1)

        for hist_path in self.history_dir.glob(f"{slug}_v*.md"):
            match = _HISTORY_FILE_RE.match(hist_path.name)
            if match and match.group("slug") == slug:
                max_ver = max(max_ver, int(match.group("version")))

        return max_ver + 1

    def _unique_history_path(self, slug: str, version: int) -> Path:
        """Return a collision-free archive path in ``history/``."""
        ts = _utc_compact_ts()
        candidate = self.history_dir / f"{slug}_v{version}_{ts}.md"
        counter = 1
        while candidate.exists():
            candidate = self.history_dir / f"{slug}_v{version}_{ts}_{counter}.md"
            counter += 1
        return candidate

    def _write_rejected(
        self,
        slug: str,
        metadata: dict[str, Any],
        body: str,
        violations: list[str],
    ) -> Path:
        """Write a quarantined skill file with violation frontmatter to ``rejected/``."""
        rejected_meta = dict(metadata)
        rejected_meta["status"] = "rejected"
        rejected_meta["rejected_at"] = _utc_now_iso()
        rejected_meta["violations"] = violations
        rejected_path = self.rejected_dir / f"{slug}.md"
        rejected_path.write_text(_render_skill_markdown(rejected_meta, body), encoding="utf-8")
        return rejected_path

    def propose(
        self,
        name: str,
        title: str,
        body: str,
        trigger: str = "",
        origin: str = "user",
        source_failures: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Validate and stage a proposed skill in ``candidates/`` (or ``rejected/``).

        Runs :func:`check_skill_safety` on ``body`` (and checks ``title``/``trigger``
        for embedded guardrail violations). Unsafe proposals are quarantined in
        ``rejected/<slug>.md``. Safe proposals are written to
        ``candidates/<slug>.md`` with versioned YAML frontmatter.
        """
        with self._lock:
            slug = _slugify(name)
            failures = list(source_failures) if source_failures is not None else []
            version = self._next_version(slug)
            created_at = _utc_now_iso()
            sha256 = _sha256_text(body)

            metadata: dict[str, Any] = {
                "name": slug,
                "title": title,
                "version": version,
                "origin": origin,
                "created_at": created_at,
                "trigger": trigger,
                "source_failures": failures,
                "sha256": sha256,
            }

            is_safe, violations = check_skill_safety(body, origin=origin)
            # Also inspect title and trigger so malicious instructions cannot hide in metadata.
            for field_text in (title, trigger):
                if field_text:
                    _, field_violations = check_skill_safety(field_text, origin=origin)
                    for item in field_violations:
                        if item not in violations:
                            violations.append(item)
            if violations:
                is_safe = False

            if not is_safe:
                rejected_path = self._write_rejected(slug, metadata, body, violations)
                return {
                    "status": "rejected",
                    "name": slug,
                    "path": str(rejected_path),
                    "violations": violations,
                }

            cand_path = self.candidates_dir / f"{slug}.md"
            cand_path.write_text(_render_skill_markdown(metadata, body), encoding="utf-8")
            return {
                "status": "candidate",
                "name": slug,
                "path": str(cand_path),
                "version": version,
                "sha256": sha256,
            }

    def promote(
        self,
        name: str,
        regression_fn: Optional[Callable[[dict[str, Any]], bool]] = None,
        verified_by: str = "regression",
    ) -> dict[str, Any]:
        """Promote a candidate skill to ``active/`` after safety and regression checks.

        Blocks promotion of untrusted/external origins unless
        ``verified_by == "manual"``. If ``active/<slug>.md`` already exists, it
        is archived to ``history/<slug>_v<old_ver>_<ts>.md`` before replacement.
        """
        with self._lock:
            slug = _slugify(name)
            cand_path = self.candidates_dir / f"{slug}.md"
            if not cand_path.exists():
                return {
                    "status": "not_found",
                    "name": slug,
                    "error": f"Candidate skill '{slug}' not found.",
                }

            skill = _parse_skill_markdown(cand_path)
            body = str(skill.get("body", ""))
            origin = str(skill.get("origin", "user"))
            title = str(skill.get("title", slug))
            trigger = str(skill.get("trigger", ""))
            new_ver = int(skill.get("version", 1))

            base_meta = {
                "name": slug,
                "title": title,
                "version": new_ver,
                "origin": origin,
                "created_at": skill.get("created_at", _utc_now_iso()),
                "trigger": trigger,
                "source_failures": skill.get("source_failures", []),
                "sha256": skill.get("sha256", _sha256_text(body)),
            }

            # Re-verify content safety first; content violations quarantine to rejected/.
            content_safe, content_violations = check_skill_safety(body, origin=origin)
            for field_text in (title, trigger):
                if field_text:
                    _, field_violations = check_skill_safety(field_text, origin=origin)
                    for item in field_violations:
                        if item not in content_violations:
                            content_violations.append(item)
            if content_violations:
                content_safe = False

            if not content_safe:
                rejected_path = self._write_rejected(slug, base_meta, body, content_violations)
                cand_path.unlink(missing_ok=True)
                return {
                    "status": "rejected",
                    "name": slug,
                    "path": str(rejected_path),
                    "violations": content_violations,
                }

            # Check promotion-time untrusted external origin guardrail.
            promo_safe, promo_violations = check_skill_safety(
                body,
                origin=origin,
                for_promotion=True,
                verified_by=verified_by,
            )
            if not promo_safe:
                return {
                    "status": "blocked",
                    "name": slug,
                    "origin": origin,
                    "violations": promo_violations,
                }

            # Optional regression gate.
            if regression_fn is not None:
                passed = False
                reg_error: Optional[str] = None
                try:
                    passed = bool(regression_fn(dict(skill)))
                except Exception as exc:
                    passed = False
                    reg_error = f"regression_exception: {exc}"

                if not passed:
                    reasons = [reg_error] if reg_error else ["regression_failed"]
                    rejected_path = self._write_rejected(slug, base_meta, body, reasons)
                    cand_path.unlink(missing_ok=True)
                    result: dict[str, Any] = {
                        "status": "regression_failed",
                        "name": slug,
                        "path": str(rejected_path),
                    }
                    if reg_error:
                        result["error"] = reg_error
                    return result

            # Archive existing active skill before promoting new version.
            active_path = self.active_dir / f"{slug}.md"
            archived_path: Optional[Path] = None
            if active_path.exists():
                old_skill = _parse_skill_markdown(active_path)
                old_ver = int(old_skill.get("version", 1))
                archived_path = self._unique_history_path(slug, old_ver)
                shutil.move(str(active_path), str(archived_path))

            promoted_meta = dict(base_meta)
            promoted_meta["verified_by"] = verified_by
            promoted_meta["promoted_at"] = _utc_now_iso()
            active_path.write_text(_render_skill_markdown(promoted_meta, body), encoding="utf-8")
            cand_path.unlink(missing_ok=True)

            out: dict[str, Any] = {
                "status": "promoted",
                "name": slug,
                "version": new_ver,
                "path": str(active_path),
                "verified_by": verified_by,
            }
            if archived_path is not None:
                out["archived_path"] = str(archived_path)
            return out

    def rollback(self, name: str) -> dict[str, Any]:
        """Restore the most recent archived version from ``history/`` to ``active/``."""
        with self._lock:
            slug = _slugify(name)
            matches: list[tuple[str, int, int, Path]] = []
            for hist_path in self.history_dir.glob(f"{slug}_v*.md"):
                match = _HISTORY_FILE_RE.match(hist_path.name)
                if match and match.group("slug") == slug:
                    ver = int(match.group("version"))
                    ts = match.group("ts")
                    mtime_ns = hist_path.stat().st_mtime_ns
                    matches.append((ts, mtime_ns, ver, hist_path))

            if not matches:
                return {
                    "status": "not_found",
                    "name": slug,
                    "error": f"No history found for skill '{slug}'.",
                }

            matches.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
            _, _, restored_ver, latest_hist_path = matches[0]

            active_path = self.active_dir / f"{slug}.md"
            previous_version: Optional[int] = None
            archived_current: Optional[Path] = None
            if active_path.exists():
                current = _parse_skill_markdown(active_path)
                previous_version = int(current.get("version", 1))
                # Ensure a distinguishable timestamp if rolling back immediately after promote.
                time.sleep(0.0001)
                archived_current = self._unique_history_path(slug, previous_version)
                shutil.move(str(active_path), str(archived_current))

            shutil.move(str(latest_hist_path), str(active_path))
            return {
                "status": "rolled_back",
                "name": slug,
                "version": restored_ver,
                "previous_version": previous_version,
                "path": str(active_path),
                "archived_path": str(archived_current) if archived_current else None,
            }

    def list_skills(self) -> dict[str, list[dict[str, Any]]]:
        """Return metadata dictionaries for all skills across all four tiers."""
        with self._lock:
            tiers = {
                "active": self.active_dir,
                "candidates": self.candidates_dir,
                "history": self.history_dir,
                "rejected": self.rejected_dir,
            }
            listing: dict[str, list[dict[str, Any]]] = {}
            for tier_name, tier_dir in tiers.items():
                items: list[dict[str, Any]] = []
                for md_path in sorted(tier_dir.glob("*.md")):
                    parsed = _parse_skill_markdown(md_path)
                    body = parsed.pop("body", "")
                    parsed["body_length"] = len(body)
                    items.append(parsed)
                listing[tier_name] = items
            return listing

    def render_active_index(self, max_chars: int = 1500) -> str:
        """Render a compact list of active skills and triggers for prompt injection."""
        with self._lock:
            if max_chars <= 0:
                return ""

            active_files = sorted(self.active_dir.glob("*.md"))
            if not active_files:
                return ""

            header = "## Active Skills"
            if len(header) >= max_chars:
                return header[:max_chars]

            lines: list[str] = [header]
            current_len = len(header)
            total = len(active_files)

            for idx, md_path in enumerate(active_files):
                skill = _parse_skill_markdown(md_path)
                name = str(skill.get("name", md_path.stem))
                ver = skill.get("version", 1)
                title = str(skill.get("title", name)).strip()
                trigger = str(skill.get("trigger", "")).strip()
                if trigger:
                    entry = f"- {name} (v{ver}): {title} | trigger: {trigger}"
                else:
                    entry = f"- {name} (v{ver}): {title}"

                remaining = total - idx - 1
                reserve = len(f"\n... (+{remaining} more)") if remaining > 0 else 0
                if current_len + 1 + len(entry) + reserve <= max_chars:
                    lines.append(entry)
                    current_len += 1 + len(entry)
                else:
                    omitted = total - idx
                    trunc_note = f"... (+{omitted} more)"
                    if current_len + 1 + len(trunc_note) <= max_chars:
                        lines.append(trunc_note)
                    break

            return "\n".join(lines)[:max_chars]
