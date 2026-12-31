#!/usr/bin/env python3
"""ForkMind Memory Safety & Truth Hygiene (`memory_safety.py`).

Provides:
  - Canonical truth states and trust/truth ranking (`TRUTH_STATES`, `TRUTH_RANK`, `normalize_truth_state`)
  - Anti-self-ingestion guard (`is_background_origin`)
  - Secret & high-entropy token scrubbing (`scrub_secrets`)
"""
from __future__ import annotations

import math
import re
from typing import Optional

TRUTH_STATES: tuple[str, ...] = (
    "hypothesis",
    "observed",
    "verified",
    "disputed",
    "obsolete",
    "archived",
)

TRUTH_RANK: dict[str, int] = {
    "verified": 5,
    "observed": 4,
    "hypothesis": 3,
    "disputed": 2,
    "obsolete": 1,
    "archived": 0,
}

_TRUTH_STATE_SET: frozenset[str] = frozenset(TRUTH_STATES)

_BACKGROUND_ORIGINS: frozenset[str] = frozenset(
    ("background", "sleep", "dream", "meditate", "ruminate")
)

# Explicit secret patterns (applied before high-entropy standalone token scan)
_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.MULTILINE,
)
_OPENAI_ANTHROPIC_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")
_GITHUB_TOKEN_RE = re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}")
_HUGGINGFACE_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{20,}")
_GOOGLE_API_RE = re.compile(r"\bAIza[0-9A-Za-z_-]{30,}")
_SLACK_TOKEN_RE = re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}")
_AWS_KEY_RE = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
_BEARER_RE = re.compile(r"\b(Bearer)\s+(?!\[REDACTED\])[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)
_ASSIGNMENT_RE = re.compile(
    r"\b(password|passwd|pwd|api[_-]?key|access[_-]?token|auth[_-]?token|secret[_-]?key|client[_-]?secret|token)\s*([=:])\s*([\"']?)(?!\[REDACTED\])([^\s\"'`;,]+)\3",
    re.IGNORECASE,
)

_EXPLICIT_WHOLE_PATTERNS: tuple[re.Pattern[str], ...] = (
    _PEM_PRIVATE_KEY_RE,
    _OPENAI_ANTHROPIC_RE,
    _GITHUB_TOKEN_RE,
    _HUGGINGFACE_TOKEN_RE,
    _GOOGLE_API_RE,
    _SLACK_TOKEN_RE,
    _AWS_KEY_RE,
)

_URL_PREFIX_RE = re.compile(r"^(?:https?|ftp|ftps|ws|wss|file|ssh|git)://", re.IGNORECASE)
_WIN_PATH_RE = re.compile(r"^[A-Za-z]:[\\/]")
_FILE_EXT_RE = re.compile(r"\.[A-Za-z0-9]{1,6}$")
_EDGE_PUNCT = "\"'`()[]{}<>,.;:"


def normalize_truth_state(state: Optional[str]) -> str:
    """Normalize a truth state string; defaults to `'observed'` if invalid or empty."""
    norm = (state or "").strip().lower()
    if norm in _TRUTH_STATE_SET:
        return norm
    return "observed"


def is_background_origin(origin: Optional[str]) -> bool:
    """Return True if origin indicates an internal background/consolidation process."""
    return (origin or "").strip().lower() in _BACKGROUND_ORIGINS


def _shannon_entropy(token: str) -> float:
    if not token:
        return 0.0
    counts: dict[str, int] = {}
    for ch in token:
        counts[ch] = counts.get(ch, 0) + 1
    length = len(token)
    entropy = 0.0
    for cnt in counts.values():
        p = cnt / length
        entropy -= p * math.log2(p)
    return entropy


def _is_url_or_path(token: str) -> bool:
    if _URL_PREFIX_RE.match(token) or "://" in token or token.lower().startswith("www."):
        return True
    if token.startswith(("/", "./", "../", "~/")) or _WIN_PATH_RE.match(token):
        return True
    if "\\" in token:
        return True
    if "/" in token and "+" not in token and not token.endswith("="):
        if token.count("/") >= 2 or _FILE_EXT_RE.search(token):
            return True
    return False


def _has_mixed_char_classes(token: str) -> bool:
    has_lower = any("a" <= ch <= "z" for ch in token)
    has_upper = any("A" <= ch <= "Z" for ch in token)
    has_digit = any("0" <= ch <= "9" for ch in token)
    has_symbol = any(not ch.isalnum() for ch in token)
    class_count = int(has_lower) + int(has_upper) + int(has_digit) + int(has_symbol)
    if class_count < 2:
        return False
    # Require >= 3 classes or digits mixed with letters to avoid flagging plain CamelCase/snake_case names
    return class_count >= 3 or (has_digit and (has_lower or has_upper))


def _is_high_entropy_secret(token: str) -> bool:
    if len(token) < 28:
        return False
    if "[REDACTED]" in token:
        return False
    if _is_url_or_path(token):
        return False
    if not _has_mixed_char_classes(token):
        return False
    return _shannon_entropy(token) >= 4.2


def scrub_secrets(text: str) -> tuple[str, int]:
    """Redact API keys, credentials, PEM blocks, and high-entropy tokens with `[REDACTED]`.

    Returns `(scrubbed_text, count_redacted)`.
    """
    if not text:
        return ("" if text is None else text), 0

    scrubbed = str(text)
    total_redacted = 0

    for pattern in _EXPLICIT_WHOLE_PATTERNS:
        scrubbed, n = pattern.subn("[REDACTED]", scrubbed)
        total_redacted += n

    def _bearer_repl(match: re.Match[str]) -> str:
        return f"{match.group(1)} [REDACTED]"

    scrubbed, n_bearer = _BEARER_RE.subn(_bearer_repl, scrubbed)
    total_redacted += n_bearer

    def _assign_repl(match: re.Match[str]) -> str:
        key, sep, quote = match.group(1), match.group(2), match.group(3)
        return f"{key}{sep}{quote}[REDACTED]{quote}"

    scrubbed, n_assign = _ASSIGNMENT_RE.subn(_assign_repl, scrubbed)
    total_redacted += n_assign

    # High-entropy standalone token scan (preserving surrounding whitespace and edge punctuation)
    out_parts: list[str] = []
    pos = 0
    for match in re.finditer(r"\S+", scrubbed):
        start, end = match.span()
        if start > pos:
            out_parts.append(scrubbed[pos:start])
        raw_tok = match.group(0)
        core = raw_tok.strip(_EDGE_PUNCT)
        if core and _is_high_entropy_secret(core):
            lead_len = len(raw_tok) - len(raw_tok.lstrip(_EDGE_PUNCT))
            trail_len = len(raw_tok) - len(raw_tok.rstrip(_EDGE_PUNCT))
            lead = raw_tok[:lead_len] if lead_len else ""
            trail = raw_tok[len(raw_tok) - trail_len :] if trail_len else ""
            out_parts.append(f"{lead}[REDACTED]{trail}")
            total_redacted += 1
        else:
            out_parts.append(raw_tok)
        pos = end
    if pos < len(scrubbed):
        out_parts.append(scrubbed[pos:])

    return "".join(out_parts), total_redacted
