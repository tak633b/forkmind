#!/usr/bin/env python3
"""External OpenAI-compatible inference backend proxy + KV-preserving memory injection.

Allows ForkMind to delegate fast token generation to an external OpenAI-compatible
server (such as oMLX or Splash) while keeping 100% of ForkMind's local memory stack:
  - OntologySQLiteStore (bi-temporal facts, 3-hop CTE inference, FTS5 + SVD search)
  - BrainVault (markdown knowledge notes with wikilink neighbor boost)
  - MemTSleepManager / SleepController (episodic memory & sleep phases)
  - SkillStore (active procedural skills)
  - KV-preserving Fixed / Dynamic Prefix Split (byte-identical system prefix + dynamic user suffix)
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Any, Iterator, Optional

_DATE_RE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")


def _normalize_base_url(base_url: str) -> str:
    url = (base_url or "").strip().rstrip("/")
    if url and not url.endswith("/v1"):
        url += "/v1"
    return url


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _detect_as_of_date(text: str) -> Optional[str]:
    for m in _DATE_RE.finditer(text or ""):
        candidate = m.group(1)
        try:
            _, month_s, day_s = candidate.split("-")
            month = int(month_s)
            day = int(day_s)
            if 1 <= month <= 12 and 1 <= day <= 31:
                return candidate
        except ValueError:
            continue
    return None


def _copy_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    copied: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        item = dict(msg)
        content = item.get("content")
        if isinstance(content, list):
            item["content"] = [dict(p) if isinstance(p, dict) else p for p in content]
        copied.append(item)
    return copied


class ExternalBackendClient:
    """Stdlib HTTP client for an external OpenAI-compatible inference server."""

    def __init__(
        self,
        base_url: str,
        default_model: str,
        api_key: str = "",
        timeout: float = 180.0,
    ) -> None:
        self.base_url = _normalize_base_url(base_url)
        self.default_model = (default_model or "default").strip() or "default"
        self.api_key = api_key or ""
        self.timeout = float(timeout)

    def _headers(self, accept_sse: bool = False) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if accept_sse else "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def health(self) -> dict[str, Any]:
        """Check upstream server availability via GET /models."""
        t0 = time.perf_counter()
        req = urllib.request.Request(
            f"{self.base_url}/models",
            headers=self._headers(accept_sse=False),
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=min(self.timeout, 10.0)) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw) if raw else {}
            models_raw = data.get("data") if isinstance(data, dict) else []
            model_ids = [
                str(m["id"])
                for m in (models_raw or [])
                if isinstance(m, dict) and m.get("id") is not None
            ]
            return {
                "ok": True,
                "status": "ok",
                "backend": "external",
                "base_url": self.base_url,
                "default_model": self.default_model,
                "models": model_ids,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except (urllib.error.HTTPError, urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            return {
                "ok": False,
                "status": "error",
                "backend": "external",
                "base_url": self.base_url,
                "default_model": self.default_model,
                "models": [],
                "error": str(exc),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    def chat_completions(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Forward a non-streaming /v1/chat/completions request to the upstream backend."""
        req_payload = dict(payload)
        req_payload["stream"] = False
        if not req_payload.get("model"):
            req_payload["model"] = self.default_model

        body = json.dumps(req_payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers=self._headers(accept_sse=False),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw = resp.read().decode("utf-8")
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            parsed["forkmind_backend"] = "external"
        return parsed

    def chat_completions_stream(self, payload: dict[str, Any]) -> Iterator[bytes]:
        """Forward a streaming /v1/chat/completions request and yield raw SSE chunks."""
        req_payload = dict(payload)
        req_payload["stream"] = True
        if not req_payload.get("model"):
            req_payload["model"] = self.default_model

        body = json.dumps(req_payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers=self._headers(accept_sse=True),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            while True:
                line = resp.readline()
                if not line:
                    break
                yield line


def _format_fact_line(fact: dict[str, Any]) -> str:
    subj = str(fact.get("subject_id") or "")
    rel = str(fact.get("relation") or "")
    if fact.get("object_literal") is not None:
        target = re.sub(r"\s+", " ", str(fact["object_literal"])).strip()
    elif fact.get("object_id") is not None:
        target = f"[[{fact['object_id']}]]"
    else:
        target = ""
    truth_state = str(fact.get("truth_state") or "observed")
    hop = int(fact.get("hop") or 1)
    inferred = bool(fact.get("inferred", False))
    derivation = str(fact.get("derivation") or "")
    meta_parts = [truth_state]
    if inferred or hop > 1:
        tag = f"inferred:{derivation}" if derivation else "inferred"
        meta_parts.append(f"{tag}, hop={hop}")
    return f"- fact: [[{subj}]] {rel} {target} [{', '.join(meta_parts)}]"


def _pack_dynamic_memory_block(
    lines: list[tuple[str, str]],
    max_dynamic_bytes: int,
) -> tuple[str, int, int]:
    """Pack tagged lines inside `<forkmind_memory>...</forkmind_memory>` within `max_dynamic_bytes`.

    Returns `(block_text, facts_injected, vault_hits_injected)`.
    """
    budget = int(max_dynamic_bytes)
    if budget <= 0 or not lines:
        return "", 0, 0

    open_tag = "<forkmind_memory>\n"
    close_tag = "\n</forkmind_memory>"
    overhead = len((open_tag + close_tag).encode("utf-8"))
    if budget <= overhead:
        return "", 0, 0

    inner_budget = budget - overhead
    selected: list[str] = []
    used_bytes = 0
    facts_injected = 0
    vault_hits = 0

    for kind, line in lines:
        line_clean = line.strip()
        if not line_clean:
            continue
        sep = "\n" if selected else ""
        candidate_bytes = len((sep + line_clean).encode("utf-8"))
        if used_bytes + candidate_bytes <= inner_budget:
            selected.append(line_clean)
            used_bytes += candidate_bytes
            if kind == "fact":
                facts_injected += 1
            elif kind == "vault":
                vault_hits += 1
        elif not selected and inner_budget > 0:
            truncated = line_clean.encode("utf-8")[:inner_budget].decode("utf-8", errors="ignore").rstrip()
            if truncated:
                selected.append(truncated)
                if kind == "fact":
                    facts_injected += 1
                elif kind == "vault":
                    vault_hits += 1
            break
        else:
            continue

    if not selected:
        return "", 0, 0
    block = f"{open_tag}" + "\n".join(selected) + f"{close_tag}"
    return block, facts_injected, vault_hits


def enrich_messages_with_memory(
    messages: list[dict[str, Any]],
    ontology: Any,
    vault: Any,
    skills: Any,
    *,
    easymem: Any = None,
    include_memory: bool = True,
    max_dynamic_bytes: int = 1800,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Enrich chat messages with KV-preserving Fixed / Dynamic Prefix Split.

    1. Fixed prefix (`ontology.render_stable_prefix()` + `skills.render_active_index(max_chars=600)`)
       is appended to the `system` message (or inserted as `system` if absent), remaining
       byte-identical across dynamic ontology writes so upstream KV prefix caching stays hot.
    2. Dynamic delta + query-specific Ontology/3-hop CTE facts/BrainVault hits are wrapped in
       `<forkmind_memory>...</forkmind_memory>` and prepended ONLY to the last `user` message.
    """
    out_messages = _copy_messages(messages)
    meta: dict[str, Any] = {
        "stable_prefix_bytes": 0,
        "dynamic_context_bytes": 0,
        "facts_injected": 0,
        "vault_hits": 0,
        "as_of": None,
        "easymem": None,
    }
    if not include_memory:
        return out_messages, meta

    # 1. Fixed stable prefix -> system message only
    ont_prefix = ""
    if ontology is not None:
        ont_prefix = (ontology.render_stable_prefix() or "").strip()

    skill_prefix = ""
    if skills is not None:
        skill_prefix = (skills.render_active_index(max_chars=600) or "").strip()

    stable_parts = [p for p in (ont_prefix, skill_prefix) if p]
    stable_prefix = "\n\n".join(stable_parts)
    if stable_prefix:
        meta["stable_prefix_bytes"] = len(stable_prefix.encode("utf-8"))
        sys_idx = next((i for i, m in enumerate(out_messages) if m.get("role") == "system"), None)
        if sys_idx is not None:
            existing_content = out_messages[sys_idx].get("content")
            if isinstance(existing_content, list):
                prefix_text = f"\n\n{stable_prefix}" if existing_content else stable_prefix
                out_messages[sys_idx]["content"] = list(existing_content) + [
                    {"type": "text", "text": prefix_text}
                ]
            else:
                existing_str = str(existing_content or "")
                out_messages[sys_idx]["content"] = (
                    f"{existing_str}\n\n{stable_prefix}" if existing_str else stable_prefix
                )
        else:
            out_messages.insert(0, {"role": "system", "content": stable_prefix})

    # 2. Dynamic delta + Ontology / 3-hop CTE / Vault retrieval -> last user message only
    last_user_idx: Optional[int] = None
    for idx in range(len(out_messages) - 1, -1, -1):
        if out_messages[idx].get("role") == "user":
            last_user_idx = idx
            break

    if last_user_idx is None:
        return out_messages, meta

    user_text = _extract_message_text(out_messages[last_user_idx].get("content")).strip()
    as_of = _detect_as_of_date(user_text)
    meta["as_of"] = as_of

    candidate_lines: list[tuple[str, str]] = []
    if as_of:
        candidate_lines.append(("header", f"as_of: {as_of}"))

    # EasyMem: lightweight semantic router + dual-view verbatim/human-anchor retrieval + symbolic verifier
    if easymem is not None and user_text:
        em_lines, em_meta = easymem.build_memory_lines(user_text, top_k=4)
        meta["easymem"] = em_meta
        for kind, line in em_lines:
            candidate_lines.append((kind, line))

    # Ontology search + 3-hop inferred facts
    if ontology is not None and user_text:
        ont_hits = ontology.search(user_text, top_k=3, as_of=as_of) or []
        seen_fact_keys: set[tuple[str, str, str, str]] = set()
        collected_facts: list[dict[str, Any]] = []

        for hit in ont_hits:
            eid = str(hit.get("id") or "")
            ename = re.sub(r"\s+", " ", str(hit.get("name") or eid)).strip()
            eclass = str(hit.get("class_name") or "Entity")
            esum = re.sub(r"\s+", " ", str(hit.get("summary") or "")).strip()
            if len(esum) > 100:
                esum = esum[:97] + "..."
            suffix = f": {esum}" if esum else ""
            candidate_lines.append(("entity", f"- entity [[{eid}]] ({eclass}) {ename}{suffix}"))

            if eid:
                subj_facts = ontology.query_facts(
                    subject_id=eid, as_of=as_of, include_inferred=True, max_hops=3
                ) or []
                obj_facts = ontology.query_facts(
                    object_id=eid, as_of=as_of, include_inferred=True, max_hops=3
                ) or []
                for fact in subj_facts + obj_facts:
                    fkey = (
                        str(fact.get("subject_id") or ""),
                        str(fact.get("relation") or ""),
                        str(fact.get("object_id") or ""),
                        str(fact.get("object_literal") or ""),
                    )
                    if fkey not in seen_fact_keys:
                        seen_fact_keys.add(fkey)
                        collected_facts.append(fact)

        # Keep direct facts and 2-3 hop inferred facts ordered deterministically
        collected_facts.sort(
            key=lambda f: (
                1 if f.get("inferred") else 0,
                int(f.get("hop") or 1),
                -float(f.get("confidence") or 0.0),
                int(f.get("id") or 0),
            )
        )
        for fact in collected_facts[:16]:
            candidate_lines.append(("fact", _format_fact_line(fact)))

    # BrainVault search (skip on historical as_of queries so current vault snapshots never contradict past truth)
    if vault is not None and user_text and not as_of:
        vault_hits = vault.search_notes(user_text, top_k=2) or []
        for note in vault_hits:
            slug = str(note.get("slug") or "")
            cat = str(note.get("category") or "note")
            tstate = str(note.get("truth_state") or "observed")
            snippet = re.sub(r"\s+", " ", str(note.get("snippet") or "")).strip()
            if len(snippet) > 140:
                snippet = snippet[:137] + "..."
            candidate_lines.append(("vault", f"- note [[{slug}]] ({cat}/{tstate}): {snippet}"))

    # Compact dynamic ontology delta (skip on historical as_of queries)
    if ontology is not None and not as_of:
        dyn_delta = (ontology.render_dynamic_delta(max_bytes=512) or "").strip()
        if dyn_delta:
            for dline in dyn_delta.splitlines():
                candidate_lines.append(("delta", dline))

    memory_block, facts_injected, vault_hits_count = _pack_dynamic_memory_block(
        candidate_lines, max_dynamic_bytes=max_dynamic_bytes
    )
    if memory_block:
        meta["dynamic_context_bytes"] = len(memory_block.encode("utf-8"))
        meta["facts_injected"] = facts_injected
        meta["vault_hits"] = vault_hits_count

        orig_content = out_messages[last_user_idx].get("content")
        if isinstance(orig_content, list):
            out_messages[last_user_idx]["content"] = [
                {"type": "text", "text": memory_block + "\n\n"}
            ] + list(orig_content)
        else:
            orig_str = str(orig_content or "")
            out_messages[last_user_idx]["content"] = (
                f"{memory_block}\n\n{orig_str}" if orig_str else memory_block
            )

    return out_messages, meta
