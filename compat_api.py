#!/usr/bin/env python3
"""ForkMind v1.5 Protocol Compatibility Layer:
  - Anthropic Messages API (`POST /v1/messages`) — Claude Code / Anthropic SDK compatible
  - OpenAI Responses API (`POST /v1/responses`) — OpenAI Responses SDK compatible
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Any, Optional


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for blk in content:
            if isinstance(blk, str):
                parts.append(blk)
            elif isinstance(blk, dict):
                btype = blk.get("type", "")
                if btype in ("text", "input_text", "output_text"):
                    parts.append(str(blk.get("text", "")))
                elif btype == "tool_result":
                    parts.append(f"[Tool Result: {blk.get('tool_use_id', 'tool')}]\n{_flatten_content(blk.get('content', ''))}")
                elif btype == "tool_use":
                    parts.append(
                        f"<tool_call>{json.dumps({'name': blk.get('name', ''), 'arguments': blk.get('input', {})}, ensure_ascii=False)}</tool_call>"
                    )
        return "\n".join(p for p in parts if p)
    return str(content or "")


def anthropic_to_openai_request(body: dict, default_model: str) -> dict:
    """Convert an Anthropic `/v1/messages` request into an internal OpenAI-compatible request dict."""
    messages: list[dict] = []
    sys_raw = body.get("system")
    if sys_raw:
        sys_txt = _flatten_content(sys_raw)
        if sys_txt:
            messages.append({"role": "system", "content": sys_txt})

    for m in body.get("messages", []):
        role = m.get("role", "user")
        content = _flatten_content(m.get("content", ""))
        messages.append({"role": role, "content": content})

    tools = None
    if body.get("tools"):
        tools = []
        for t in body["tools"]:
            tools.append({
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
                },
            })

    tool_choice = None
    tc = body.get("tool_choice")
    if isinstance(tc, dict):
        tct = tc.get("type", "auto")
        if tct == "any":
            tool_choice = "required"
        elif tct == "tool" and tc.get("name"):
            tool_choice = {"type": "function", "function": {"name": tc["name"]}}
        else:
            tool_choice = "auto"

    thinking = body.get("thinking")
    effort = "low" if (isinstance(thinking, dict) and thinking.get("type") == "enabled") else "none"

    return {
        "model": body.get("model") or default_model,
        "messages": messages,
        "tools": tools,
        "tool_choice": tool_choice,
        "max_tokens": int(body.get("max_tokens", 1024)),
        "temperature": float(body.get("temperature", 0.0)),
        "top_p": float(body.get("top_p", 0.95)),
        "stream": bool(body.get("stream", False)),
        "reasoning_effort": effort,
    }


def openai_to_anthropic_response(
    model_id: str,
    text: Optional[str],
    reasoning: str,
    tool_calls: list[dict],
    prompt_tokens: int,
    comp_tokens: int,
    cached_tokens: int,
) -> dict:
    """Build a spec-compliant Anthropic `/v1/messages` JSON response."""
    blocks: list[dict] = []
    if reasoning:
        blocks.append({"type": "thinking", "thinking": reasoning})
    if text:
        blocks.append({"type": "text", "text": text})
    for tc in tool_calls:
        fn = tc.get("function", {})
        raw_args = fn.get("arguments", "{}")
        try:
            inp = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except Exception:
            inp = {"raw": raw_args}
        blocks.append({
            "type": "tool_use",
            "id": tc.get("id", f"toolu_{uuid.uuid4().hex[:12]}"),
            "name": fn.get("name", ""),
            "input": inp if isinstance(inp, dict) else {"value": inp},
        })
    if not blocks:
        blocks.append({"type": "text", "text": ""})

    return {
        "id": f"msg_{uuid.uuid4().hex[:16]}",
        "type": "message",
        "role": "assistant",
        "model": model_id,
        "content": blocks,
        "stop_reason": "tool_use" if tool_calls else "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": prompt_tokens,
            "output_tokens": comp_tokens,
            "cache_read_input_tokens": cached_tokens,
        },
    }


def responses_to_openai_request(body: dict, default_model: str) -> dict:
    """Convert an OpenAI `/v1/responses` request into an internal chat request dict."""
    messages: list[dict] = []
    if body.get("instructions"):
        messages.append({"role": "system", "content": str(body["instructions"])})

    inp = body.get("input")
    if isinstance(inp, str):
        messages.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        for item in inp:
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
            elif isinstance(item, dict):
                if item.get("type") == "function_call_output":
                    messages.append({
                        "role": "tool",
                        "tool_call_id": item.get("call_id", "call"),
                        "content": str(item.get("output", "")),
                    })
                else:
                    role = item.get("role", "user")
                    messages.append({"role": role, "content": _flatten_content(item.get("content", ""))})

    tools = None
    if body.get("tools"):
        tools = []
        for t in body["tools"]:
            if t.get("type") == "function":
                fn = t.get("function") or t
                tools.append({
                    "type": "function",
                    "function": {
                        "name": fn.get("name", ""),
                        "description": fn.get("description", ""),
                        "parameters": fn.get("parameters", {}),
                    },
                })

    response_format = None
    txt_cfg = body.get("text")
    if isinstance(txt_cfg, dict) and isinstance(txt_cfg.get("format"), dict):
        fmt = txt_cfg["format"]
        ftype = fmt.get("type", "")
        if ftype == "json_object":
            response_format = {"type": "json_object"}
        elif ftype == "json_schema":
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": fmt.get("name", "schema"),
                    "schema": fmt.get("schema", {}),
                },
            }

    reas = body.get("reasoning")
    effort = str(reas.get("effort", "none")) if isinstance(reas, dict) else "none"

    return {
        "model": body.get("model") or default_model,
        "messages": messages,
        "tools": tools,
        "tool_choice": body.get("tool_choice"),
        "response_format": response_format,
        "max_tokens": int(body.get("max_output_tokens") or body.get("max_tokens") or 1024),
        "temperature": float(body.get("temperature", 0.0)),
        "top_p": float(body.get("top_p", 0.95)),
        "stream": bool(body.get("stream", False)),
        "reasoning_effort": effort,
    }


def openai_to_responses_response(
    model_id: str,
    text: Optional[str],
    tool_calls: list[dict],
    prompt_tokens: int,
    comp_tokens: int,
    cached_tokens: int,
    meta: dict,
) -> dict:
    """Build a spec-compliant OpenAI `/v1/responses` JSON response."""
    output_items: list[dict] = []
    if text:
        output_items.append({
            "id": f"msg_{uuid.uuid4().hex[:12]}",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        })
    for tc in tool_calls:
        fn = tc.get("function", {})
        output_items.append({
            "id": f"fc_{uuid.uuid4().hex[:12]}",
            "type": "function_call",
            "status": "completed",
            "call_id": tc.get("id", f"call_{uuid.uuid4().hex[:12]}"),
            "name": fn.get("name", ""),
            "arguments": fn.get("arguments", "{}"),
        })

    return {
        "id": f"resp_{uuid.uuid4().hex[:16]}",
        "object": "response",
        "created_at": int(time.time()),
        "status": "completed",
        "model": model_id,
        "output": output_items,
        "output_text": text or "",
        "usage": {
            "input_tokens": prompt_tokens,
            "output_tokens": comp_tokens,
            "total_tokens": prompt_tokens + comp_tokens,
            "input_tokens_details": {"cached_tokens": cached_tokens},
        },
        "forkmind_meta": meta,
    }
