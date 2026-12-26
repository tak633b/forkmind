#!/usr/bin/env python3
"""ForkMind v1.2 OpenAI-Compatible Function Calling (`tools`) & Structured Outputs (`response_format`).

Model-agnostic implementation supporting:
  - `tools` + `tool_choice` ("auto" | "required" | "none" | {"type":"function","function":{"name":...}})
  - `role: "tool"` message normalization
  - Exact OpenAI `tool_calls` extraction & formatting (`finish_reason: "tool_calls"`)
  - `response_format`: `{"type": "json_object"}` and `{"type": "json_schema", "json_schema": {...}}`
    with deterministic JSON extraction & schema validation
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any, Optional


def prepare_messages_for_tools_and_schema(
    messages: list[dict],
    tools: Optional[list[dict]] = None,
    tool_choice: Any = None,
    response_format: Optional[dict] = None,
) -> list[dict]:
    """Return a clean copy of `messages` with tool definitions / JSON schema constraints injected."""
    out: list[dict] = []
    for m in messages:
        role = m.get("role", "user")
        if role == "tool":
            name = m.get("name") or m.get("tool_call_id") or "tool"
            content = m.get("content", "")
            out.append({"role": "user", "content": f"[Tool Result: {name}]\n{content}"})
        elif role == "assistant" and m.get("tool_calls") and not m.get("content"):
            calls_txt = "\n".join(
                f"<tool_call>{json.dumps({'name': tc['function']['name'], 'arguments': tc['function'].get('arguments', '{}')}, ensure_ascii=False)}</tool_call>"
                for tc in m["tool_calls"]
            )
            out.append({"role": "assistant", "content": calls_txt})
        else:
            out.append({"role": role, "content": m.get("content") or ""})

    directives: list[str] = []

    if tools and tool_choice != "none":
        tool_specs = []
        for t in tools:
            fn = t.get("function", t)
            tool_specs.append({
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {}),
            })
        tc_note = ""
        if tool_choice == "required":
            tc_note = "You MUST call at least one of the tools above."
        elif isinstance(tool_choice, dict):
            forced_name = tool_choice.get("function", {}).get("name") or tool_choice.get("name")
            if forced_name:
                tc_note = f"You MUST call the tool named `{forced_name}`."
        directives.append(
            "You have access to the following tools:\n"
            f"{json.dumps(tool_specs, ensure_ascii=False)}\n"
            "When calling a tool, output ONLY one or more blocks in this exact format:\n"
            "<tool_call>{\"name\": \"tool_name\", \"arguments\": {\"arg\": \"value\"}}</tool_call>\n"
            f"{tc_note}".strip()
        )

    if isinstance(response_format, dict):
        rf_type = response_format.get("type", "")
        if rf_type == "json_object":
            directives.append(
                "Output ONLY a single valid JSON object. Do not include markdown fences, explanations, or extra text."
            )
        elif rf_type == "json_schema":
            js = response_format.get("json_schema", {})
            schema = js.get("schema", {})
            directives.append(
                "Output ONLY a single valid JSON object strictly conforming to this JSON Schema "
                "(no markdown fences, no extra text):\n"
                f"{json.dumps(schema, ensure_ascii=False)}"
            )

    if directives:
        add_txt = "\n\n".join(directives)
        if out and out[0].get("role") == "system":
            out[0] = {"role": "system", "content": out[0]["content"] + "\n\n" + add_txt}
        else:
            out.insert(0, {"role": "system", "content": add_txt})

    return out


def parse_tool_calls(text: str, tools: Optional[list[dict]] = None) -> tuple[list[dict], str]:
    """Extract OpenAI-formatted `tool_calls` from model output. Returns (tool_calls, remaining_text)."""
    if not tools:
        return [], text
    valid_names = {t.get("function", t).get("name") for t in tools}
    calls: list[dict] = []

    # 1. Explicit <tool_call>{...}</tool_call> blocks
    matches = list(re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, flags=re.S))
    for m in matches:
        try:
            obj = json.loads(m.group(1))
            name = obj.get("name")
            if name in valid_names:
                args = obj.get("arguments", {})
                args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                calls.append({
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": name, "arguments": args_str},
                })
        except Exception:
            continue
    if calls:
        rem = re.sub(r"<tool_call>\s*\{.*?\}\s*</tool_call>", "", text, flags=re.S).strip()
        return calls, rem

    # 2. Fallback: raw JSON object {"name": ..., "arguments": ...}
    stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.S).strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict) and obj.get("name") in valid_names and "arguments" in obj:
                args = obj["arguments"]
                args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                calls.append({
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": obj["name"], "arguments": args_str},
                })
                return calls, ""
        except Exception:
            pass

    return [], text


def extract_and_validate_json(text: str, response_format: Optional[dict]) -> tuple[str, bool]:
    """Extract clean JSON and validate against `response_format` (`json_object` / `json_schema`)."""
    if not isinstance(response_format, dict):
        return text, True
    rf_type = response_format.get("type", "")
    if rf_type not in ("json_object", "json_schema"):
        return text, True

    cand = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.S).strip()
    # If extra prose surrounds the JSON object, extract outermost {...}
    if not (cand.startswith("{") and cand.endswith("}")):
        i0 = cand.find("{")
        i1 = cand.rfind("}")
        if i0 >= 0 and i1 > i0:
            cand = cand[i0 : i1 + 1]

    try:
        parsed = json.loads(cand)
    except Exception:
        return text, False

    if not isinstance(parsed, dict):
        return cand, False

    if rf_type == "json_schema":
        schema = response_format.get("json_schema", {}).get("schema", {})
        req_keys = schema.get("required") or []
        for k in req_keys:
            if k not in parsed:
                return json.dumps(parsed, ensure_ascii=False), False

    return json.dumps(parsed, ensure_ascii=False), True
