#!/usr/bin/env python3
"""Ask one endpoint one real coding question and check that its thinking setting took effect.

A setting that is silently ignored makes every council answer time out, so this is meant to be run
once per model before a long benchmark: `python cli.py doctor --think-url http://127.0.0.1:18943/v1 --think-expect off`.
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.request
from typing import Any, Optional

from rescue import PeerOracleClient, failure_reason

# About as long as a BigCodeBench-Hard task: a trivial question would pass even with thinking left on.
QUESTION = (
    "Write a Python function `summarize_log(path)` that reads a log file whose lines look like "
    "'LEVEL: [YYYY-MM-DD HH:MM:SS] - message'. Return a dict that maps each LEVEL to a dict with the number of lines, "
    "the first and last timestamp as datetime objects, and the three most common messages. Skip blank lines, raise "
    "ValueError for a malformed line or an invalid timestamp, and raise FileNotFoundError if the file does not exist."
    "\n\nReturn ONLY a single self-contained ```python ... ``` code block."
)
_THINK_TAG = re.compile(r"<think>(.*?)(?:</think>|$)", re.S)


def split_thinking(message: dict[str, Any]) -> tuple[str, str]:
    """Return `(thinking, answer)`; thinking may be a separate field or inside `<think>` tags."""
    content = message.get("content") or ""
    thinking = message.get("reasoning_content") or message.get("reasoning") or ""
    inline = "".join(_THINK_TAG.findall(content))
    return (thinking + inline).strip(), _THINK_TAG.sub("", content).strip()


def _stream(client: PeerOracleClient, payload: dict, out: dict[str, Any]) -> None:
    req = urllib.request.Request(
        f"{client.base_url}/chat/completions", data=json.dumps(payload).encode("utf-8"), headers=client._headers(), method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=client.timeout_sec) as resp:
            out["response"] = resp
            if "text/event-stream" not in (resp.headers.get("Content-Type") or ""):
                choice = json.loads(resp.read())["choices"][0]
                msg = choice["message"]
                out["content"], out["finish"] = msg.get("content") or "", choice.get("finish_reason")
                out["reasoning"] = msg.get("reasoning_content") or msg.get("reasoning") or ""
                return
            for raw in resp:
                if out.get("stop"):
                    return
                line = raw.strip()
                if not line.startswith(b"data:") or line.endswith(b"[DONE]"):
                    continue
                for choice in json.loads(line[5:]).get("choices") or []:
                    delta = choice.get("delta") or {}
                    out["content"] += delta.get("content") or ""
                    out["reasoning"] += delta.get("reasoning_content") or delta.get("reasoning") or ""
                    out["finish"] = choice.get("finish_reason") or out["finish"]
    except Exception as e:
        out["error"] = failure_reason(e)


def check_thinking(
    url: str,
    model: Optional[str] = None,
    expect: str = "any",
    max_think_chars: int = 2000,
    limit_sec: float = 70.0,
    reasoning_effort: str = "none",
    extra_body: Optional[dict] = None,
    max_tokens: int = 1536,
) -> dict[str, Any]:
    if expect not in ("off", "short", "any"):
        raise ValueError(f"unknown expectation: {expect}")
    client = PeerOracleClient(url, model_id=model, timeout_sec=limit_sec, extra_body=extra_body)
    payload = {
        "model": client.model_id,
        "messages": [{"role": "user", "content": QUESTION}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": reasoning_effort,
        **client.extra_body,
        "stream": True,  # so that a timeout still shows how much of the time went into thinking
    }
    out: dict[str, Any] = {"content": "", "reasoning": "", "finish": None, "error": None}
    t0 = time.perf_counter()
    worker = threading.Thread(target=_stream, args=(client, payload, out), daemon=True)
    worker.start()
    worker.join(limit_sec)
    timed_out = worker.is_alive()
    sec = time.perf_counter() - t0
    if timed_out:
        out["stop"] = True
        worker.join(2.0)
    thinking, answer = split_thinking({"content": out["content"], "reasoning_content": out["reasoning"]})

    problems = []
    if timed_out or out["error"] == "timeout":
        problems.append(f"no complete answer within {limit_sec:g} s")
    elif out["error"]:
        problems.append(f"request failed: {out['error']}")
    elif not answer:
        problems.append("the answer is empty")
    if expect == "off" and thinking:
        problems.append("thinking is still on")
    if expect == "short" and len(thinking) > max_think_chars:
        problems.append(f"thinking is longer than {max_think_chars} characters")
    return {
        "ok": not problems, "problems": problems, "model": client.model_id, "expect": expect, "sec": round(sec, 1),
        "think_chars": len(thinking), "answer_chars": len(answer), "finish_reason": out["finish"],
    }


def format_report(r: dict[str, Any]) -> str:
    lines = [
        f"Model        : {r['model']}",
        f"Thinking     : {r['think_chars']} chars (expected: {r['expect']})",
        f"Answer       : {r['answer_chars']} chars (finish_reason={r['finish_reason']}, {r['sec']} s)",
        f"Result       : {'OK' if r['ok'] else 'NG - ' + '; '.join(r['problems'])}",
    ]
    if not r["ok"]:
        lines.append("See docs/thinking-settings.md for the setting each model and engine needs.")
    return "\n".join(lines)
