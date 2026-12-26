#!/usr/bin/env python3
"""ForkMind v1.0 Multi-Model Auto-Detection & Chat Profile Layer.

Automatically adapts prompt formatting, thinking channel handling, EOS detection,
and optional accelerator compatibility (DFlash-2 draft, Zero-Copy Engram) for ANY
Apple Silicon MLX model (Glimmer, Qwen, Llama, Gemma, DeepSeek, Dory, etc.).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Optional


def _strip_thinking(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "to=user" in text:
        text = text.split("to=user", 1)[1]
    return text.strip()


@dataclass
class ModelProfile:
    family: str                   # "glimmer" | "qwen" | "llama" | "gemma" | "deepseek" | "generic"
    model_type: str
    hidden_size: int
    vocab_size: int
    default_served_name: str
    uses_glimmer_channels: bool   # True only for Glimmer `to=user<|message|>` / `to=self<|message|>`
    supports_enable_thinking: bool
    eos_token_ids: set[int]


def _get_hidden_size(model: Any) -> int:
    args = getattr(model, "args", None)
    for attr in ("hidden_size", "n_embd", "d_model"):
        v = getattr(args, attr, None)
        if v is not None:
            return int(v)
    tc = getattr(args, "text_config", None)
    if isinstance(tc, dict) and "hidden_size" in tc:
        return int(tc["hidden_size"])
    return 0


def _get_vocab_size(model: Any, tok: Any) -> int:
    args = getattr(model, "args", None)
    v = getattr(args, "vocab_size", None)
    if v is not None:
        return int(v)
    tc = getattr(args, "text_config", None)
    if isinstance(tc, dict) and "vocab_size" in tc:
        return int(tc["vocab_size"])
    return int(getattr(tok, "vocab_size", 0) or 0)


def detect_model_profile(model: Any, tok: Any, model_dir: str) -> ModelProfile:
    args = getattr(model, "args", None)
    model_type = str(getattr(args, "model_type", "unknown") or "unknown").lower()
    dir_lower = os.path.basename(model_dir.rstrip("/")).lower()

    # Probe chat template once to detect Glimmer channel syntax & enable_thinking support
    uses_glimmer = False
    supports_et = False
    sample_msgs = [{"role": "user", "content": "hi"}]
    try:
        rendered = tok.apply_chat_template(sample_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        supports_et = True
    except TypeError:
        try:
            rendered = tok.apply_chat_template(sample_msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            rendered = ""
    except Exception:
        rendered = ""

    if rendered.endswith("<|start|>assistant") or "glimmer" in model_type or "glimmer" in dir_lower:
        uses_glimmer = rendered.endswith("<|start|>assistant")
        family = "glimmer"
    elif "qwen" in model_type or "qwen" in dir_lower:
        family = "qwen"
    elif "gemma" in model_type or "gemma" in dir_lower:
        family = "gemma"
    elif "llama" in model_type or "llama" in dir_lower:
        family = "llama"
    elif "deepseek" in model_type or "deepseek" in dir_lower:
        family = "deepseek"
    elif "dory" in model_type or "dory" in dir_lower:
        family = "dory"
    else:
        family = "generic"

    eos_ids: set[int] = set()
    arg_eos = getattr(args, "eos_token_id", None)
    if isinstance(arg_eos, int):
        eos_ids.add(arg_eos)
    elif isinstance(arg_eos, (list, tuple, set)):
        eos_ids.update(int(x) for x in arg_eos)
    if hasattr(tok, "eos_token_ids") and tok.eos_token_ids:
        eos_ids.update(int(x) for x in tok.eos_token_ids)
    if getattr(tok, "eos_token_id", None) is not None:
        eos_ids.add(int(tok.eos_token_id))
    for special_stop in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|return|>", "<|end|>"):
        try:
            tid = tok.convert_tokens_to_ids(special_stop)
            if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", -1):
                eos_ids.add(tid)
        except Exception:
            pass
    if not eos_ids:
        eos_ids.add(2)

    if family == "glimmer":
        default_name = "muse-glimmer-1.5-30b"
    else:
        default_name = os.path.basename(model_dir.rstrip("/")) or "forkmind-model"

    return ModelProfile(
        family=family,
        model_type=model_type,
        hidden_size=_get_hidden_size(model),
        vocab_size=_get_vocab_size(model, tok),
        default_served_name=default_name,
        uses_glimmer_channels=uses_glimmer,
        supports_enable_thinking=supports_et,
        eos_token_ids=eos_ids,
    )


def format_chat_with_boundary(
    tok: Any,
    profile: ModelProfile,
    messages: list[dict],
    enable_think: bool = False,
) -> tuple[list[int], int]:
    """Model-agnostic chat template rendering + exact system-prompt token boundary detection."""
    def _apply(msgs: list[dict]) -> str:
        if profile.supports_enable_thinking:
            try:
                return tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_think
                )
            except TypeError:
                pass
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            # Raw fallback for tokenizers without a chat_template
            parts = []
            for m in msgs:
                parts.append(f"{m.get('role', 'user')}: {m.get('content', '')}")
            parts.append("assistant:")
            return "\n".join(parts)

    full = _apply(messages)
    if profile.uses_glimmer_channels and full.endswith("<|start|>assistant"):
        full += " to=self<|message|>" if enable_think else " to=user<|message|>"
    full_ids = list(tok.encode(full, add_special_tokens=False))

    sys_boundary = 0
    if messages and messages[0].get("role") == "system":
        dummy = _apply([messages[0], {"role": "user", "content": "__FORKMIND_SPLIT__"}])
        idx = dummy.find("__FORKMIND_SPLIT__")
        if idx > 0 and full.startswith(dummy[:idx]):
            sys_boundary = len(tok.encode(full[:idx], add_special_tokens=False))
    return full_ids, sys_boundary


def clean_model_output(text: str, profile: ModelProfile, keep_thinking: bool = False) -> tuple[str, str]:
    """Model-agnostic reasoning/answer splitter."""
    reasoning = ""
    if profile.uses_glimmer_channels and keep_thinking and "to=user" in text:
        parts = text.split("to=user", 1)
        reasoning = re.sub(r"^(?:to=self\s*)", "", parts[0]).strip()
        ans = parts[1].strip()
        return ans, reasoning

    m = re.search(r"<think>(.*?)</think>", text, flags=re.S)
    if m:
        reasoning = m.group(1).strip()
        ans = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    else:
        ans = _strip_thinking(text)
    ans = re.sub(r"^(?:to=\w+\s*|<\|[^|]+\|>\s*)+", "", ans).strip()
    return ans, (reasoning if keep_thinking else "")
