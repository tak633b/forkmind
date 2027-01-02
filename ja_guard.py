#!/usr/bin/env python3
"""ForkMind Qwen4-Only Japanese Purity Guard with 0.8B Decision Model (`ja_guard.py`).

Activates automatically ONLY for Qwen4 models (`is_qwen4_model(model_id)`).
Two-stage low-overhead pipeline:
  1. Fast deterministic scanner (<0.2ms): ignores code blocks / inline code / URLs and flags
     suspicious stray Latin words, non-JIS (Simplified Chinese) Hanzi, or Hangul in Japanese prose.
  2. Lightweight 0.8B Decision Model (e.g. `Qwen3.5-0.8B-4bit`, ~480MB, via local MLX or
     OpenAI-compatible endpoint): judges whether flagged Latin words are legitimate technical
     terms / proper nouns (`OK`) or unnatural foreign-language leakage (`LEAK`), and triggers
     targeted regeneration with an explicit ban list (up to `max_retries=2`).
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.request
from typing import Any, Callable, Optional

_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_URL_RE = re.compile(r"https?://\S+")
_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_LATIN_WORD_RE = re.compile(r"\b[A-Za-z]{2,}\b")
_HANGUL_RE = re.compile(r"[\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]")
_JA_CHAR_RE = re.compile(r"[\u3040-\u30ff]")

# Common acronyms / tech terms that never need a 0.8B roundtrip when clearly benign
_SAFE_LATIN_ALLOWLIST: frozenset[str] = frozenset({
    "ai", "api", "cpu", "gpu", "ram", "rom", "ssd", "hdd", "usb", "url", "http", "https",
    "json", "html", "css", "sql", "csv", "pdf", "png", "jpg", "jpeg", "gif", "mp4",
    "mac", "macos", "ios", "ipad", "iphone", "apple", "silicon", "mlx", "omlx", "gguf",
    "python", "rust", "git", "github", "linux", "windows", "docker", "ssh", "vpn",
    "tailscale", "wifi", "wi", "fi", "bluetooth", "ok", "ng", "pc", "os", "ui", "ux",
    "sns", "line", "qr", "id", "ip", "gb", "mb", "kb", "tb", "ms", "ghz", "mhz", "fps",
    "llm", "rag", "kv", "moe", "mtp", "dflash", "forkmind", "qwen", "glimmer",
})

DECISION_SYSTEM_PROMPT = (
    "あなたは日本語文章の品質チェッカーです。"
    "与えられた日本語の文章と、検出された英単語・漢字リストを見て、"
    "それが「文脈上自然な固有名詞・専門用語のみ」なら `OK`、"
    "日本語で書くべき箇所に英語や中国語が不自然に混入していれば `LEAK` とだけ1語で答えてください。"
)


def is_qwen4_model(model_id: str) -> bool:
    """Enable JA purity guard automatically ONLY for Qwen4-family models."""
    low = (model_id or "").lower()
    return ("qwen4" in low) or ("qwen-4" in low) or ("qwen_4" in low)


def _strip_non_prose(text: str) -> str:
    clean = _THINK_RE.sub("", text or "")
    clean = _CODE_BLOCK_RE.sub(" ", clean)
    clean = _INLINE_CODE_RE.sub(" ", clean)
    clean = _URL_RE.sub(" ", clean)
    return clean.strip()


def scan_ja_leak(text: str, user_prompt: str = "") -> dict[str, Any]:
    """Fast deterministic scan (<0.2ms) for stray foreign words/characters in Japanese prose."""
    prose = _strip_non_prose(text)
    if not prose or not _JA_CHAR_RE.search(prose):
        return {
            "is_japanese": False,
            "suspect": False,
            "hard_leak": False,
            "en_suspects": [],
            "zh_chars": [],
            "ko_chars": [],
        }

    # Words already present in the user's prompt are allowed in the reply
    prompt_latin = {w.lower() for w in _LATIN_WORD_RE.findall(user_prompt or "")}

    en_suspects: list[str] = []
    seen_en: set[str] = set()
    for w in _LATIN_WORD_RE.findall(prose):
        lw = w.lower()
        if lw in _SAFE_LATIN_ALLOWLIST or lw in prompt_latin or lw in seen_en:
            continue
        seen_en.add(lw)
        en_suspects.append(w)

    zh_chars: list[str] = []
    seen_zh: set[str] = set()
    for ch in prose:
        o = ord(ch)
        if (0x3400 <= o <= 0x4DBF) or (0x4E00 <= o <= 0x9FFF) or (0xF900 <= o <= 0xFAFF):
            try:
                ch.encode("cp932")
            except UnicodeEncodeError:
                if ch not in seen_zh and ch not in (user_prompt or ""):
                    seen_zh.add(ch)
                    zh_chars.append(ch)

    ko_chars = list(dict.fromkeys(_HANGUL_RE.findall(prose)))
    hard_leak = bool(zh_chars or ko_chars)
    suspect = hard_leak or bool(en_suspects)

    return {
        "is_japanese": True,
        "suspect": suspect,
        "hard_leak": hard_leak,
        "en_suspects": en_suspects[:10],
        "zh_chars": zh_chars[:10],
        "ko_chars": ko_chars[:10],
    }


class Qwen4JapaneseGuard:
    """0.8B-backed decision guard + targeted regeneration controller for Qwen4."""

    def __init__(
        self,
        *,
        decision_model_path: Optional[str] = None,
        decision_api_url: Optional[str] = None,
        decision_api_model: str = "Qwen3.5-0.8B-4bit",
        decision_api_key: str = "",
        max_retries: int = 2,
    ) -> None:
        self.decision_model_path = decision_model_path
        self.decision_api_url = (decision_api_url or "").rstrip("/")
        self.decision_api_model = decision_api_model
        self.decision_api_key = decision_api_key
        self.max_retries = max(0, int(max_retries))
        self._lock = threading.Lock()
        self._mlx_model = None
        self._mlx_tok = None
        self._load_failed = False
        self.stats: dict[str, int] = {
            "checked": 0,
            "fast_pass": 0,
            "decision_calls": 0,
            "decision_ok": 0,
            "decision_leak": 0,
            "hard_leaks": 0,
            "regenerations": 0,
            "resolved": 0,
        }

    def _ensure_local_08b(self) -> bool:
        if self._mlx_model is not None:
            return True
        if self._load_failed or not self.decision_model_path:
            return False
        with self._lock:
            if self._mlx_model is not None:
                return True
            try:
                import mlx_lm
                self._mlx_model, self._mlx_tok = mlx_lm.load(self.decision_model_path)
                return True
            except Exception:
                self._load_failed = True
                return False

    def _ask_decision_model(self, prose: str, scan: dict[str, Any]) -> str:
        """Ask the 0.8B decision model to classify flagged Latin words as OK or LEAK."""
        self.stats["decision_calls"] += 1
        excerpt = prose[:400]
        flagged = ", ".join(scan["en_suspects"][:8])
        user_msg = (
            f"検出された英単語: [{flagged}]\n"
            f"文章:\n{excerpt}\n\n"
            "不自然な英語混入なら LEAK、固有名詞・技術用語として自然なら OK と1語だけ答えてください。"
        )

        # 1. Local in-process MLX 0.8B model (fastest: ~30-80ms!)
        if self._ensure_local_08b():
            try:
                import mlx_lm
                msgs = [
                    {"role": "system", "content": DECISION_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ]
                try:
                    prompt = self._mlx_tok.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    prompt = self._mlx_tok.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
                out = mlx_lm.generate(
                    self._mlx_model, self._mlx_tok, prompt=prompt, max_tokens=8, verbose=False
                )
                return "OK" if "OK" in out.upper() and "LEAK" not in out.upper() else "LEAK"
            except Exception:
                pass

        # 2. Optional HTTP OpenAI-compatible 0.8B endpoint (e.g. oMLX Qwen3.5-0.8B-4bit)
        if self.decision_api_url:
            try:
                payload = {
                    "model": self.decision_api_model,
                    "messages": [
                        {"role": "system", "content": DECISION_SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                headers = {"Content-Type": "application/json"}
                if self.decision_api_key:
                    headers["Authorization"] = f"Bearer {self.decision_api_key}"
                req = urllib.request.Request(
                    f"{self.decision_api_url}/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                )
                with urllib.request.urlopen(req, timeout=8.0) as r:
                    d = json.loads(r.read().decode("utf-8"))
                out = str((d.get("choices") or [{}])[0].get("message", {}).get("content") or "")
                return "OK" if "OK" in out.upper() and "LEAK" not in out.upper() else "LEAK"
            except Exception:
                pass

        # Conservative fallback if 0.8B model unavailable: treat non-allowlisted Latin in prose as LEAK
        return "LEAK"

    def evaluate(self, text: str, user_prompt: str = "") -> dict[str, Any]:
        """Return {'verdict': 'OK'|'LEAK', 'scan': ..., 'elapsed_ms': ...}."""
        t0 = time.perf_counter()
        self.stats["checked"] += 1
        scan = scan_ja_leak(text, user_prompt=user_prompt)

        if not scan["suspect"]:
            self.stats["fast_pass"] += 1
            return {"verdict": "OK", "reason": "clean", "scan": scan, "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2)}

        if scan["hard_leak"]:
            self.stats["hard_leaks"] += 1
            return {"verdict": "LEAK", "reason": "non_jis_or_hangul", "scan": scan, "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2)}

        # Only ambiguous Latin words hit the 0.8B decision model!
        verdict = self._ask_decision_model(_strip_non_prose(text), scan)
        if verdict == "OK":
            self.stats["decision_ok"] += 1
        else:
            self.stats["decision_leak"] += 1
        return {"verdict": verdict, "reason": "decision_08b", "scan": scan, "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2)}

    def build_regeneration_instruction(self, scan: dict[str, Any]) -> str:
        parts: list[str] = []
        if scan.get("en_suspects"):
            parts.append("英単語・アルファベット")
        if scan.get("zh_chars"):
            parts.append("中国語の簡体字・非JIS漢字")
        if scan.get("ko_chars"):
            parts.append("韓国語")
        kinds = "・".join(parts) or "外国語"
        return (
            f"前回の回答に不自然な{kinds}が混入していました。"
            "英単語・アルファベット・簡体字は1文字も使わず、100%自然で美しい日本語（ひらがな・カタカナ・日本の常用漢字）だけで書き直してください。"
            "前置き・謝罪・英語での説明は一切書かず、日本語の本文だけを出力してください。"
        )

    def guard_and_regenerate(
        self,
        *,
        model_id: str,
        user_prompt: str,
        initial_text: str,
        regenerate_fn: Callable[[str], str],
    ) -> tuple[str, dict[str, Any]]:
        """Run Qwen4-only guard; if LEAK detected, regenerate up to `max_retries` times."""
        if not is_qwen4_model(model_id):
            return initial_text, {"active": False, "verdict": "SKIP_NON_QWEN4"}

        cur_text = initial_text
        ev = self.evaluate(cur_text, user_prompt=user_prompt)
        retries = 0
        while ev["verdict"] == "LEAK" and retries < self.max_retries:
            retries += 1
            self.stats["regenerations"] += 1
            instr = self.build_regeneration_instruction(ev["scan"])
            cand = regenerate_fn(instr)
            if cand and cand.strip():
                cur_text = cand.strip()
            ev = self.evaluate(cur_text, user_prompt=user_prompt)
            if ev["verdict"] == "OK":
                self.stats["resolved"] += 1
                break

        return cur_text, {
            "active": True,
            "verdict": ev["verdict"],
            "retries": retries,
            "reason": ev.get("reason"),
            "elapsed_ms": ev.get("elapsed_ms"),
            "remaining_leaks": {
                "en": ev["scan"]["en_suspects"],
                "zh": ev["scan"]["zh_chars"],
                "ko": ev["scan"]["ko_chars"],
            },
        }
