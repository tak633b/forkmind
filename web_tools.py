#!/usr/bin/env python3
"""ForkMind Zero-Dependency Web Fetch & Search Tools (stdlib only).

Provides:
  - Safe URL extraction & SSRF-protected HTML/text fetching (`extract_urls`, `fetch_url`)
  - Multi-engine zero-API-key web search (`web_search`: Bing RSS -> DuckDuckGo HTML -> Wikipedia API)
  - Lightweight `<tool_call>...</tool_call>` parser for local LLM agent loops
"""
from __future__ import annotations

import html
import ipaddress
import json
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

_URL_RE = re.compile(r"https?://[^\s<>\"'「」『』【】（）()\[\]{}、。，．！？]+")
_TRAILING_PUNCT = ".,;:!?)]}」』】）〉》'\""

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>", re.IGNORECASE)
_BRACKET_CMD_RE = re.compile(r"\[\[\s*(SEARCH|FETCH)\s*:\s*([^\]]+?)\s*\]\]", re.IGNORECASE)

WEB_TOOL_SYSTEM_PROMPT = """あなたは以下のWeb機能を使えます。最新情報・ニュース・不確かな事実・外部ページの詳細が必要な場合は、推測で答えず以下のコマンドを出力してください。

利用可能なコマンド:
1. Web検索: [[SEARCH: 検索キーワード]]
2. URL取得: [[FETCH: https://example.com]]

ルール:
- Web検索やURL取得を行う時は、他の文章を一切書かずにコマンド行だけを出力してください（例: [[SEARCH: Apple M5 MacBook 最新情報]]）。
- ユーザーのメッセージに含まれるURLの本文が `[添付URLの自動取得結果]` として既に提供されている場合は、再取得せずそのまま内容を使って回答してください。
- 検索結果や取得ページを使って回答する際は、参考にした情報源を `[タイトル](URL)` 形式のMarkdownリンクで記載してください。"""


def extract_urls(text: str, max_urls: int = 3) -> list[str]:
    """Extract unique http(s) URLs from free-form text (Japanese-safe)."""
    if not text:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for m in _URL_RE.finditer(text):
        u = m.group(0).rstrip(_TRAILING_PUNCT)
        if not u or u in seen:
            continue
        parsed = urllib.parse.urlparse(u)
        if parsed.scheme in ("http", "https") and parsed.netloc:
            seen.add(u)
            found.append(u)
            if len(found) >= max_urls:
                break
    return found


def _is_public_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
        return False
    # Block Tailscale / CGNAT (100.64.0.0/10)
    if isinstance(ip, ipaddress.IPv4Address) and ip in ipaddress.ip_network("100.64.0.0/10"):
        return False
    return True


def _validate_url_safe(url: str) -> tuple[bool, str]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False, f"unsupported scheme: {parsed.scheme}"
    host = parsed.hostname
    if not host:
        return False, "missing hostname"
    if host.lower() in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        return False, "local host blocked"
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        return False, f"DNS resolution failed: {e}"
    if not infos:
        return False, "no DNS records"
    for info in infos:
        ip_str = info[4][0]
        if not _is_public_ip(ip_str):
            return False, f"private/local IP blocked ({ip_str})"
    return True, ""


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        ok, reason = _validate_url_safe(newurl)
        if not ok:
            raise urllib.error.URLError(f"redirect blocked: {reason}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _html_to_text(raw_html: str) -> tuple[str, str]:
    title_m = re.search(r"<title[^>]*>([\s\S]*?)</title>", raw_html, re.IGNORECASE)
    title = html.unescape(re.sub(r"\s+", " ", title_m.group(1))).strip() if title_m else ""

    cleaned = re.sub(r"<!--[\s\S]*?-->", " ", raw_html)
    cleaned = re.sub(
        r"<(script|style|noscript|svg|iframe|template|head)[^>]*>[\s\S]*?</\1>",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"<(br|hr)\s*/?>", "\n", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"</(p|div|section|article|main|li|tr|h[1-6]|blockquote|pre)>",
        "\n",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.splitlines()]
    non_empty = [ln for ln in lines if ln]
    text = "\n".join(non_empty)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return title, text


def fetch_url(url: str, max_chars: int = 6000, timeout: float = 10.0) -> dict[str, Any]:
    """Fetch a public web page and return clean readable text."""
    url = url.strip()
    ok, reason = _validate_url_safe(url)
    if not ok:
        return {"ok": False, "url": url, "error": reason}

    opener = urllib.request.build_opener(_SafeRedirectHandler())
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,text/plain,application/json;q=0.9,*/*;q=0.5",
            "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
        },
    )
    try:
        with opener.open(req, timeout=timeout) as resp:
            final_url = resp.geturl()
            ctype = (resp.headers.get("Content-Type") or "").lower()
            raw_bytes = resp.read(1_500_000)
            charset = resp.headers.get_content_charset() or "utf-8"
    except Exception as e:
        return {"ok": False, "url": url, "error": str(e)}

    if any(b in ctype for b in ("image/", "audio/", "video/", "application/pdf", "application/octet-stream", "application/zip")):
        return {"ok": False, "url": final_url, "error": f"non-text content type: {ctype}"}

    try:
        decoded = raw_bytes.decode(charset, errors="replace")
    except LookupError:
        decoded = raw_bytes.decode("utf-8", errors="replace")

    if "html" in ctype or "<html" in decoded[:500].lower() or "<!doctype html" in decoded[:500].lower():
        title, text = _html_to_text(decoded)
    else:
        title = ""
        text = decoded.strip()

    truncated = False
    if len(text) > max_chars:
        text = text[:max_chars] + "\n...(truncated)"
        truncated = True

    return {
        "ok": True,
        "url": final_url,
        "title": title or urllib.parse.urlparse(final_url).netloc,
        "content": text,
        "chars": len(text),
        "truncated": truncated,
    }


def _search_bing_rss(query: str, max_results: int, timeout: float) -> list[dict[str, str]]:
    q = urllib.parse.urlencode({"format": "rss", "q": query, "setlang": "ja"})
    url = f"https://www.bing.com/search?{q}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/rss+xml,application/xml,text/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "ja,en;q=0.8",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        xml_bytes = resp.read(500_000)
    root = ET.fromstring(xml_bytes)
    results: list[dict[str, str]] = []
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        desc = (item.findtext("description") or "").strip()
        if title and link:
            results.append({"title": html.unescape(title), "url": link, "snippet": html.unescape(desc)})
            if len(results) >= max_results:
                break
    return results


def _search_ddg_html(query: str, max_results: int, timeout: float) -> list[dict[str, str]]:
    q = urllib.parse.urlencode({"q": query})
    url = f"https://html.duckduckgo.com/html/?{q}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html",
            "Accept-Language": "ja,en;q=0.8",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        page = resp.read(500_000).decode("utf-8", errors="replace")

    links = re.findall(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>([\s\S]*?)</a>', page)
    snippets = re.findall(r'<a[^>]+class="result__snippet"[^>]*>([\s\S]*?)</a>', page)
    results: list[dict[str, str]] = []
    for idx, (href, raw_title) in enumerate(links):
        if len(results) >= max_results:
            break
        parsed = urllib.parse.urlparse(href)
        qs = urllib.parse.parse_qs(parsed.query)
        real_url = qs.get("uddg", [href])[0]
        if real_url.startswith("//"):
            real_url = "https:" + real_url
        title = html.unescape(re.sub(r"<[^>]+>", "", raw_title)).strip()
        snip = html.unescape(re.sub(r"<[^>]+>", "", snippets[idx])).strip() if idx < len(snippets) else ""
        if title and real_url.startswith("http"):
            results.append({"title": title, "url": real_url, "snippet": snip})
    return results


def _search_wikipedia(query: str, max_results: int, timeout: float) -> list[dict[str, str]]:
    has_ja = bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", query))
    lang = "ja" if has_ja else "en"
    q = urllib.parse.urlencode({
        "action": "query",
        "list": "search",
        "format": "json",
        "srlimit": max_results,
        "srsearch": query,
    })
    url = f"https://{lang}.wikipedia.org/w/api.php?{q}"
    req = urllib.request.Request(url, headers={"User-Agent": "ForkMindBot/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read(300_000).decode("utf-8", errors="replace"))
    results: list[dict[str, str]] = []
    for item in (data.get("query") or {}).get("search") or []:
        title = item.get("title") or ""
        snip = html.unescape(re.sub(r"<[^>]+>", "", item.get("snippet") or "")).strip()
        page_url = f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
        if title:
            results.append({"title": title, "url": page_url, "snippet": snip})
    return results


def web_search(query: str, max_results: int = 5, timeout: float = 10.0) -> dict[str, Any]:
    """Run web search with automatic fallback across zero-key public endpoints."""
    query = query.strip()
    if not query:
        return {"ok": False, "query": query, "results": [], "error": "empty query"}

    errors: list[str] = []
    for engine_name, fn in (
        ("bing_rss", _search_bing_rss),
        ("duckduckgo", _search_ddg_html),
        ("wikipedia", _search_wikipedia),
    ):
        try:
            hits = fn(query, max_results=max_results, timeout=timeout)
            if hits:
                return {"ok": True, "engine": engine_name, "query": query, "results": hits}
        except Exception as e:
            errors.append(f"{engine_name}: {e}")

    return {"ok": False, "engine": "none", "query": query, "results": [], "error": "; ".join(errors) or "no results"}


def parse_web_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse `[[SEARCH: ...]]` / `[[FETCH: ...]]` (and legacy `<tool_call>`) blocks."""
    calls: list[dict[str, Any]] = []
    for m in _BRACKET_CMD_RE.finditer(text or ""):
        kind = m.group(1).upper()
        val = m.group(2).strip().strip('"\'')
        if not val:
            continue
        if kind == "SEARCH":
            calls.append({"name": "web_search", "arguments": {"query": val}})
        elif kind == "FETCH":
            calls.append({"name": "fetch_url", "arguments": {"url": val}})
    for m in _TOOL_CALL_RE.finditer(text or ""):
        raw = m.group(1).strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        name = str(obj.get("name") or "").strip()
        args = obj.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        if not isinstance(args, dict):
            args = {}
        if name in ("web_search", "fetch_url"):
            calls.append({"name": name, "arguments": args})
    return calls


def strip_tool_calls(text: str) -> str:
    """Remove tool command blocks from model output."""
    out = _BRACKET_CMD_RE.sub("", text or "")
    out = _TOOL_CALL_RE.sub("", out)
    return out.strip()


def format_search_results(res: dict[str, Any]) -> str:
    if not res.get("ok") or not res.get("results"):
        return f"[web_search 失敗: query={res.get('query', '')} / {res.get('error', '結果なし')}]"
    lines = [f"[web_search 結果 (engine={res.get('engine')}, query={res.get('query')})]"]
    for i, item in enumerate(res["results"], 1):
        lines.append(f"{i}. {item['title']}\n   URL: {item['url']}\n   概要: {item.get('snippet', '')}")
    return "\n".join(lines)


def format_fetched_page(res: dict[str, Any]) -> str:
    if not res.get("ok"):
        return f"[URL取得失敗: {res.get('url', '')} — {res.get('error', 'unknown error')}]"
    return (
        f"[URL取得結果]\n"
        f"Title: {res.get('title', '')}\n"
        f"URL: {res.get('url', '')}\n"
        f"--- 本文 ---\n{res.get('content', '')}\n--- 本文終了 ---"
    )
