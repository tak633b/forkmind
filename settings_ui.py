#!/usr/bin/env python3
"""ForkMind App Configuration Persistence & oMLX-Style Settings WebUI (`/settings`)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path.home() / ".forkmind" / "config.json"

DEFAULT_APP_CONFIG: dict[str, Any] = {
    "host": "127.0.0.1",
    "port": 18945,
    "backend_url": "http://127.0.0.1:8000/v1",
    "backend_model": "Qwen4-35B-A3B-oQ3h-mtp",
    "served_model_name": "",
    "backend_api_key": "",
    "memory_dir": str(Path.home() / ".forkmind" / "memory"),
    "ja_guard_enabled": True,
    "ja_guard_model": str(Path.home() / ".omlx" / "models" / "mlx-community" / "Qwen3.5-0.8B-4bit"),
    "easymem_enabled": True,
    "web_tools_enabled": True,
    "harness_zero_enabled": True,
}


def load_app_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    cfg = dict(DEFAULT_APP_CONFIG)
    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cfg.update(raw)
        except Exception:
            pass
    return cfg


def save_app_config(updates: dict[str, Any], path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = load_app_config(cfg_path)
    for k, v in (updates or {}).items():
        if k in DEFAULT_APP_CONFIG:
            if k == "port":
                try:
                    cfg[k] = max(1024, min(65535, int(v)))
                except Exception:
                    pass
            elif isinstance(DEFAULT_APP_CONFIG[k], bool):
                cfg[k] = bool(v)
            else:
                cfg[k] = "" if v is None else str(v)
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return cfg


SETTINGS_HTML = r"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<title>ForkMind Settings</title>
<style>
  :root {
    --bg: #0b0e14;
    --panel: #131823;
    --panel-2: #1a2233;
    --border: rgba(255, 255, 255, 0.09);
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --green: #3fb950;
    --warn: #d29922;
    --danger: #f85149;
    --radius: 14px;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Hiragino Sans", "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; background: var(--bg); color: var(--text); font-family: var(--sans); }
  .wrap { max-width: 960px; margin: 0 auto; padding-bottom: 48px; }
  header {
    position: sticky; top: 0; z-index: 10;
    display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
    padding: 12px 18px; background: rgba(19, 24, 35, 0.92); backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--green); box-shadow: 0 0 10px var(--green); }
  .title { font-weight: 700; font-size: 15px; }
  .nav { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .chip {
    display: inline-flex; align-items: center; gap: 5px; font-size: 12px; color: var(--text);
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 999px;
    padding: 5px 12px; cursor: pointer; text-decoration: none;
  }
  .chip.active { border-color: var(--accent); color: var(--accent); }
  .chip:hover { border-color: rgba(88, 166, 255, 0.6); }
  .content { padding: 18px; display: flex; flex-direction: column; gap: 16px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; }
  .stat-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 14px 16px;
  }
  .stat-label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .stat-val { font-size: 20px; font-weight: 700; margin-top: 4px; font-family: var(--mono); }
  .stat-sub { font-size: 11.5px; color: var(--muted); margin-top: 4px; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 18px; display: flex; flex-direction: column; gap: 14px;
  }
  .card h2 { margin: 0; font-size: 15px; display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  @media (max-width: 640px) { .row { grid-template-columns: 1fr; } }
  .field { display: flex; flex-direction: column; gap: 6px; }
  label { font-size: 12px; color: var(--muted); font-weight: 600; }
  input[type="text"], input[type="number"], input[type="password"], select {
    width: 100%; background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 10px; padding: 9px 12px; font-size: 13.5px; font-family: var(--mono); outline: none;
  }
  input:focus, select:focus { border-color: var(--accent); }
  .presets { display: flex; gap: 6px; flex-wrap: wrap; }
  .preset-btn {
    background: rgba(88,166,255,0.1); color: var(--accent); border: 1px solid rgba(88,166,255,0.3);
    border-radius: 8px; padding: 4px 10px; font-size: 11.5px; cursor: pointer;
  }
  .preset-btn:hover { background: rgba(88,166,255,0.2); }
  .toggle-row {
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 10px 12px; background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px;
  }
  .toggle-info { display: flex; flex-direction: column; gap: 2px; }
  .toggle-title { font-size: 13.5px; font-weight: 600; }
  .toggle-desc { font-size: 11.5px; color: var(--muted); }
  .switch { width: 18px; height: 18px; accent-color: var(--green); cursor: pointer; flex-shrink: 0; }
  .btn-bar { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
  .btn {
    background: var(--accent); color: #07111f; border: none; border-radius: 10px;
    padding: 10px 18px; font-weight: 700; font-size: 13.5px; cursor: pointer;
  }
  .btn.secondary { background: var(--panel-2); color: var(--text); border: 1px solid var(--border); }
  .btn.warn { background: var(--warn); color: #0b0e14; }
  .btn:hover { opacity: 0.92; }
  .toast {
    font-size: 12.5px; font-family: var(--mono); color: var(--green); min-height: 18px;
  }
  .toast.err { color: var(--danger); }
  pre.out {
    margin: 0; padding: 10px 12px; background: #080b10; border: 1px solid var(--border);
    border-radius: 10px; font-size: 12px; font-family: var(--mono); overflow-x: auto; display: none;
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <div class="dot" id="dot"></div>
      <div class="title">ForkMind Settings</div>
    </div>
    <div class="nav">
      <a class="chip" href="/">Chat</a>
      <a class="chip active" href="/settings">Settings</a>
      <a class="chip" href="/dashboard">Dashboard</a>
    </div>
  </header>

  <div class="content">
    <div class="grid">
      <div class="stat-card">
        <div class="stat-label">Active Model</div>
        <div class="stat-val" id="stModel" style="font-size:14px; word-break:break-all;">-</div>
        <div class="stat-sub" id="stBackend">loading...</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">EasyMem Turns</div>
        <div class="stat-val" id="stMem">0</div>
        <div class="stat-sub" id="stMemSub">Human Anchors: 0</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Qwen4 JA Guard</div>
        <div class="stat-val" id="stGuard">0</div>
        <div class="stat-sub" id="stGuardSub">Resolved: 0 / Checked: 0</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Harness-Zero</div>
        <div class="stat-val" id="stHz">0</div>
        <div class="stat-sub" id="stHzSub">Ready for LoRA: 0</div>
      </div>
    </div>

    <div class="card">
      <h2>
        <span>サーバー・バックエンド設定</span>
        <div class="presets">
          <button class="preset-btn" type="button" onclick="applyPreset('omlx')">oMLX (:8000)</button>
          <button class="preset-btn" type="button" onclick="applyPreset('splash')">Splash (:18980)</button>
          <button class="preset-btn" type="button" onclick="applyPreset('tailscale')">Tailscale公開 (0.0.0.0)</button>
        </div>
      </h2>
      <div class="row">
        <div class="field">
          <label for="host">Bind Host (127.0.0.1 = ローカル / 0.0.0.0 = Tailscale公開)</label>
          <input id="host" type="text" placeholder="127.0.0.1" />
        </div>
        <div class="field">
          <label for="port">Port</label>
          <input id="port" type="number" min="1024" max="65535" />
        </div>
      </div>
      <div class="row">
        <div class="field">
          <label for="backend_url">Backend URL (OpenAI互換 /v1)</label>
          <input id="backend_url" type="text" placeholder="http://127.0.0.1:8000/v1" />
        </div>
        <div class="field">
          <label for="backend_api_key">Backend API Key (任意)</label>
          <input id="backend_api_key" type="password" placeholder="optional" />
        </div>
      </div>
      <div class="row">
        <div class="field">
          <label for="backend_model">Model ID</label>
          <input id="backend_model" type="text" placeholder="Qwen4-35B-A3B-oQ3h-mtp" list="modelChoices" />
          <datalist id="modelChoices"></datalist>
        </div>
        <div class="field" style="justify-content:flex-end;">
          <button class="btn secondary" type="button" onclick="probeModels()">接続先からモデル一覧を取得</button>
        </div>
      </div>
    </div>

    <div class="card">
      <h2><span>ForkMind AI 機能設定</span></h2>
      <div class="toggle-row">
        <div class="toggle-info">
          <div class="toggle-title">EasyMem（原文記憶 + Human Anchor + 日付/数値検証）</div>
          <div class="toggle-desc">会話ターンを原文保存し、時間整列と金額・日数のシンボリック検証を自動注入します</div>
        </div>
        <input class="switch" type="checkbox" id="easymem_enabled" />
      </div>
      <div class="toggle-row">
        <div class="toggle-info">
          <div class="toggle-title">Web検索 &amp; 貼り付けURL自動読込</div>
          <div class="toggle-desc">APIキー不要でURL本文を自動取得し、必要に応じてWeb検索ツールを実行します</div>
        </div>
        <input class="switch" type="checkbox" id="web_tools_enabled" />
      </div>
      <div class="toggle-row">
        <div class="toggle-info">
          <div class="toggle-title">Qwen4 専用 0.8B 日本語混入ガード (JA Guard)</div>
          <div class="toggle-desc">Qwen4 モデル使用時のみ自動ON。英中韓の不要混入を検知し、自然な日本語で自動再生成します</div>
        </div>
        <input class="switch" type="checkbox" id="ja_guard_enabled" />
      </div>
      <div class="field">
        <label for="ja_guard_model">0.8B Decision モデルパス (任意 / ローカル MLX フォルダ)</label>
        <input id="ja_guard_model" type="text" placeholder="~/.omlx/models/mlx-community/Qwen3.5-0.8B-4bit" />
      </div>
      <div class="toggle-row">
        <div class="toggle-info">
          <div class="toggle-title">Harness-Zero（成功軌跡の自動収集 &amp; LoRA蒸留エクスポート）</div>
          <div class="toggle-desc">ツール利用や深い思考で成功した回答を自動正規化して蓄積します</div>
        </div>
        <input class="switch" type="checkbox" id="harness_zero_enabled" />
      </div>
      <div class="btn-bar">
        <button class="btn secondary" type="button" onclick="exportHarnessZero()">Harness-Zero LoRAデータセット出力</button>
      </div>
      <pre class="out" id="hzOut"></pre>
    </div>

    <div class="btn-bar">
      <button class="btn" type="button" onclick="saveConfig(false)">設定を保存</button>
      <button class="btn warn" type="button" onclick="saveConfig(true)">保存してサーバー再起動</button>
      <span class="toast" id="toast"></span>
    </div>
  </div>
</div>

<script>
const $ = (id) => document.getElementById(id);

function setToast(msg, isErr = false) {
  const el = $("toast");
  el.textContent = msg;
  el.className = isErr ? "toast err" : "toast";
}

function applyPreset(kind) {
  if (kind === "omlx") {
    $("backend_url").value = "http://127.0.0.1:8000/v1";
  } else if (kind === "splash") {
    $("backend_url").value = "http://127.0.0.1:18980/v1";
  } else if (kind === "tailscale") {
    $("host").value = "0.0.0.0";
  }
  setToast("プリセットを反映しました（保存ボタンを押してください）");
}

async function loadAll() {
  try {
    const [cr, hr] = await Promise.all([fetch("/v1/config"), fetch("/health")]);
    const cfg = await cr.json();
    const h = await hr.json();
    $("host").value = cfg.host || "127.0.0.1";
    $("port").value = cfg.port || 18945;
    $("backend_url").value = cfg.backend_url || "";
    $("backend_api_key").value = cfg.backend_api_key || "";
    $("backend_model").value = cfg.backend_model || "";
    $("ja_guard_model").value = cfg.ja_guard_model || "";
    $("easymem_enabled").checked = cfg.easymem_enabled !== false;
    $("web_tools_enabled").checked = cfg.web_tools_enabled !== false;
    $("ja_guard_enabled").checked = cfg.ja_guard_enabled !== false;
    $("harness_zero_enabled").checked = cfg.harness_zero_enabled !== false;

    $("stModel").textContent = h.served_model || h.backend_model || "-";
    $("stBackend").textContent = h.backend_url || h.backend_mode || "local";
    const em = h.easymem || {};
    $("stMem").textContent = em.turns ?? 0;
    $("stMemSub").textContent = `Human Anchors: ${em.human_anchors ?? 0}`;
    const jg = h.ja_guard || {};
    $("stGuard").textContent = jg.resolved ?? 0;
    $("stGuardSub").textContent = `Checked: ${jg.checked ?? 0} / Regen: ${jg.regenerations ?? 0}`;
    const hz = h.harness_zero || {};
    $("stHz").textContent = hz.total_trajectories ?? 0;
    $("stHzSub").textContent = `LoRA Ready: ${hz.curated_ready ?? 0} (save ${hz.avg_token_savings_pct ?? 0}%)`;
    $("dot").style.background = "#3fb950";
  } catch (e) {
    $("dot").style.background = "#f85149";
    setToast("設定の読み込みに失敗: " + e.message, true);
  }
}

async function probeModels() {
  setToast("接続先モデル一覧を取得中...");
  try {
    const r = await fetch("/v1/config/probe_models", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        backend_url: $("backend_url").value.trim(),
        backend_api_key: $("backend_api_key").value,
      }),
    });
    const d = await r.json();
    if (!r.ok || !d.ok) throw new Error(d.error || `HTTP ${r.status}`);
    const dl = $("modelChoices");
    dl.innerHTML = "";
    for (const m of d.models || []) {
      const opt = document.createElement("option");
      opt.value = m;
      dl.appendChild(opt);
    }
    if (d.models && d.models.length && !$("backend_model").value) {
      $("backend_model").value = d.models[0];
    }
    setToast(`${(d.models || []).length} 件のモデルを取得しました（Model ID 入力欄から選択できます）`);
  } catch (e) {
    setToast("モデル取得失敗: " + e.message, true);
  }
}

async function saveConfig(andRestart) {
  const payload = {
    host: $("host").value.trim() || "127.0.0.1",
    port: Number($("port").value) || 18945,
    backend_url: $("backend_url").value.trim(),
    backend_api_key: $("backend_api_key").value,
    backend_model: $("backend_model").value.trim(),
    ja_guard_model: $("ja_guard_model").value.trim(),
    easymem_enabled: $("easymem_enabled").checked,
    web_tools_enabled: $("web_tools_enabled").checked,
    ja_guard_enabled: $("ja_guard_enabled").checked,
    harness_zero_enabled: $("harness_zero_enabled").checked,
  };
  try {
    const r = await fetch("/v1/config", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload),
    });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    if (andRestart) {
      setToast("設定を保存しました。サーバーを再起動中...");
      try { await fetch("/v1/admin/restart", { method: "POST" }); } catch (_) {}
      setTimeout(() => location.reload(), 2000);
    } else {
      setToast("設定を保存しました（~/.forkmind/config.json）");
      loadAll();
    }
  } catch (e) {
    setToast("保存エラー: " + e.message, true);
  }
}

async function exportHarnessZero() {
  const out = $("hzOut");
  out.style.display = "block";
  out.textContent = "エクスポート中...";
  try {
    const r = await fetch("/v1/harness-zero/export", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ min_quality: 0.65 }),
    });
    const d = await r.json();
    out.textContent = JSON.stringify(d, null, 2);
  } catch (e) {
    out.textContent = "エラー: " + e.message;
  }
}

loadAll();
</script>
</body>
</html>
"""
