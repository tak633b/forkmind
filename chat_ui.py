#!/usr/bin/env python3
"""ForkMind Zero-Dependency Streaming Chat WebUI (`/` and `/chat`)."""
from __future__ import annotations

CHAT_HTML = r"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<title>ForkMind Chat — Muse-Glimmer</title>
<style>
  :root {
    --bg: #0b0e14;
    --panel: #131823;
    --panel-2: #1a2233;
    --border: rgba(255, 255, 255, 0.09);
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --accent-2: #3fb950;
    --user-bg: #1c2c44;
    --code-bg: #080b10;
    --radius: 14px;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Hiragino Sans", "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; padding: 0; background: var(--bg); color: var(--text); font-family: var(--sans); }
  .app { display: flex; flex-direction: column; height: 100dvh; max-width: 960px; margin: 0 auto; }
  header {
    display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
    padding: 12px 16px; background: var(--panel); border-bottom: 1px solid var(--border);
  }
  .brand { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--accent-2); box-shadow: 0 0 10px var(--accent-2); flex-shrink: 0; }
  .title { font-weight: 700; font-size: 15px; letter-spacing: -0.01em; }
  .model-tag { font-size: 11px; font-family: var(--mono); color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 240px; }
  .actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .chip {
    display: inline-flex; align-items: center; gap: 5px; font-size: 12px; color: var(--text);
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 999px;
    padding: 5px 11px; cursor: pointer; text-decoration: none; user-select: none;
  }
  .chip:hover { border-color: rgba(88, 166, 255, 0.5); }
  .chip input { accent-color: var(--accent-2); margin: 0; }
  main {
    flex: 1; overflow-y: auto; padding: 18px 16px 24px; display: flex; flex-direction: column; gap: 14px;
    scroll-behavior: smooth;
  }
  .empty {
    margin: auto; text-align: center; color: var(--muted); max-width: 440px; padding: 24px;
  }
  .empty h2 { margin: 0 0 8px; color: var(--text); font-size: 20px; }
  .empty p { margin: 0; font-size: 13px; line-height: 1.6; }
  .msg { display: flex; flex-direction: column; gap: 4px; max-width: 88%; }
  .msg.user { align-self: flex-end; }
  .msg.assistant { align-self: flex-start; max-width: 96%; }
  .bubble {
    padding: 12px 15px; border-radius: var(--radius); line-height: 1.65; font-size: 14.5px;
    border: 1px solid var(--border); word-break: break-word; overflow-wrap: anywhere;
  }
  .bubble a { color: var(--accent); text-decoration: underline; word-break: break-all; }
  .msg.user .bubble { background: var(--user-bg); border-color: rgba(88, 166, 255, 0.28); white-space: pre-wrap; }
  .msg.assistant .bubble { background: var(--panel); }
  .tool-bar { display: flex; flex-direction: column; gap: 5px; margin: 0 0 10px; }
  .tool-pill {
    display: flex; align-items: center; gap: 6px; font-size: 12px; font-family: var(--mono);
    padding: 5px 10px; border-radius: 8px; background: rgba(88, 166, 255, 0.08);
    border: 1px solid rgba(88, 166, 255, 0.22); color: #c9d1d9; overflow-wrap: anywhere;
  }
  .tool-pill.done { background: rgba(63, 185, 80, 0.08); border-color: rgba(63, 185, 80, 0.25); }
  .tool-pill.error { background: rgba(248, 81, 73, 0.08); border-color: rgba(248, 81, 73, 0.28); color: #ffa198; }
  .meta { font-size: 11px; font-family: var(--mono); color: var(--muted); padding: 0 4px; }
  .bubble p { margin: 0 0 0.7em; }
  .bubble p:last-child { margin-bottom: 0; }
  .bubble h1, .bubble h2, .bubble h3 { margin: 0.9em 0 0.4em; line-height: 1.3; }
  .bubble h1 { font-size: 1.25em; } .bubble h2 { font-size: 1.12em; } .bubble h3 { font-size: 1.03em; }
  .bubble ul, .bubble ol { margin: 0.4em 0 0.7em; padding-left: 1.4em; }
  .bubble code { font-family: var(--mono); font-size: 0.88em; background: rgba(255,255,255,0.08); padding: 1px 5px; border-radius: 5px; }
  .code-wrap { position: relative; margin: 0.7em 0; }
  .code-wrap pre {
    margin: 0; padding: 12px 14px; background: var(--code-bg); border: 1px solid var(--border);
    border-radius: 10px; overflow-x: auto; font-family: var(--mono); font-size: 12.5px; line-height: 1.5;
  }
  .bubble pre code { background: none; padding: 0; font-size: inherit; }
  details.think {
    margin: 0 0 10px; padding: 8px 11px; background: rgba(255,255,255,0.03);
    border: 1px solid var(--border); border-radius: 10px; font-size: 12.5px; color: var(--muted);
  }
  details.think summary { cursor: pointer; font-family: var(--mono); font-size: 11.5px; user-select: none; }
  details.think .think-body { margin-top: 6px; white-space: pre-wrap; line-height: 1.5; max-height: 220px; overflow-y: auto; }
  .copy-btn {
    position: absolute; top: 6px; right: 8px; font-size: 11px; font-family: var(--mono);
    background: var(--panel-2); color: var(--muted); border: 1px solid var(--border);
    border-radius: 6px; padding: 3px 8px; cursor: pointer;
  }
  .copy-btn:hover { color: var(--text); border-color: var(--accent); }
  footer {
    padding: 10px 14px calc(12px + env(safe-area-inset-bottom));
    background: var(--panel); border-top: 1px solid var(--border);
  }
  .composer { display: flex; gap: 8px; align-items: flex-end; }
  textarea {
    flex: 1; min-height: 44px; max-height: 180px; resize: none;
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 12px; padding: 10px 13px; font-family: var(--sans); font-size: 15px; line-height: 1.45;
    outline: none;
  }
  textarea:focus { border-color: var(--accent); }
  .send-btn {
    background: var(--accent); color: #07111f; border: none; border-radius: 11px;
    padding: 0 18px; height: 44px; font-weight: 700; font-size: 14px; cursor: pointer; flex-shrink: 0;
  }
  .send-btn.stop { background: #f85149; color: #fff; }
  .send-btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .hint { margin-top: 6px; font-size: 11px; color: var(--muted); display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <div class="dot" id="dot"></div>
      <div>
        <div class="title">ForkMind Chat</div>
        <div class="model-tag" id="modelTag">loading...</div>
      </div>
    </div>
    <div class="actions">
      <label class="chip" title="URL自動読込とWeb検索ツールを有効化"><input type="checkbox" id="webToggle" checked />Web検索</label>
      <label class="chip" title="ForkMind 記憶（Memory）を自動で参照"><input type="checkbox" id="memToggle" checked />Memory</label>
      <button class="chip" id="newBtn" type="button">新規チャット</button>
      <a class="chip" href="/settings">Settings</a>
      <a class="chip" href="/dashboard">Dashboard</a>
    </div>
  </header>

  <main id="chat"></main>

  <footer>
    <div class="composer">
      <textarea id="input" rows="1" placeholder="メッセージやURLを入力…（Web検索・リンク読込対応）"></textarea>
      <button class="send-btn" id="sendBtn" type="button">送信</button>
    </div>
    <div class="hint">
      <span id="statusText">Ready</span>
      <span>Tailscale ローカル推論</span>
    </div>
  </footer>
</div>

<script>
const STORAGE_KEY = "forkmind_chat_history_v1";
const ACTIVE_JOB_KEY = "forkmind_active_job_v1";
let modelId = "local/muse-glimmer-ora-2.5bpw";
let history = [];
let activeJobId = null;
let pollTimer = null;
let wakeLock = null;

const chatEl = document.getElementById("chat");
const inputEl = document.getElementById("input");
const sendBtn = document.getElementById("sendBtn");
const newBtn = document.getElementById("newBtn");
const webToggle = document.getElementById("webToggle");
const memToggle = document.getElementById("memToggle");
const modelTag = document.getElementById("modelTag");
const statusText = document.getElementById("statusText");
const dotEl = document.getElementById("dot");

async function acquireWakeLock() {
  try {
    if ("wakeLock" in navigator && !wakeLock) {
      wakeLock = await navigator.wakeLock.request("screen");
      wakeLock.addEventListener("release", () => { wakeLock = null; });
    }
  } catch (_) {}
}

function releaseWakeLock() {
  try { if (wakeLock) { wakeLock.release(); wakeLock = null; } } catch (_) {}
}

function setActiveJob(jid) {
  activeJobId = jid;
  try {
    if (jid) localStorage.setItem(ACTIVE_JOB_KEY, jid);
    else localStorage.removeItem(ACTIVE_JOB_KEY);
  } catch (_) {}
}

function renderToolsHtml(toolEvents) {
  if (!Array.isArray(toolEvents) || !toolEvents.length) return "";
  const items = toolEvents.map(ev => {
    const icon = ev.tool === "web_search" ? "🔍" : "🌐";
    const cls = ev.status === "done" ? "done" : (ev.status === "error" ? "error" : "running");
    return `<div class="tool-pill ${cls}"><span>${icon}</span><span>${escHtml(ev.summary || ev.input || ev.tool)}</span></div>`;
  }).join("");
  return `<div class="tool-bar">${items}</div>`;
}

function renderAssistantHtml(reasoning, full, toolEvents = []) {
  let html = renderToolsHtml(toolEvents);
  if (reasoning) {
    html += `<details class="think"${full ? "" : " open"}><summary>${full ? "思考プロセス" : "思考中..."}</summary><div class="think-body">${escHtml(reasoning)}</div></details>`;
  }
  html += full ? renderMd(full) : ((reasoning || (toolEvents && toolEvents.length)) ? "" : "…");
  return html;
}

function escHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function renderUserHtml(raw) {
  const escaped = escHtml(raw);
  return escaped.replace(/(https?:\/\/[^\s<>"'「」『』【】（）()\[\]{}、。，．！？]+)/g, (u) => {
    return `<a href="${u}" target="_blank" rel="noopener noreferrer">${u}</a>`;
  });
}

function renderMd(raw) {
  const blocks = [];
  let text = raw.replace(/```(\w*)\n?([\s\S]*?)```/g, (_, lang, code) => {
    const idx = blocks.length;
    blocks.push(`<div class="code-wrap"><button class="copy-btn" type="button" onclick="copyCode(this)">Copy</button><pre><code>${escHtml(code.replace(/\n$/, ""))}</code></pre></div>`);
    return `\u0000CODE${idx}\u0000`;
  });
  text = escHtml(text);
  const inlineLinks = [];
  text = text.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, label, url) => {
    const idx = inlineLinks.length;
    inlineLinks.push(`<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`);
    return `\u0000LINK${idx}\u0000`;
  });
  text = text.replace(/(https?:\/\/[^\s<>"'「」『』【】（）()\[\]{}、。，．！？]+)/g, (u) => {
    const idx = inlineLinks.length;
    inlineLinks.push(`<a href="${u}" target="_blank" rel="noopener noreferrer">${u}</a>`);
    return `\u0000LINK${idx}\u0000`;
  });
  text = text.replace(/`([^`\n]+)`/g, "<code>$1</code>");
  text = text.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/^### (.+)$/gm, "<h3>$1</h3>");
  text = text.replace(/^## (.+)$/gm, "<h2>$1</h2>");
  text = text.replace(/^# (.+)$/gm, "<h1>$1</h1>");
  text = text.replace(/^\s*[-*] (.+)$/gm, "<li>$1</li>");
  text = text.replace(/(<li>[\s\S]*?<\/li>)/g, "<ul>$1</ul>").replace(/<\/ul>\s*<ul>/g, "");
  text = text.split(/\n{2,}/).map(p => {
    if (/^<(h[1-3]|ul|div)/.test(p) || /^\u0000CODE\d+\u0000$/.test(p)) return p;
    return `<p>${p.replace(/\n/g, "<br/>")}</p>`;
  }).join("");
  text = text.replace(/\u0000LINK(\d+)\u0000/g, (_, i) => inlineLinks[Number(i)]);
  return text.replace(/\u0000CODE(\d+)\u0000/g, (_, i) => blocks[Number(i)]);
}

window.copyCode = function(btn) {
  const code = btn.nextElementSibling.innerText;
  navigator.clipboard.writeText(code).then(() => {
    btn.textContent = "Copied!";
    setTimeout(() => btn.textContent = "Copy", 1200);
  });
};

function saveHistory() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(history.slice(-40))); } catch (_) {}
}

function loadHistory() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) history = JSON.parse(raw);
  } catch (_) { history = []; }
}

function renderAll() {
  chatEl.innerHTML = "";
  if (!history.length) {
    chatEl.innerHTML = `<div class="empty"><h2>Muse-Glimmer 1.5</h2><p>Tailscale 経由でローカル推論に接続しています。<br/>生成中に画面ロックしてもバックグラウンドで完了します。</p></div>`;
    return;
  }
  for (const m of history) appendMsgDom(m.role, m.content, m.meta || "", m.reasoning || "", m.tool_events || []);
  chatEl.scrollTop = chatEl.scrollHeight;
}

function appendMsgDom(role, content, meta = "", reasoning = "", toolEvents = []) {
  const empty = chatEl.querySelector(".empty");
  if (empty) empty.remove();
  const wrap = document.createElement("div");
  wrap.className = `msg ${role}`;
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  if (role === "user") bubble.innerHTML = renderUserHtml(content);
  else bubble.innerHTML = renderAssistantHtml(reasoning, content, toolEvents);
  wrap.appendChild(bubble);
  const metaEl = document.createElement("div");
  metaEl.className = "meta";
  metaEl.textContent = meta;
  wrap.appendChild(metaEl);
  chatEl.appendChild(wrap);
  chatEl.scrollTop = chatEl.scrollHeight;
  return { bubble, metaEl };
}

async function fetchHealth() {
  try {
    const r = await fetch("/health");
    const d = await r.json();
    modelId = d.served_model || d.backend_model || modelId;
    modelTag.textContent = modelId;
    dotEl.style.background = "#3fb950";
  } catch (e) {
    modelTag.textContent = "offline";
    dotEl.style.background = "#f85149";
  }
}

let currentDom = null;
let pollInFlight = false;

function finishUi() {
  if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
  setActiveJob(null);
  currentDom = null;
  releaseWakeLock();
  sendBtn.textContent = "送信";
  sendBtn.classList.remove("stop");
  statusText.textContent = "Ready";
}

async function pollJobOnce() {
  if (!activeJobId || pollInFlight) return;
  pollInFlight = true;
  const jid = activeJobId;
  try {
    const r = await fetch(`/v1/chat/jobs/${jid}`, { cache: "no-store" });
    if (r.status === 404) {
      if (currentDom) currentDom.metaEl.textContent = "ジョブ期限切れ";
      finishUi();
      return;
    }
    const d = await r.json();
    const sec = Number(d.elapsed_sec || 0);
    const tps = d.chunks > 0 && sec > 0 ? (d.chunks / sec).toFixed(1) : "-";
    const tools = Array.isArray(d.tool_events) ? d.tool_events : [];
    if (currentDom) {
      currentDom.bubble.innerHTML = renderAssistantHtml(d.reasoning || "", d.content || "", tools);
      chatEl.scrollTop = chatEl.scrollHeight;
    }
    if (d.status === "running") {
      const lbl = d.status_label || "生成中...";
      if (currentDom) currentDom.metaEl.textContent = `${lbl} ${sec.toFixed(1)}s · ~${tps} tok/s`;
      statusText.textContent = `${lbl} (${sec.toFixed(1)}s)`;
      pollTimer = setTimeout(pollJobOnce, 250);
    } else if (d.status === "done" || d.status === "cancelled") {
      const meta = d.status === "cancelled" ? `停止 (${sec.toFixed(1)}s)` : `${sec.toFixed(1)}s · ~${tps} tok/s`;
      if (currentDom) currentDom.metaEl.textContent = meta;
      if (d.content || d.reasoning || tools.length) {
        history.push({ role: "assistant", content: d.content || "", reasoning: d.reasoning || "", tool_events: tools, meta });
        saveHistory();
      }
      finishUi();
    } else {
      if (currentDom) {
        currentDom.bubble.textContent = `エラー: ${d.error || "unknown"}`;
        currentDom.metaEl.textContent = "error";
      }
      finishUi();
    }
  } catch (_) {
    // Transient network drop (e.g. phone just locked or waking up) -> NEVER fail, silently retry!
    if (activeJobId === jid) {
      statusText.textContent = "再接続中...";
      pollTimer = setTimeout(pollJobOnce, 800);
    }
  } finally {
    pollInFlight = false;
  }
}

function attachAndPoll(jid) {
  setActiveJob(jid);
  sendBtn.textContent = "停止";
  sendBtn.classList.add("stop");
  statusText.textContent = "Generating...";
  acquireWakeLock();
  pollJobOnce();
}

async function send() {
  if (activeJobId) {
    const jid = activeJobId;
    try { await fetch(`/v1/chat/jobs/${jid}/cancel`, { method: "POST" }); } catch (_) {}
    pollJobOnce();
    return;
  }
  const text = inputEl.value.trim();
  if (!text) return;
  inputEl.value = "";
  inputEl.style.height = "auto";

  history.push({ role: "user", content: text });
  appendMsgDom("user", text);
  saveHistory();

  currentDom = appendMsgDom("assistant", "", "開始中...");
  sendBtn.textContent = "停止";
  sendBtn.classList.add("stop");
  statusText.textContent = "Starting...";

  try {
    const payload = {
      model: modelId,
      messages: history.map(m => ({ role: m.role, content: m.content })),
      max_tokens: 8192,
      temperature: 0.7,
      use_memory: memToggle.checked,
      use_web: webToggle.checked,
    };
    const resp = await fetch("/v1/chat/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    attachAndPoll(data.job_id);
  } catch (e) {
    if (currentDom) {
      currentDom.bubble.textContent = `エラー: ${e.message}`;
      currentDom.metaEl.textContent = "error";
    }
    finishUi();
  }
}

// Instant resume when phone unlocks or returns to foreground!
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && activeJobId) {
    acquireWakeLock();
    if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
    pollJobOnce();
  }
});
window.addEventListener("focus", () => {
  if (activeJobId) {
    if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
    pollJobOnce();
  }
});
window.addEventListener("online", () => {
  if (activeJobId) {
    if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
    pollJobOnce();
  }
});

sendBtn.addEventListener("click", send);
newBtn.addEventListener("click", async () => {
  if (activeJobId) {
    try { await fetch(`/v1/chat/jobs/${activeJobId}/cancel`, { method: "POST" }); } catch (_) {}
    finishUi();
  }
  history = [];
  saveHistory();
  renderAll();
});
inputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    send();
  }
});
inputEl.addEventListener("input", () => {
  inputEl.style.height = "auto";
  inputEl.style.height = Math.min(inputEl.scrollHeight, 180) + "px";
});

loadHistory();
renderAll();
fetchHealth();

// Auto-resume if mobile browser reloaded the tab while a job was running!
try {
  const savedJob = localStorage.getItem(ACTIVE_JOB_KEY);
  if (savedJob) {
    currentDom = appendMsgDom("assistant", "", "復元中...");
    attachAndPoll(savedJob);
  }
} catch (_) {}
</script>
</body>
</html>
"""
