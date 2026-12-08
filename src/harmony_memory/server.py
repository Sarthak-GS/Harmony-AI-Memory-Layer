"""Starlette REST API and responsive Phone/Desktop Web Demo UI for Harmony Memory."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from harmony_memory.config import Settings, load_settings
from harmony_memory.engine import MemoryLayer
from harmony_memory.models import (
    ChatTurnRequest,
    IngestConversationRequest,
)

_UI_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Harmony Memory Demo</title>
  <style>
    :root { --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --text:#f8fafc; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --danger:#ef4444; --border:#334155; }
    * { box-sizing: border-box; }
    body { margin:0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:var(--bg); color:var(--text); }
    header { padding:12px 18px; border-bottom:1px solid var(--border); display:flex; flex-wrap:wrap; gap:10px; align-items:center; justify-content:space-between; background:#0b1222; }
    header h1 { margin:0; font-size:18px; color:var(--accent); }
    .controls { display:flex; flex-wrap:wrap; gap:8px; align-items:center; font-size:13px; }
    input, select, button { background:#0f172a; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:7px 10px; font-size:13px; }
    button { cursor:pointer; background:#1d4ed8; border-color:#2563eb; font-weight:600; }
    button.secondary { background:#334155; border-color:#475569; }
    button.danger { background:#991b1b; border-color:#dc2626; padding:4px 8px; font-size:12px; }
    main { display:grid; grid-template-columns: 1.15fr 1fr; gap:14px; padding:14px; max-width:1360px; margin:0 auto; }
    @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
    .panel { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; display:flex; flex-direction:column; min-height:76vh; }
    .panel h2 { margin:0 0 10px 0; font-size:15px; display:flex; justify-content:space-between; align-items:center; }
    #chatLog { flex:1; overflow-y:auto; display:flex; flex-direction:column; gap:10px; padding:6px; border:1px solid var(--border); border-radius:8px; background:#0b1222; margin-bottom:10px; min-height:280px; }
    .msg { padding:10px 12px; border-radius:10px; max-width:92%; line-height:1.45; white-space:pre-wrap; font-size:14px; }
    .msg.user { align-self:flex-end; background:#1e40af; }
    .msg.assistant { align-self:flex-start; background:#1e293b; border:1px solid var(--border); }
    .meta { font-size:11px; color:var(--muted); margin-top:4px; }
    form.chatForm { display:flex; gap:8px; }
    form.chatForm input { flex:1; }
    #memList { flex:1; overflow-y:auto; display:flex; flex-direction:column; gap:8px; margin-top:8px; }
    .mem { border:1px solid var(--border); border-radius:9px; padding:10px; background:#0f172a; }
    .mem.past { opacity:0.62; border-style:dashed; }
    .tag { display:inline-block; font-size:11px; padding:2px 7px; border-radius:999px; background:#334155; margin-right:5px; }
    .tag.current { background:#14532d; color:#86efac; }
    .tag.past { background:#451a03; color:#fcd34d; }
    .tag.pinned { background:#1e3a8a; color:#93c5fd; }
    .tag.sens { background:#7f1d1d; color:#fca5a5; }
    .quote { font-size:12px; color:var(--muted); margin-top:5px; }
    .stats { font-size:12px; color:var(--muted); display:flex; flex-wrap:wrap; gap:12px; }
  </style>
</head>
<body>
  <header>
    <h1>Harmony Memory Assistant</h1>
    <div class="controls">
      <label>User:
        <input id="userId" value="demo_user" style="width:110px" />
      </label>
      <label>Conversation:
        <input id="convId" value="conv_1" style="width:110px" />
      </label>
      <button class="secondary" onclick="newConversation()">New Chat</button>
      <label>Filter:
        <select id="statusFilter" onchange="refreshMemories()">
          <option value="all">All (current + past)</option>
          <option value="current">Current only</option>
          <option value="past">Past only</option>
        </select>
      </label>
      <label title="Checked (default): saves and displays extracted memories synchronously with the reply. Uncheck to run learning asynchronously in the background.">
        <input id="syncLearn" type="checkbox" checked /> Sync learn
      </label>
    </div>
  </header>
  <main>
    <section class="panel">
      <h2>
        <span>Chat (say "I moved to Pune", "What do you remember?", or "forget that")</span>
        <span id="latencyBadge" class="meta">retrieval: —</span>
      </h2>
      <div id="chatLog"></div>
      <form class="chatForm" onsubmit="sendChat(event)">
        <input id="msgInput" placeholder="Type a message..." autocomplete="off" />
        <button type="submit">Send</button>
      </form>
      <div class="meta" style="margin-top:8px">
        Cross-device demo: open the same User ID on phone & laptop to see instant shared memory and immediate forget propagation.
      </div>
    </section>
    <section class="panel">
      <h2>
        <span>Stored Memories</span>
        <div class="stats" id="statsBar"></div>
      </h2>
      <div style="display:flex; gap:8px;">
        <input id="searchBox" placeholder="Search memories..." style="flex:1" onkeydown="if(event.key==='Enter')searchMemories()" />
        <button class="secondary" onclick="searchMemories()">Search</button>
        <button class="secondary" onclick="refreshMemories()">Refresh</button>
      </div>
      <div id="memList"></div>
    </section>
  </main>
<script>
const chatLog = document.getElementById('chatLog');
function appendMsg(role, text, meta='') {
  const d = document.createElement('div');
  d.className = 'msg ' + role;
  d.textContent = text;
  if (meta) {
    const m = document.createElement('div');
    m.className = 'meta';
    m.textContent = meta;
    d.appendChild(m);
  }
  chatLog.appendChild(d);
  chatLog.scrollTop = chatLog.scrollHeight;
}
function newConversation() {
  document.getElementById('convId').value = 'conv_' + Math.random().toString(36).slice(2, 8);
  chatLog.innerHTML = '';
  appendMsg('assistant', 'Started a brand new conversation for user "' + document.getElementById('userId').value + '". Relevant memories still carry over automatically!');
}
let pollTimer = null;
function schedulePoll() {
  if (pollTimer) clearTimeout(pollTimer);
  pollTimer = setTimeout(async () => {
    const data = await refreshMemories();
    if (data && data.learning_pending > 0) {
      schedulePoll();
    }
  }, 700);
}
async function sendChat(e) {
  e.preventDefault();
  const inp = document.getElementById('msgInput');
  const message = inp.value.trim();
  if (!message) return;
  inp.value = '';
  const user_id = document.getElementById('userId').value.trim() || 'demo_user';
  const conversation_id = document.getElementById('convId').value.trim() || 'conv_1';
  const learn_sync = document.getElementById('syncLearn').checked;
  appendMsg('user', message);
  try {
    const res = await fetch('/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({user_id, conversation_id, message, learn_sync})
    });
    const rawText = await res.text();
    let data = {};
    try { data = JSON.parse(rawText); } catch { data = { error: rawText || ('HTTP ' + res.status) }; }
    if (!res.ok) {
      appendMsg('assistant', 'Error (' + res.status + '): ' + (data.detail || data.error || JSON.stringify(data)));
      return;
    }
    document.getElementById('latencyBadge').textContent = 'retrieval: ' + data.retrieval_ms + ' ms | turn: ' + data.total_ms + ' ms';
    const used = (data.used_memories || []).length;
    appendMsg(
      'assistant',
      data.assistant_reply,
      'retrieval=' + data.retrieval_ms + 'ms | total=' + data.total_ms + 'ms | memories_used=' + used
        + (data.learning_pending ? ' | learning in background...' : '')
        + (data.learning_error ? ' | memory sync paused: ' + data.learning_error.slice(0, 80) : '')
        + (data.do_not_save_active ? ' | OFF THE RECORD' : '')
    );
    await refreshMemories();
    if (data.learning_pending) schedulePoll();
  } catch (err) {
    appendMsg('assistant', 'Request failed: ' + (err && err.message ? err.message : String(err)));
  }
}
function renderMemories(items) {
  const box = document.getElementById('memList');
  box.innerHTML = '';
  if (!items.length) {
    box.innerHTML = '<div class="meta">No memories stored for this user.</div>';
    return;
  }
  for (const m of items) {
    const div = document.createElement('div');
    div.className = 'mem ' + (m.status !== 'current' ? 'past' : '');
    const tags = [
      '<span class="tag ' + m.status + '">' + m.status + '</span>',
      '<span class="tag">' + escapeHtml(m.category) + '</span>',
      m.pinned ? '<span class="tag pinned">pinned</span>' : '',
      m.sensitivity !== 'none' ? '<span class="tag sens">' + escapeHtml(m.sensitivity) + '</span>' : ''
    ].join('');
    const row = document.createElement('div');
    row.style = 'display:flex;justify-content:space-between;gap:8px;align-items:flex-start';
    const body = document.createElement('div');
    body.innerHTML = tags + '<div style="margin-top:6px;font-weight:600">' + escapeHtml(m.statement) + '</div>';
    const btn = document.createElement('button');
    btn.className = 'danger';
    btn.textContent = 'Forget';
    btn.onclick = () => forgetOne(m.memory_id);
    row.appendChild(body);
    row.appendChild(btn);
    div.appendChild(row);
    const quoteDiv = document.createElement('div');
    quoteDiv.className = 'quote';
    quoteDiv.textContent = 'Quote: "' + m.source_quote + '" | id: ' + m.memory_id + (m.supersedes_id ? ' | supersedes: ' + m.supersedes_id : '');
    div.appendChild(quoteDiv);
    box.appendChild(div);
  }
}
function escapeHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
async function refreshMemories() {
  const user_id = document.getElementById('userId').value.trim() || 'demo_user';
  const status = document.getElementById('statusFilter').value;
  const r = await fetch('/memories?user_id=' + encodeURIComponent(user_id) + '&status=' + encodeURIComponent(status));
  const d = await r.json();
  renderMemories(d.memories || []);
  const sr = await fetch('/metrics');
  const sd = await sr.json();
  const pendingTag = d.learning_pending > 0 ? ' | syncing memory (' + d.learning_pending + ')...' : '';
  document.getElementById('statsBar').textContent = 'p95 recall: ' + sd.retrieval_p95_ms + ' ms | tombstones: ' + sd.tombstones + pendingTag;
  return d;
}
async function searchMemories() {
  const user_id = document.getElementById('userId').value.trim() || 'demo_user';
  const query = document.getElementById('searchBox').value.trim();
  if (!query) return refreshMemories();
  const r = await fetch('/memories/search', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({user_id, query, top_k: 10})
  });
  const d = await r.json();
  document.getElementById('latencyBadge').textContent = 'retrieval: ' + d.retrieval_ms + ' ms';
  renderMemories((d.hits || []).map(h => h.memory));
}
async function forgetOne(id) {
  const user_id = document.getElementById('userId').value.trim() || 'demo_user';
  await fetch('/memories/' + encodeURIComponent(id) + '?user_id=' + encodeURIComponent(user_id), {method: 'DELETE'});
  await refreshMemories();
}
refreshMemories();
</script>
</body>
</html>
"""


def create_app(settings: Settings | None = None, *, layer: MemoryLayer | None = None) -> Starlette:
    """Create the Starlette ASGI app exposing Harmony Memory API + Web Demo UI."""
    cfg = settings or load_settings()
    own_layer = layer is None
    memory = layer or MemoryLayer(cfg)

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        yield
        if own_layer:
            memory.close()

    async def ui_home(_request: Request) -> HTMLResponse:
        return HTMLResponse(_UI_HTML)

    async def health(_request: Request) -> JSONResponse:
        embed_status = await asyncio.to_thread(memory.embedder.probe)
        return JSONResponse(
            {
                "status": "ok",
                "provider": cfg.llm_provider,
                "chat_model": cfg.chat_model,
                "sensitivity_policy": cfg.sensitivity_policy,
                "retrieval_budget_ms": cfg.retrieval_budget_ms,
                "embeddings": embed_status,
            }
        )

    async def metrics(_request: Request) -> JSONResponse:
        stats = await asyncio.to_thread(memory.store.get_stats)
        return JSONResponse(stats)

    async def chat(request: Request) -> JSONResponse:
        try:
            body = await request.json()
            req = ChatTurnRequest.model_validate(body)
        except (ValueError, ValidationError) as exc:
            return JSONResponse({"error": "invalid_request", "detail": str(exc)}, status_code=422)

        try:
            resp = await asyncio.to_thread(memory.chat_turn, req)
        except Exception as exc:
            return JSONResponse({"error": "chat_failed", "detail": str(exc)}, status_code=500)

        # Schedule per-user serialized async learning after returning the reply when learn_sync=false.
        if not req.learn_sync:
            fut = memory.schedule_chat_learning(req, resp)
            if fut is not None:
                resp.learning_pending = True

        return JSONResponse(
            resp.model_dump(mode="json"),
            headers={"X-Memory-Retrieval-Ms": str(resp.retrieval_ms)},
        )

    async def ingest(request: Request) -> JSONResponse:
        try:
            body = await request.json()
            req = IngestConversationRequest.model_validate(body)
        except (ValueError, ValidationError) as exc:
            return JSONResponse({"error": "invalid_request", "detail": str(exc)}, status_code=422)
        summary = await asyncio.to_thread(memory.ingest_conversation, req)
        return JSONResponse(summary.model_dump(mode="json"))

    async def list_memories(request: Request) -> JSONResponse:
        user_id = request.query_params.get("user_id", "").strip()
        if not user_id:
            return JSONResponse({"error": "missing user_id query parameter"}, status_code=422)
        status = request.query_params.get("status", "current").strip() or "current"
        limit = min(500, max(1, int(request.query_params.get("limit", "100"))))
        items = await asyncio.to_thread(memory.store.list_memories, user_id, status=status, limit=limit)
        tombstones = await asyncio.to_thread(memory.store.list_tombstones, user_id)
        return JSONResponse(
            {
                "user_id": user_id,
                "status_filter": status,
                "count": len(items),
                "memories": [m.model_dump(mode="json") for m in items],
                "tombstones_count": len(tombstones),
                "learning_pending": memory.pending_learning_count(user_id),
            }
        )

    async def search_memories(request: Request) -> JSONResponse:
        try:
            body: dict[str, Any] = await request.json()
        except ValueError as exc:
            return JSONResponse({"error": "invalid_json", "detail": str(exc)}, status_code=422)
        user_id = str(body.get("user_id") or "").strip()
        query = str(body.get("query") or "").strip()
        top_k = int(body.get("top_k") or 8)
        include_past = bool(body.get("include_past", False))
        if not user_id or not query:
            return JSONResponse({"error": "user_id and query are required"}, status_code=422)
        result = await asyncio.to_thread(
            memory.retrieve,
            user_id=user_id,
            query=query,
            top_k=top_k,
            include_past=include_past,
        )
        return JSONResponse(
            result.model_dump(mode="json"),
            headers={"X-Memory-Retrieval-Ms": str(result.retrieval_ms)},
        )

    async def forget_memories(request: Request) -> JSONResponse:
        try:
            body: dict[str, Any] = await request.json()
        except ValueError as exc:
            return JSONResponse({"error": "invalid_json", "detail": str(exc)}, status_code=422)
        user_id = str(body.get("user_id") or "").strip()
        query = str(body.get("query") or "").strip()
        memory_ids = list(body.get("memory_ids") or [])
        if not user_id or (not query and not memory_ids):
            return JSONResponse({"error": "user_id and query or memory_ids are required"}, status_code=422)
        res = await asyncio.to_thread(memory.forget, user_id=user_id, query=query, memory_ids=memory_ids)
        return JSONResponse(res.model_dump(mode="json"))

    async def delete_memory(request: Request) -> JSONResponse:
        memory_id = request.path_params["memory_id"]
        user_id = request.query_params.get("user_id", "").strip()
        if not user_id:
            return JSONResponse({"error": "user_id query parameter is required"}, status_code=422)
        res = await asyncio.to_thread(memory.forget, user_id=user_id, memory_ids=[memory_id])
        if not res.deleted_ids:
            return JSONResponse({"error": "memory_not_found", "memory_id": memory_id}, status_code=404)
        return JSONResponse(res.model_dump(mode="json"))

    async def memory_history(request: Request) -> JSONResponse:
        memory_id = request.path_params["memory_id"]
        user_id = request.query_params.get("user_id", "").strip()
        if not user_id:
            return JSONResponse({"error": "user_id query parameter is required"}, status_code=422)
        chain = await asyncio.to_thread(memory.store.get_history, user_id, memory_id)
        if not chain:
            return JSONResponse({"error": "memory_not_found", "memory_id": memory_id}, status_code=404)
        return JSONResponse(
            {
                "user_id": user_id,
                "memory_id": memory_id,
                "versions": [m.model_dump(mode="json") for m in chain],
            }
        )

    routes = [
        Route("/", ui_home, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
        Route("/metrics", metrics, methods=["GET"]),
        Route("/chat", chat, methods=["POST"]),
        Route("/ingest", ingest, methods=["POST"]),
        Route("/memories", list_memories, methods=["GET"]),
        Route("/memories/search", search_memories, methods=["POST"]),
        Route("/memories/forget", forget_memories, methods=["POST"]),
        Route("/memories/{memory_id}", delete_memory, methods=["DELETE"]),
        Route("/memories/{memory_id}/history", memory_history, methods=["GET"]),
    ]
    return Starlette(routes=routes, lifespan=lifespan)
