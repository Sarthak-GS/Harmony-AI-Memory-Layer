"""Beginner-friendly CLI for Harmony Memory (serve, interactive chat, memories, forget, demo)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import uvicorn

from harmony_memory.config import load_settings
from harmony_memory.embeddings import EmbeddingClient
from harmony_memory.engine import MemoryLayer
from harmony_memory.models import ChatTurnRequest, IngestConversationRequest
from harmony_memory.store import MemoryStore

console = Console()


def _load_cli_settings(args: argparse.Namespace):
    if getattr(args, "provider", None):
        prov = "openai_compat" if args.provider == "openai" else args.provider
        os.environ["HARMONY_LLM_PROVIDER"] = prov
    if getattr(args, "model", None):
        os.environ["HARMONY_CHAT_MODEL"] = args.model
    return load_settings()


def _cmd_serve(args: argparse.Namespace) -> int:
    settings = _load_cli_settings(args)
    if settings.llm_provider != "mock" and not settings.chat_api_key.strip():
        console.print(
            f"[bold red]Error:[/bold red] API key required for provider '{settings.llm_provider}'. "
            "Set the key in .env / environment or pass --provider mock."
        )
        return 1
    host = args.host or settings.host
    port = args.port or settings.port
    console.print(
        Panel.fit(
            f"[bold cyan]Harmony Memory Service[/bold cyan]\n"
            f"Web UI & API : http://{host}:{port}\n"
            f"Provider     : {settings.llm_provider} ({settings.chat_model})\n"
            f"Embeddings   : {settings.embed_provider}:{settings.ollama_embed_model} (enabled={settings.enable_embeddings})\n"
            f"Policy       : {settings.sensitivity_policy}\n"
            f"Database     : {settings.db_path}",
            title="Starting",
        )
    )
    from harmony_memory.server import create_app

    try:
        app = create_app(settings)
    except RuntimeError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1
    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    settings = _load_cli_settings(args)
    embedder = EmbeddingClient(settings)
    store = MemoryStore(settings.db_path)
    try:
        emb = embedder.probe()
        table = Table(title="Harmony Memory Environment Check")
        table.add_column("Component")
        table.add_column("Status")
        table.add_column("Details")

        key_ok = settings.llm_provider == "mock" or bool(settings.chat_api_key.strip())
        table.add_row(
            "Chat LLM",
            "[green]CONFIGURED[/green]" if key_ok else "[red]MISSING KEY (API key required)[/red]",
            f"provider={settings.llm_provider}, model={settings.chat_model}, base={settings.chat_base_url}",
        )
        table.add_row(
            f"Embeddings ({settings.embed_provider})",
            "[green]OK[/green]" if emb.get("ok") else "[yellow]UNAVAILABLE[/yellow]",
            json.dumps(emb),
        )
        table.add_row(
            "SQLite Store",
            "[green]OK[/green]",
            f"path={settings.db_path}, policy={settings.sensitivity_policy}, budget={settings.retrieval_budget_ms}ms",
        )
        console.print(table)
        return 0 if (key_ok and emb.get("ok")) else 1
    finally:
        embedder.close()
        store.close()


def _cmd_chat(args: argparse.Namespace) -> int:
    settings = _load_cli_settings(args)
    try:
        layer = MemoryLayer(settings)
    except RuntimeError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1
    user_id = args.user
    conv_id = args.conversation or f"cli_{uuid.uuid4().hex[:8]}"
    console.print(
        Panel.fit(
            f"Chatting as [bold]{user_id}[/bold] (conversation: {conv_id})\n"
            "Commands: [cyan]/new[/cyan] start new session | [cyan]/memories[/cyan] inspect stored | "
            "[cyan]/forget <query>[/cyan] | [cyan]/quit[/cyan]",
            title="Harmony Chat CLI",
        )
    )
    try:
        while True:
            try:
                text = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not text:
                continue
            if text in {"/quit", "/exit", "quit", "exit"}:
                break
            if text == "/new":
                conv_id = f"cli_{uuid.uuid4().hex[:8]}"
                console.print(f"[cyan]Started new conversation: {conv_id}[/cyan]")
                continue
            if text == "/memories":
                layer.wait_pending(user_id, timeout=15.0)
                mems = layer.store.list_memories(user_id, status="all")
                for m in mems:
                    console.print(f"  [{m.status}] ({m.category}) {m.statement}  [dim]id={m.memory_id}[/dim]")
                continue
            if text.startswith("/forget "):
                layer.wait_pending(user_id, timeout=15.0)
                q = text[8:].strip()
                res = layer.forget(user_id=user_id, query=q)
                console.print(f"[red]Forgot {len(res.deleted_ids)} memory(s); tombstones={res.tombstones_created}[/red]")
                continue

            chat_req = ChatTurnRequest(
                user_id=user_id,
                conversation_id=conv_id,
                message=text,
                learn_sync=False,
            )
            try:
                resp = layer.chat_turn(chat_req)
            except Exception as exc:
                console.print(f"[bold red]Error:[/bold red] {exc}")
                continue
            fut = layer.schedule_chat_learning(chat_req, resp)
            if fut is not None:
                resp.learning_pending = True
            console.print(f"[bold green]assistant>[/bold green] {resp.assistant_reply}")
            console.print(
                f"[dim]retrieval={resp.retrieval_ms}ms | used={len(resp.used_memories)} memories"
                + (" | learning=async" if resp.learning_pending else "")
                + (f" | forgotten={len(resp.forgotten.deleted_ids)}" if resp.forgotten else "")
                + (" | OFF-THE-RECORD" if resp.do_not_save_active else "")
                + "[/dim]"
            )
    finally:
        layer.close()
    return 0


def _cmd_memories(args: argparse.Namespace) -> int:
    settings = _load_cli_settings(args)
    store = MemoryStore(settings.db_path)
    try:
        items = store.list_memories(args.user, status=args.status)
        if args.json:
            print(json.dumps([m.model_dump(mode="json") for m in items], indent=2))
            return 0
        table = Table(title=f"Memories for user '{args.user}' (status={args.status})")
        table.add_column("ID")
        table.add_column("Status")
        table.add_column("Category")
        table.add_column("Statement")
        table.add_column("Supersedes")
        for m in items:
            table.add_row(m.memory_id, m.status, m.category, m.statement, m.supersedes_id or "-")
        console.print(table)
        return 0
    finally:
        store.close()


def _cmd_forget(args: argparse.Namespace) -> int:
    settings = _load_cli_settings(args)
    store = MemoryStore(settings.db_path)
    embedder = EmbeddingClient(settings)
    try:
        q_vec = None
        if (args.query or "").strip():
            q_vec, _ = embedder.embed_query_fast(args.query, budget_ms=100)
        res = store.forget_by_ids_or_query(
            user_id=args.user,
            query=args.query or "",
            memory_ids=args.id or (),
            query_embedding=q_vec,
        )
        print(json.dumps(res.model_dump(mode="json"), indent=2))
        return 0
    finally:
        embedder.close()
        store.close()


def _cmd_ingest_jsonl(args: argparse.Namespace) -> int:
    settings = _load_cli_settings(args)
    try:
        layer = MemoryLayer(settings)
    except RuntimeError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1
    path = Path(args.file)
    try:
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for idx, raw in enumerate(lines, start=1):
            req = IngestConversationRequest.model_validate_json(raw)
            summary = layer.ingest_conversation(req)
            console.print(
                f"[{idx}/{len(lines)}] {req.conversation_id} ({req.user_id}): "
                f"added={len(summary.added_ids)} updated={len(summary.updated_pairs)} "
                f"forgot={len(summary.forgotten_ids)} policy_blocked={len(summary.blocked_by_policy)} "
                f"do_not_save={summary.skipped_do_not_save}"
            )
        console.print(Panel.fit(json.dumps(layer.store.get_stats(), indent=2), title="Metrics"))
        return 0
    finally:
        layer.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="harmony-memory", description="Harmony Memory Layer CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    provider_choices = ["openrouter", "gemini", "groq", "openai", "openai_compat", "mock"]

    p_serve = sub.add_parser("serve", help="Run the HTTP API and Web Chat Demo UI")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--provider", choices=provider_choices, default=None)
    p_serve.add_argument("--model", default=None)
    p_serve.set_defaults(func=_cmd_serve)

    p_check = sub.add_parser("check", help="Verify LLM key, Ollama embeddings, and SQLite config")
    p_check.add_argument("--provider", choices=provider_choices, default=None)
    p_check.add_argument("--model", default=None)
    p_check.set_defaults(func=_cmd_check)

    p_chat = sub.add_parser("chat", help="Interactive terminal chat with long-term memory")
    p_chat.add_argument("--user", default="demo_user")
    p_chat.add_argument("--conversation", default=None)
    p_chat.add_argument("--provider", choices=provider_choices, default=None)
    p_chat.add_argument("--model", default=None)
    p_chat.set_defaults(func=_cmd_chat)

    p_mem = sub.add_parser("memories", help="Inspect stored memories for a user")
    p_mem.add_argument("--user", required=True)
    p_mem.add_argument("--status", default="all", choices=["current", "past", "retracted", "all"])
    p_mem.add_argument("--json", action="store_true")
    p_mem.set_defaults(func=_cmd_memories)

    p_forget = sub.add_parser("forget", help="Delete a user's memories by query or ID")
    p_forget.add_argument("--user", required=True)
    p_forget.add_argument("--query", default="")
    p_forget.add_argument("--id", action="append", default=[])
    p_forget.set_defaults(func=_cmd_forget)

    p_ingest = sub.add_parser("ingest-jsonl", help="Ingest conversations from a JSONL file")
    p_ingest.add_argument("file")
    p_ingest.add_argument("--provider", choices=provider_choices, default=None)
    p_ingest.add_argument("--model", default=None)
    p_ingest.set_defaults(func=_cmd_ingest_jsonl)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
