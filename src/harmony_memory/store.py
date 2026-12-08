"""SQLite WAL + FTS5 + vector storage with atomic forget, tombstones, and version history."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

from harmony_memory.models import (
    ForgetResult,
    MemoryCategory,
    MemoryHit,
    MemoryRecord,
    MemoryStatus,
    SensitivityLabel,
)
from harmony_memory.policy import token_containment, token_jaccard, tokenize


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(va, vb) / denom)


class MemoryStore:
    """Thread-safe local SQLite store backing memories, history, messages, and tombstones."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;
                PRAGMA foreign_keys=ON;

                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    started_at TEXT,
                    do_not_save INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    message_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    redacted INTEGER NOT NULL DEFAULT 0,
                    extracted_memory_ids TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_user_conv
                    ON messages(user_id, conversation_id, created_at);

                CREATE TABLE IF NOT EXISTS memories (
                    memory_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    conversation_id TEXT,
                    statement TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'other',
                    status TEXT NOT NULL DEFAULT 'current',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    sensitivity TEXT NOT NULL DEFAULT 'none',
                    explicit_consent INTEGER NOT NULL DEFAULT 0,
                    speaker_subject TEXT NOT NULL DEFAULT 'user',
                    source_quote TEXT NOT NULL,
                    supersedes_id TEXT,
                    superseded_by_id TEXT,
                    embedding_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    conversation_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_memories_user_status
                    ON memories(user_id, status, updated_at);

                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    memory_id UNINDEXED,
                    user_id UNINDEXED,
                    statement,
                    source_quote,
                    category
                );

                CREATE TABLE IF NOT EXISTS tombstones (
                    tombstone_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    canonical_text TEXT NOT NULL,
                    keywords_json TEXT NOT NULL,
                    embedding_json TEXT,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_tombstones_user
                    ON tombstones(user_id);

                CREATE TABLE IF NOT EXISTS metrics_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    operation TEXT NOT NULL,
                    user_id TEXT,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                """
            )

    def _row_to_memory(self, row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            memory_id=row["memory_id"],
            user_id=row["user_id"],
            conversation_id=row["conversation_id"],
            statement=row["statement"],
            category=row["category"],
            status=row["status"],
            pinned=bool(row["pinned"]),
            sensitivity=row["sensitivity"],
            explicit_consent=bool(row["explicit_consent"]),
            speaker_subject=row["speaker_subject"],
            source_quote=row["source_quote"],
            supersedes_id=row["supersedes_id"],
            superseded_by_id=row["superseded_by_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            conversation_at=row["conversation_at"],
        )

    def mark_conversation(
        self,
        *,
        conversation_id: str,
        user_id: str,
        started_at: str | None = None,
        do_not_save: bool = False,
    ) -> None:
        with self._lock, self._conn:
            existing = self._conn.execute(
                "SELECT do_not_save FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if existing is None:
                self._conn.execute(
                    """
                    INSERT INTO conversations(conversation_id, user_id, started_at, do_not_save, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (conversation_id, user_id, started_at, int(do_not_save), _now_iso()),
                )
            elif do_not_save and not existing["do_not_save"]:
                self._conn.execute(
                    "UPDATE conversations SET do_not_save = 1 WHERE conversation_id = ?",
                    (conversation_id,),
                )
                # Ensure zero turns from a newly marked do-not-save chat remain.
                self._conn.execute(
                    "DELETE FROM messages WHERE conversation_id = ? AND user_id = ?",
                    (conversation_id, user_id),
                )

    def is_do_not_save(self, conversation_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT do_not_save FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            return bool(row and row["do_not_save"])

    def save_message(
        self,
        *,
        user_id: str,
        conversation_id: str,
        role: str,
        content: str,
        extracted_memory_ids: Iterable[str] = (),
    ) -> str | None:
        if self.is_do_not_save(conversation_id):
            return None
        msg_id = _new_id("msg")
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO messages(message_id, user_id, conversation_id, role, content, extracted_memory_ids, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (msg_id, user_id, conversation_id, role, content, json.dumps(list(extracted_memory_ids)), _now_iso()),
            )
        return msg_id

    def update_message_memories(self, message_id: str, extracted_memory_ids: Iterable[str]) -> None:
        ids_json = json.dumps(list(extracted_memory_ids))
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE messages SET extracted_memory_ids = ? WHERE message_id = ?",
                (ids_json, message_id),
            )

    def link_latest_user_message(
        self,
        *,
        user_id: str,
        conversation_id: str,
        content: str,
        extracted_memory_ids: Iterable[str],
    ) -> None:
        ids = list(extracted_memory_ids)
        if not ids:
            return
        with self._lock, self._conn:
            row = self._conn.execute(
                """
                SELECT message_id FROM messages
                WHERE user_id = ? AND conversation_id = ? AND role = 'user' AND content = ? AND redacted = 0
                ORDER BY rowid DESC LIMIT 1
                """,
                (user_id, conversation_id, content),
            ).fetchone()
            if row is not None:
                self._conn.execute(
                    "UPDATE messages SET extracted_memory_ids = ? WHERE message_id = ?",
                    (json.dumps(ids), row["message_id"]),
                )

    def get_recent_messages(self, user_id: str, conversation_id: str, limit: int = 8) -> list[dict[str, str]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT role, content, extracted_memory_ids
                FROM messages
                WHERE user_id = ? AND conversation_id = ? AND redacted = 0
                ORDER BY rowid DESC
                LIMIT ?
                """,
                (user_id, conversation_id, limit),
            ).fetchall()
        out: list[dict[str, str]] = []
        for r in reversed(rows):
            out.append({
                "role": r["role"],
                "content": r["content"],
                "extracted_memory_ids": r["extracted_memory_ids"],
            })
        return out

    def check_tombstone_conflict(
        self,
        *,
        user_id: str,
        statement: str,
        embedding: list[float] | None = None,
    ) -> str | None:
        """Return matching tombstone reason if statement restates forgotten content."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT tombstone_id, canonical_text, keywords_json, embedding_json, reason FROM tombstones WHERE user_id = ?",
                (user_id,),
            ).fetchall()
        cand_tokens = set(tokenize(statement))
        for row in rows:
            canonical = row["canonical_text"]
            if (
                token_jaccard(statement, canonical) >= 0.45
                or token_containment(canonical, statement) >= 0.72
                or token_containment(statement, canonical) >= 0.72
            ):
                return f"Matches tombstone '{canonical}'"
            kws = set(json.loads(row["keywords_json"]))
            if kws and len(kws & cand_tokens) >= min(2, len(kws)) and (len(kws & cand_tokens) / max(1, len(kws))) >= 0.65:
                return f"Matches forgotten keywords ({', '.join(sorted(kws & cand_tokens))})"
            if embedding and row["embedding_json"]:
                t_vec = json.loads(row["embedding_json"])
                if _cosine(embedding, t_vec) >= 0.78:
                    return f"Semantically matches forgotten topic '{canonical}'"
        return None

    def add_memory(
        self,
        *,
        user_id: str,
        conversation_id: str | None,
        statement: str,
        category: MemoryCategory,
        pinned: bool,
        sensitivity: SensitivityLabel,
        explicit_consent: bool,
        speaker_subject: str,
        source_quote: str,
        embedding: list[float] | None,
        conversation_at: str | None = None,
        supersedes_id: str | None = None,
        old_new_status: MemoryStatus = "past",
    ) -> MemoryRecord:
        now = _now_iso()
        memory_id = _new_id("mem")
        emb_json = json.dumps(embedding) if embedding is not None else None
        with self._lock, self._conn:
            if supersedes_id is not None:
                self._conn.execute(
                    """
                    UPDATE memories
                    SET status = ?, superseded_by_id = ?, updated_at = ?
                    WHERE memory_id = ? AND user_id = ?
                    """,
                    (old_new_status, memory_id, now, supersedes_id, user_id),
                )
            self._conn.execute(
                """
                INSERT INTO memories(
                    memory_id, user_id, conversation_id, statement, category, status,
                    pinned, sensitivity, explicit_consent, speaker_subject, source_quote,
                    supersedes_id, superseded_by_id, embedding_json, created_at, updated_at, conversation_at
                )
                VALUES (?, ?, ?, ?, ?, 'current', ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?)
                """,
                (
                    memory_id,
                    user_id,
                    conversation_id,
                    statement,
                    category,
                    int(pinned),
                    sensitivity,
                    int(explicit_consent),
                    speaker_subject,
                    source_quote,
                    supersedes_id,
                    emb_json,
                    now,
                    now,
                    conversation_at,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO memories_fts(memory_id, user_id, statement, source_quote, category)
                VALUES (?, ?, ?, ?, ?)
                """,
                (memory_id, user_id, statement, source_quote, category),
            )
        rec = self.get_memory(user_id, memory_id)
        assert rec is not None
        return rec

    def retract_memory(self, user_id: str, memory_id: str) -> bool:
        now = _now_iso()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE memories SET status = 'retracted', updated_at = ? WHERE memory_id = ? AND user_id = ?",
                (now, memory_id, user_id),
            )
            return cur.rowcount > 0

    def get_memory(self, user_id: str, memory_id: str) -> MemoryRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE user_id = ? AND memory_id = ?",
                (user_id, memory_id),
            ).fetchone()
            return self._row_to_memory(row) if row is not None else None

    def list_memories(
        self,
        user_id: str,
        *,
        status: MemoryStatus | str = "current",
        limit: int = 100,
    ) -> list[MemoryRecord]:
        with self._lock:
            if status == "all":
                rows = self._conn.execute(
                    "SELECT * FROM memories WHERE user_id = ? ORDER BY updated_at DESC, rowid DESC LIMIT ?",
                    (user_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM memories WHERE user_id = ? AND status = ? ORDER BY updated_at DESC, rowid DESC LIMIT ?",
                    (user_id, status, limit),
                ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def get_history(self, user_id: str, memory_id: str) -> list[MemoryRecord]:
        """Walk the entire supersedes <-> superseded_by chain for a memory."""
        start = self.get_memory(user_id, memory_id)
        if start is None:
            return []
        chain: list[MemoryRecord] = [start]
        seen = {start.memory_id}
        # Walk backwards
        cur = start
        while cur.supersedes_id and cur.supersedes_id not in seen:
            prev = self.get_memory(user_id, cur.supersedes_id)
            if prev is None:
                break
            chain.append(prev)
            seen.add(prev.memory_id)
            cur = prev
        # Walk forwards
        head = start
        while head.superseded_by_id and head.superseded_by_id not in seen:
            nxt = self.get_memory(user_id, head.superseded_by_id)
            if nxt is None:
                break
            chain.insert(0, nxt)
            seen.add(nxt.memory_id)
            head = nxt
        return chain

    def find_matching_memories_for_forget(
        self,
        user_id: str,
        query: str,
        query_embedding: list[float] | None = None,
    ) -> list[MemoryRecord]:
        """Locate all memories (current or past) matching a user's forget target."""
        all_mems = self.list_memories(user_id, status="all", limit=500)
        if not all_mems:
            return []
        q_tokens = set(tokenize(query))
        if query.strip().lower() in {"everything", "all", "all memories", "all my memories"}:
            return all_mems

        fts_ids = self._fts_match_ids(user_id, query)
        with self._lock:
            emb_rows = {
                r["memory_id"]: json.loads(r["embedding_json"])
                for r in self._conn.execute(
                    "SELECT memory_id, embedding_json FROM memories WHERE user_id = ? AND embedding_json IS NOT NULL",
                    (user_id,),
                ).fetchall()
            }

        matches: list[MemoryRecord] = []
        for mem in all_mems:
            if mem.memory_id in fts_ids:
                matches.append(mem)
                continue
            combined = f"{mem.statement} {mem.source_quote}"
            if (
                token_containment(query, combined) >= 0.5
                or token_jaccard(query, mem.statement) >= 0.35
                or (q_tokens and q_tokens <= set(tokenize(combined)))
            ):
                matches.append(mem)
                continue
            if query_embedding and mem.memory_id in emb_rows:
                if _cosine(query_embedding, emb_rows[mem.memory_id]) >= 0.68:
                    matches.append(mem)
        return matches

    def _fts_match_ids(self, user_id: str, query: str) -> dict[str, float]:
        tokens = tokenize(query)
        if not tokens:
            return {}
        fts_expr = " OR ".join(f'"{t}"' for t in tokens[:12])
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT memory_id, bm25(memories_fts) AS rank
                FROM memories_fts
                WHERE user_id = ? AND memories_fts MATCH ?
                ORDER BY rank
                LIMIT 50
                """,
                (user_id, fts_expr),
            ).fetchall()
        # bm25() returns negative numbers where more negative == better match.
        scores: dict[str, float] = {}
        for r in rows:
            raw = float(r["rank"])
            scores[r["memory_id"]] = 1.0 / (1.0 + max(0.0, raw + 10.0)) if raw >= 0 else min(1.0, abs(raw) / (abs(raw) + 2.0))
        return scores

    def search_memories(
        self,
        *,
        user_id: str,
        query: str,
        query_embedding: list[float] | None = None,
        top_k: int = 8,
        include_past: bool = False,
        min_score: float = 0.24,
    ) -> tuple[list[MemoryHit], list[MemoryRecord]]:
        """Hybrid BM25 (FTS5) + Cosine similarity search over user's stored memories."""
        status_filter = "all" if include_past else "current"
        with self._lock:
            if status_filter == "all":
                rows = self._conn.execute(
                    "SELECT * FROM memories WHERE user_id = ?",
                    (user_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM memories WHERE user_id = ? AND status = 'current'",
                    (user_id,),
                ).fetchall()

        if not rows:
            return [], []

        fts_scores = self._fts_match_ids(user_id, query)
        pinned: list[MemoryRecord] = []
        scored: list[MemoryHit] = []
        q_tokens = set(tokenize(query))

        for r in rows:
            mem = self._row_to_memory(r)
            if mem.pinned and mem.status == "current":
                pinned.append(mem)

            bm25_s = fts_scores.get(mem.memory_id, 0.0)
            # Lightweight lexical overlap boost for partial stems or exact substrings
            overlap = token_containment(query, mem.statement)
            lexical_s = max(bm25_s, overlap)

            vec_s = 0.0
            if query_embedding is not None and r["embedding_json"]:
                vec_s = max(0.0, _cosine(query_embedding, json.loads(r["embedding_json"])))

            if query_embedding is not None and r["embedding_json"]:
                combined = 0.45 * lexical_s + 0.55 * vec_s
            else:
                combined = lexical_s

            # Suppress irrelevant third-party fiction facts unless query talks about story/characters/allergy
            if mem.speaker_subject.startswith("character:") and overlap == 0.0 and vec_s < 0.58:
                continue

            if combined >= min_score or (q_tokens and overlap >= 0.4):
                reason = "hybrid(fts5+vector)" if vec_s > 0 else "lexical(fts5)"
                scored.append(
                    MemoryHit(
                        memory=mem,
                        score=round(combined, 4),
                        bm25_score=round(lexical_s, 4),
                        vector_score=round(vec_s, 4),
                        reason=reason,
                    )
                )

        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k], pinned

    def forget_by_ids_or_query(
        self,
        *,
        user_id: str,
        memory_ids: Iterable[str] = (),
        query: str = "",
        query_embedding: list[float] | None = None,
        reason: str = "user_requested_forget",
    ) -> ForgetResult:
        """Atomically delete matching memories, redact source messages, and store tombstones."""
        t0 = time.perf_counter()
        explicit_ids = list(memory_ids)
        targets: list[MemoryRecord] = []
        seen_ids: set[str] = set()

        for mid in explicit_ids:
            m = self.get_memory(user_id, mid)
            if m is not None and m.memory_id not in seen_ids:
                targets.append(m)
                seen_ids.add(m.memory_id)

        if query.strip():
            for m in self.find_matching_memories_for_forget(user_id, query, query_embedding):
                if m.memory_id not in seen_ids:
                    targets.append(m)
                    seen_ids.add(m.memory_id)

        # Also cascade to superseded ancestors of a deleted memory if directly linked to same fact
        # unless query specifically left unrelated memories untouched.
        deleted_ids: list[str] = []
        deleted_statements: list[str] = []
        redacted_turns = 0
        tombstones_created = 0
        now = _now_iso()

        with self._lock, self._conn:
            for mem in targets:
                deleted_ids.append(mem.memory_id)
                deleted_statements.append(mem.statement)
                # Unlink neighbor pointers before deletion so no dangling references remain
                self._conn.execute(
                    "UPDATE memories SET superseded_by_id = NULL WHERE superseded_by_id = ? AND user_id = ?",
                    (mem.memory_id, user_id),
                )
                self._conn.execute(
                    "UPDATE memories SET supersedes_id = NULL WHERE supersedes_id = ? AND user_id = ?",
                    (mem.memory_id, user_id),
                )
                row = self._conn.execute(
                    "SELECT embedding_json FROM memories WHERE memory_id = ?",
                    (mem.memory_id,),
                ).fetchone()
                emb_json = row["embedding_json"] if row else None
                self._conn.execute("DELETE FROM memories WHERE memory_id = ? AND user_id = ?", (mem.memory_id, user_id))
                self._conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (mem.memory_id,))

                kws = tokenize(mem.statement)
                self._conn.execute(
                    """
                    INSERT INTO tombstones(tombstone_id, user_id, canonical_text, keywords_json, embedding_json, reason, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (_new_id("tmb"), user_id, mem.statement, json.dumps(kws), emb_json, reason, now),
                )
                tombstones_created += 1

            # Even if no stored memory row matched (e.g., blocked earlier by sensitivity policy),
            # still record a tombstone and redact matching raw conversation turns when query is given!
            if query.strip() and not targets:
                kws = tokenize(query)
                if kws:
                    emb_json = json.dumps(query_embedding) if query_embedding is not None else None
                    self._conn.execute(
                        """
                        INSERT INTO tombstones(tombstone_id, user_id, canonical_text, keywords_json, embedding_json, reason, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (_new_id("tmb"), user_id, query.strip(), json.dumps(kws), emb_json, reason, now),
                    )
                    tombstones_created += 1

            # Redact stored messages quoting/matching forgotten facts so raw history cannot resurface them.
            msg_rows = self._conn.execute(
                "SELECT message_id, content, extracted_memory_ids FROM messages WHERE user_id = ? AND redacted = 0",
                (user_id,),
            ).fetchall()
            forget_terms = [t for m in targets for t in [m.source_quote, m.statement]]
            if query.strip():
                forget_terms.append(query.strip())
            q_tok = set(tokenize(query)) if query.strip() else set()
            for mr in msg_rows:
                extracted = json.loads(mr["extracted_memory_ids"])
                hit_by_id = any(mid in seen_ids for mid in extracted)
                hit_by_quote = any(
                    term and term.lower() in mr["content"].lower()
                    for term in forget_terms
                    if len(term) >= 6
                )
                hit_by_tok = bool(q_tok and len(q_tok & set(tokenize(mr["content"]))) >= max(1, min(2, len(q_tok))) and token_containment(query, mr["content"]) >= 0.65)
                if hit_by_id or hit_by_quote or hit_by_tok:
                    self._conn.execute(
                        "UPDATE messages SET content = '[REDACTED BY USER FORGET]', redacted = 1 WHERE message_id = ?",
                        (mr["message_id"],),
                    )
                    redacted_turns += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ForgetResult(
            user_id=user_id,
            query=query or ",".join(deleted_ids),
            deleted_ids=deleted_ids,
            deleted_statements=deleted_statements,
            redacted_turns=redacted_turns,
            tombstones_created=tombstones_created,
            latency_ms=round(elapsed_ms, 2),
        )

    def list_tombstones(self, user_id: str) -> list[dict[str, object]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT tombstone_id, canonical_text, reason, created_at FROM tombstones WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def record_metric(
        self,
        *,
        operation: str,
        user_id: str | None = None,
        latency_ms: float = 0.0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO metrics_log(operation, user_id, latency_ms, prompt_tokens, completion_tokens, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (operation, user_id, latency_ms, prompt_tokens, completion_tokens, _now_iso()),
            )

    def get_stats(self) -> dict[str, object]:
        with self._lock:
            mem_counts = dict(
                self._conn.execute(
                    "SELECT status, COUNT(*) FROM memories GROUP BY status"
                ).fetchall()
            )
            users_count = self._conn.execute(
                "SELECT COUNT(DISTINCT user_id) FROM memories"
            ).fetchone()[0]
            tombstones_count = self._conn.execute(
                "SELECT COUNT(*) FROM tombstones"
            ).fetchone()[0]
            ret_rows = [
                float(r[0])
                for r in self._conn.execute(
                    "SELECT latency_ms FROM metrics_log WHERE operation = 'retrieve' ORDER BY id DESC LIMIT 500"
                ).fetchall()
            ]
            tok_row = self._conn.execute(
                "SELECT COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0), COUNT(*) FROM metrics_log WHERE operation = 'extract'"
            ).fetchone()

        ret_sorted = sorted(ret_rows)
        p50 = ret_sorted[len(ret_sorted) // 2] if ret_sorted else 0.0
        p95 = ret_sorted[min(len(ret_sorted) - 1, int(len(ret_sorted) * 0.95))] if ret_sorted else 0.0
        max_ms = ret_sorted[-1] if ret_sorted else 0.0
        prompt_sum, comp_sum, extract_calls = tok_row[0], tok_row[1], tok_row[2]
        # Reference cost at low-cost model pricing ($0.15/1M in, $0.60/1M out) vs $0.00 on free tiers
        est_paid_usd = (prompt_sum * 0.15 + comp_sum * 0.60) / 1_000_000.0
        per_extract_usd = (est_paid_usd / extract_calls) if extract_calls else 0.0
        return {
            "users_with_memories": users_count,
            "memory_counts": mem_counts,
            "tombstones": tombstones_count,
            "retrieval_samples": len(ret_rows),
            "retrieval_p50_ms": round(p50, 2),
            "retrieval_p95_ms": round(p95, 2),
            "retrieval_max_ms": round(max_ms, 2),
            "extraction_calls": extract_calls,
            "total_prompt_tokens": prompt_sum,
            "total_completion_tokens": comp_sum,
            "estimated_cost_per_extraction_usd": round(per_extract_usd, 6),
            "estimated_cost_10_chats_per_user_usd": round(per_extract_usd * 10, 5),
        }
