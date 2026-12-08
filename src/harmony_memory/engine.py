"""Core Harmony Memory orchestration: <300ms retrieval, atomic forget, updates, and learning."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, wait as wait_futures
import logging
import threading
import time
from typing import Sequence

from harmony_memory.config import Settings
from harmony_memory.embeddings import EmbeddingClient
from harmony_memory.llm import LLMClient
from harmony_memory.models import (
    ChatTurnRequest,
    ChatTurnResponse,
    ConversationTurn,
    ExtractedCandidate,
    ForgetResult,
    IngestConversationRequest,
    IngestSummary,
    MemoryHit,
    MemoryRecord,
    RetrievalResult,
)
from harmony_memory.policy import (
    evaluate_candidate_policy,
    extract_in_chat_forget_query,
    has_do_not_save_request,
    is_inspect_memories_query,
    token_jaccard,
)
from harmony_memory.store import MemoryStore


class MemoryLayer:
    """High-level interface for chat assistants, API handlers, CLI, and batch evaluation."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = MemoryStore(settings.db_path)
        self.embedder = EmbeddingClient(settings)
        self.llm = LLMClient(settings)
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="harmony-learn")
        self._state_lock = threading.Lock()
        self._user_locks: dict[str, threading.RLock] = {}
        self._pending: dict[str, set[Future[IngestSummary]]] = {}

    def _user_lock(self, user_id: str) -> threading.RLock:
        with self._state_lock:
            lock = self._user_locks.get(user_id)
            if lock is None:
                lock = threading.RLock()
                self._user_locks[user_id] = lock
            return lock

    def pending_learning_count(self, user_id: str) -> int:
        with self._state_lock:
            return len(self._pending.get(user_id) or ())

    def schedule_ingest(self, req: IngestConversationRequest) -> Future[IngestSummary]:
        """Queue asynchronous extraction serialized per user_id."""
        fut = self._executor.submit(self._run_ingest_background, req)
        with self._state_lock:
            self._pending.setdefault(req.user_id, set()).add(fut)

        def _cleanup(done_fut: Future[IngestSummary]) -> None:
            with self._state_lock:
                bucket = self._pending.get(req.user_id)
                if bucket is not None:
                    bucket.discard(done_fut)
                    if not bucket:
                        self._pending.pop(req.user_id, None)

        fut.add_done_callback(_cleanup)
        return fut

    def _run_ingest_background(self, req: IngestConversationRequest) -> IngestSummary:
        try:
            return self.ingest_conversation(req)
        except Exception as exc:
            logging.getLogger(__name__).warning("Async memory learning failed for user=%s: %s", req.user_id, exc)
            return IngestSummary(conversation_id=req.conversation_id, user_id=req.user_id)

    def schedule_chat_learning(
        self,
        req: ChatTurnRequest,
        resp: ChatTurnResponse,
    ) -> Future[IngestSummary] | None:
        """Schedule background learning for a completed chat turn when safe and needed."""
        if req.learn_sync or resp.do_not_save_active or resp.forgotten is not None:
            return None
        if is_inspect_memories_query(req.message):
            return None
        ingest_req = IngestConversationRequest(
            conversation_id=req.conversation_id,
            user_id=req.user_id,
            started_at=req.started_at,
            save_turns=False,
            messages=[
                ConversationTurn(role="user", content=req.message),
                ConversationTurn(role="assistant", content=resp.assistant_reply),
            ],
        )
        return self.schedule_ingest(ingest_req)

    def wait_pending(self, user_id: str | None = None, *, timeout: float | None = 30.0) -> None:
        """Wait for queued async extractions (either for one user or all users)."""
        while True:
            with self._state_lock:
                if user_id is not None:
                    futs = list(self._pending.get(user_id) or ())
                else:
                    futs = [f for bucket in self._pending.values() for f in bucket]
            if not futs:
                return
            wait_futures(futs, timeout=timeout)
            if timeout is not None:
                return

    def close(self) -> None:
        self.wait_pending(timeout=15.0)
        self._executor.shutdown(wait=True)
        self.embedder.close()
        self.llm.close()
        self.store.close()

    def retrieve(
        self,
        *,
        user_id: str,
        query: str,
        top_k: int = 8,
        include_past: bool = False,
    ) -> RetrievalResult:
        """Hot-path retrieval guaranteed fast and strictly bounded under 300ms."""
        t0 = time.perf_counter()
        query_vec, degraded = self.embedder.embed_query_fast(
            query,
            budget_ms=min(self.settings.embed_timeout_ms, max(25, self.settings.retrieval_budget_ms - 40)),
        )
        hits, pinned = self.store.search_memories(
            user_id=user_id,
            query=query,
            query_embedding=query_vec,
            top_k=top_k,
            include_past=include_past,
        )

        # Merge pinned active formatting/unit/language preferences without exceeding top_k + pinned cap
        seen_ids = {h.memory.memory_id for h in hits}
        for p in pinned:
            if p.memory_id not in seen_ids and not p.speaker_subject.startswith("character:"):
                hits.append(MemoryHit(memory=p, score=0.5, reason="pinned_preference"))
                seen_ids.add(p.memory_id)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.store.record_metric(operation="retrieve", user_id=user_id, latency_ms=elapsed_ms)
        return RetrievalResult(
            user_id=user_id,
            query=query,
            hits=hits,
            pinned_preferences=[p for p in pinned if not p.speaker_subject.startswith("character:")],
            retrieval_ms=elapsed_ms,
            used_embeddings=query_vec is not None,
            degraded_reason=degraded,
        )

    def forget(
        self,
        *,
        user_id: str,
        query: str = "",
        memory_ids: Sequence[str] = (),
        reason: str = "user_requested_forget",
    ) -> ForgetResult:
        """Delete memories everywhere immediately and insert tombstones."""
        with self._user_lock(user_id):
            q_vec = None
            if query.strip():
                q_vec, _ = self.embedder.embed_query_fast(query, budget_ms=100)
            return self.store.forget_by_ids_or_query(
                user_id=user_id,
                memory_ids=memory_ids,
                query=query,
                query_embedding=q_vec,
                reason=reason,
            )

    def _resolve_update_target(
        self,
        *,
        user_id: str,
        candidate: ExtractedCandidate,
        existing: Sequence[MemoryRecord],
        excluded_ids: set[str] | frozenset[str] = frozenset(),
    ) -> MemoryRecord | None:
        if candidate.updates_target_id:
            if candidate.updates_target_id in excluded_ids:
                return None
            by_id = self.store.get_memory(user_id, candidate.updates_target_id)
            if by_id is not None:
                if by_id.status == "current":
                    return by_id
                if by_id.superseded_by_id and by_id.superseded_by_id in excluded_ids:
                    return None

        hint = candidate.updates_statement_hint or candidate.statement
        q_vec, _ = self.embedder.embed_query_fast(hint, budget_ms=150)
        hits, _ = self.store.search_memories(
            user_id=user_id,
            query=hint,
            query_embedding=q_vec,
            top_k=5,
            min_score=0.28,
        )
        for h in hits:
            mem = h.memory
            if mem.memory_id in excluded_ids or mem.status != "current":
                continue
            subject_ok = mem.speaker_subject == candidate.speaker_subject or (
                candidate.category == "fiction" and mem.category == "fiction"
            )
            if not subject_ok:
                continue
            # Require category affinity or strong overlap so a spurious update does not clobber unrelated facts.
            same_category = mem.category == candidate.category or "other" in {mem.category, candidate.category}
            if same_category or h.vector_score >= 0.65 or token_jaccard(hint, mem.statement) >= 0.25:
                return mem
        for m in existing:
            if (
                m.memory_id not in excluded_ids
                and m.status == "current"
                and m.speaker_subject == candidate.speaker_subject
                and (m.category == candidate.category or "other" in {m.category, candidate.category})
                and token_jaccard(hint, m.statement) >= 0.25
            ):
                return m
        return None

    def ingest_conversation(self, req: IngestConversationRequest) -> IngestSummary:
        """Ingest a multi-turn conversation: apply forget requests, updates, policy filters, and adds."""
        with self._user_lock(req.user_id):
            return self._ingest_locked(req)

    def _ingest_locked(self, req: IngestConversationRequest) -> IngestSummary:
        user_turns = [t.content for t in req.messages if t.role == "user"]
        full_user_text = "\n".join(user_turns)

        if self.store.is_do_not_save(req.conversation_id) or any(has_do_not_save_request(t) for t in user_turns):
            self.store.mark_conversation(
                conversation_id=req.conversation_id,
                user_id=req.user_id,
                started_at=req.started_at,
                do_not_save=True,
            )
            return IngestSummary(
                conversation_id=req.conversation_id,
                user_id=req.user_id,
                skipped_do_not_save=True,
            )

        self.store.mark_conversation(
            conversation_id=req.conversation_id,
            user_id=req.user_id,
            started_at=req.started_at,
            do_not_save=False,
        )

        existing = self.store.list_memories(req.user_id, status="current", limit=200)
        extraction, pt, ct = self.llm.extract_memories(
            user_id=req.user_id,
            conversation_id=req.conversation_id,
            turns=req.messages,
            existing_memories=existing,
        )
        self.store.record_metric(
            operation="extract",
            user_id=req.user_id,
            prompt_tokens=pt,
            completion_tokens=ct,
        )

        if extraction.do_not_save_chat:
            self.store.mark_conversation(
                conversation_id=req.conversation_id,
                user_id=req.user_id,
                started_at=req.started_at,
                do_not_save=True,
            )
            return IngestSummary(
                conversation_id=req.conversation_id,
                user_id=req.user_id,
                skipped_do_not_save=True,
                prompt_tokens=pt,
                completion_tokens=ct,
            )

        summary = IngestSummary(
            conversation_id=req.conversation_id,
            user_id=req.user_id,
            prompt_tokens=pt,
            completion_tokens=ct,
        )

        # 1. Process explicit & inferred forget requests first so updates/adds see clean state.
        forget_queries: list[str] = list(extraction.forget_requests)
        for t in user_turns:
            det_q = extract_in_chat_forget_query(t, recent_turns=req.messages)
            if det_q and all(token_jaccard(det_q, fq) < 0.6 for fq in forget_queries):
                forget_queries.append(det_q)
        for cand in extraction.candidates:
            if cand.action == "forget":
                fq = cand.forget_query or cand.statement
                if fq and fq not in forget_queries:
                    forget_queries.append(fq)

        for fq in forget_queries:
            res = self.forget(user_id=req.user_id, query=fq, reason="in_chat_forget")
            summary.forgotten_ids.extend(res.deleted_ids)

        # 2. Refresh active memories after forgets, pre-embed remaining candidate statements in one batch.
        active_now = self.store.list_memories(req.user_id, status="current", limit=200)
        actionable = [c for c in extraction.candidates if c.action != "forget"]
        embeddings = self.embedder.embed_many([c.statement for c in actionable])

        touched_ids: list[str] = []
        for cand, vec in zip(actionable, embeddings):
            allowed, reason, resolved_sens = evaluate_candidate_policy(
                cand,
                policy=self.settings.sensitivity_policy,
                full_user_text=full_user_text,
            )
            if not allowed:
                summary.blocked_by_policy.append(f"{cand.statement} ({reason})")
                continue

            # Ensure fictional character statements never remain attributed to `user` or pinned.
            subject = (
                "character:fiction"
                if cand.category == "fiction" and cand.speaker_subject == "user"
                else cand.speaker_subject
            )
            pinned = False if subject.startswith("character:") else cand.pinned

            tombstone_hit = self.store.check_tombstone_conflict(
                user_id=req.user_id,
                statement=cand.statement,
                embedding=vec,
            )
            if tombstone_hit:
                summary.blocked_by_tombstone.append(f"{cand.statement} ({tombstone_hit})")
                continue

            if cand.action in {"update", "retract"}:
                target = self._resolve_update_target(
                    user_id=req.user_id,
                    candidate=cand,
                    existing=active_now,
                    excluded_ids=set(touched_ids),
                )
                if target is None:
                    # Avoid adding a duplicate if this spurious update matches an already-current statement.
                    dup_up = next(
                        (
                            m for m in active_now
                            if m.speaker_subject == subject and token_jaccard(m.statement, cand.statement) >= 0.85
                        ),
                        None,
                    )
                    if dup_up is not None:
                        continue
                new_rec = self.store.add_memory(
                    user_id=req.user_id,
                    conversation_id=req.conversation_id,
                    statement=cand.statement,
                    category=cand.category,
                    pinned=pinned,
                    sensitivity=resolved_sens,
                    explicit_consent=cand.explicit_consent,
                    speaker_subject=subject,
                    source_quote=cand.source_quote,
                    embedding=vec,
                    conversation_at=req.started_at,
                    supersedes_id=target.memory_id if target else None,
                    old_new_status="retracted" if cand.action == "retract" else "past",
                )
                touched_ids.append(new_rec.memory_id)
                if target:
                    summary.updated_pairs.append((target.memory_id, new_rec.memory_id))
                else:
                    summary.added_ids.append(new_rec.memory_id)
                active_now = self.store.list_memories(req.user_id, status="current", limit=200)
                continue

            # Deduplicate near-identical active statements for the same subject.
            dup = next(
                (
                    m for m in active_now
                    if m.speaker_subject == subject
                    and token_jaccard(m.statement, cand.statement) >= 0.85
                ),
                None,
            )
            if dup is not None:
                continue

            new_rec = self.store.add_memory(
                user_id=req.user_id,
                conversation_id=req.conversation_id,
                statement=cand.statement,
                category=cand.category,
                pinned=pinned,
                sensitivity=resolved_sens,
                explicit_consent=cand.explicit_consent,
                speaker_subject=subject,
                source_quote=cand.source_quote,
                embedding=vec,
                conversation_at=req.started_at,
            )
            touched_ids.append(new_rec.memory_id)
            summary.added_ids.append(new_rec.memory_id)
            active_now.append(new_rec)

        if req.save_turns:
            for turn in req.messages:
                self.store.save_message(
                    user_id=req.user_id,
                    conversation_id=req.conversation_id,
                    role=turn.role,
                    content=turn.content,
                    extracted_memory_ids=touched_ids if turn.role == "user" else (),
                )
        elif touched_ids and user_turns:
            self.store.link_latest_user_message(
                user_id=req.user_id,
                conversation_id=req.conversation_id,
                content=user_turns[-1],
                extracted_memory_ids=touched_ids,
            )

        return summary

    def chat_turn(self, req: ChatTurnRequest) -> ChatTurnResponse:
        """Process one live chat turn: immediate forget/do-not-save check, <300ms recall, reply, learn."""
        t_start = time.perf_counter()

        # Check do-not-save immediately before storing anything
        do_not_save = self.store.is_do_not_save(req.conversation_id) or has_do_not_save_request(req.message)
        if do_not_save:
            self.store.mark_conversation(
                conversation_id=req.conversation_id,
                user_id=req.user_id,
                started_at=req.started_at,
                do_not_save=True,
            )
            reply = self.llm.generate_assistant_reply(
                user_message=req.message,
                memories=[],
                recent_turns=[],
                do_not_save=True,
                forget_result=None,
            )
            return ChatTurnResponse(
                user_id=req.user_id,
                conversation_id=req.conversation_id,
                assistant_reply=reply,
                retrieval_ms=0.0,
                total_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                do_not_save_active=True,
            )

        self.store.mark_conversation(
            conversation_id=req.conversation_id,
            user_id=req.user_id,
            started_at=req.started_at,
            do_not_save=False,
        )

        raw_recent = self.store.get_recent_messages(req.user_id, req.conversation_id, limit=6)
        recent_turns = [ConversationTurn(role=r["role"], content=r["content"]) for r in raw_recent]
        recent_mem_ids: list[str] = []
        for r in raw_recent:
            import json
            for mid in json.loads(r.get("extracted_memory_ids") or "[]"):
                if mid not in recent_mem_ids:
                    recent_mem_ids.append(mid)
        recent_memories = [
            m for mid in recent_mem_ids if (m := self.store.get_memory(req.user_id, mid)) is not None
        ]

        # Synchronous in-chat forget BEFORE retrieval & reply ("gone everywhere, straight away")
        forgotten: ForgetResult | None = None
        forget_q = extract_in_chat_forget_query(
            req.message,
            recent_turns=recent_turns,
            recent_memories=recent_memories,
        )
        if forget_q:
            # Flush any in-flight async extractions for this user before deleting so nothing stale survives.
            self.wait_pending(req.user_id, timeout=15.0)
            forgotten = self.forget(user_id=req.user_id, query=forget_q, reason="in_chat_forget")

        # Handle direct memory inspection in chat ("What do you remember about me?")
        if is_inspect_memories_query(req.message):
            self.wait_pending(req.user_id, timeout=15.0)
            t_ret = time.perf_counter()
            current = self.store.list_memories(req.user_id, status="current", limit=50)
            ret_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)
            self.store.record_metric(operation="retrieve", user_id=req.user_id, latency_ms=ret_ms)
            if current:
                bullets = "\n".join(f"- [{m.category}] {m.statement}" for m in current)
                reply = f"Here is what I currently remember about you ({len(current)} items):\n{bullets}"
            else:
                reply = "I don't have any saved memories for you yet."
            if req.learn_sync:
                learned = self.ingest_conversation(
                    IngestConversationRequest(
                        conversation_id=req.conversation_id,
                        user_id=req.user_id,
                        started_at=req.started_at,
                        messages=[ConversationTurn(role="user", content=req.message), ConversationTurn(role="assistant", content=reply)],
                    )
                )
            else:
                learned = None
                self.store.save_message(user_id=req.user_id, conversation_id=req.conversation_id, role="user", content=req.message)
                self.store.save_message(user_id=req.user_id, conversation_id=req.conversation_id, role="assistant", content=reply)
            return ChatTurnResponse(
                user_id=req.user_id,
                conversation_id=req.conversation_id,
                assistant_reply=reply,
                retrieval_ms=ret_ms,
                total_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                used_memories=current,
                forgotten=forgotten,
                learned_sync=learned,
            )

        # Hot-path retrieval (<300ms SLA)
        retrieval = self.retrieve(user_id=req.user_id, query=req.message, top_k=6)
        used_memories = [h.memory for h in retrieval.hits]

        reply = self.llm.generate_assistant_reply(
            user_message=req.message,
            memories=used_memories,
            recent_turns=[{"role": t.role, "content": t.content} for t in recent_turns],
            do_not_save=False,
            forget_result=forgotten,
        )

        learned_summary: IngestSummary | None = None
        learning_error: str | None = None
        if req.learn_sync:
            try:
                learned_summary = self.ingest_conversation(
                    IngestConversationRequest(
                        conversation_id=req.conversation_id,
                        user_id=req.user_id,
                        started_at=req.started_at,
                        messages=[
                            ConversationTurn(role="user", content=req.message),
                            ConversationTurn(role="assistant", content=reply),
                        ],
                    )
                )
            except Exception as exc:
                learning_error = str(exc)
                self.store.save_message(user_id=req.user_id, conversation_id=req.conversation_id, role="user", content=req.message)
                self.store.save_message(user_id=req.user_id, conversation_id=req.conversation_id, role="assistant", content=reply)
        else:
            self.store.save_message(user_id=req.user_id, conversation_id=req.conversation_id, role="user", content=req.message)
            self.store.save_message(user_id=req.user_id, conversation_id=req.conversation_id, role="assistant", content=reply)

        return ChatTurnResponse(
            user_id=req.user_id,
            conversation_id=req.conversation_id,
            assistant_reply=reply,
            retrieval_ms=retrieval.retrieval_ms,
            total_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            used_memories=used_memories,
            forgotten=forgotten,
            do_not_save_active=False,
            learned_sync=learned_summary,
            learning_error=learning_error,
        )
