"""Typed domain and API schemas for Harmony Memory."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

MemoryStatus = Literal["current", "past", "retracted"]
MemoryCategory = Literal[
    "preference",
    "identity",
    "location",
    "work",
    "relationship",
    "event",
    "plan",
    "instruction",
    "health",
    "finance",
    "religion",
    "minor_child",
    "fiction",
    "other",
]
SensitivityLabel = Literal["none", "health", "finance", "religion", "minor_child", "secret"]


class ConversationTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class MemoryRecord(BaseModel):
    memory_id: str
    user_id: str
    conversation_id: str | None = None
    statement: str
    category: MemoryCategory = "other"
    status: MemoryStatus = "current"
    pinned: bool = False
    sensitivity: SensitivityLabel = "none"
    explicit_consent: bool = False
    speaker_subject: str = "user"
    source_quote: str
    supersedes_id: str | None = None
    superseded_by_id: str | None = None
    created_at: str
    updated_at: str
    conversation_at: str | None = None


class MemoryHit(BaseModel):
    memory: MemoryRecord
    score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0
    reason: str = ""


class RetrievalResult(BaseModel):
    user_id: str
    query: str
    hits: list[MemoryHit]
    pinned_preferences: list[MemoryRecord] = Field(default_factory=list)
    retrieval_ms: float
    used_embeddings: bool
    degraded_reason: str | None = None


class ExtractedCandidate(BaseModel):
    action: Literal["add", "update", "retract", "forget"] = "add"
    statement: str = Field(min_length=1)
    category: MemoryCategory = "other"
    pinned: bool = False
    sensitivity: SensitivityLabel = "none"
    explicit_consent: bool = False
    speaker_subject: str = "user"
    source_quote: str = Field(min_length=1)
    updates_target_id: str | None = None
    updates_statement_hint: str | None = None
    forget_query: str | None = None


class ExtractionBatchOutput(BaseModel):
    do_not_save_chat: bool = False
    forget_requests: list[str] = Field(default_factory=list)
    candidates: list[ExtractedCandidate] = Field(default_factory=list)


class ForgetResult(BaseModel):
    user_id: str
    query: str
    deleted_ids: list[str] = Field(default_factory=list)
    deleted_statements: list[str] = Field(default_factory=list)
    redacted_turns: int = 0
    tombstones_created: int = 0
    latency_ms: float = 0.0


class IngestConversationRequest(BaseModel):
    conversation_id: str
    user_id: str
    started_at: str | None = None
    messages: list[ConversationTurn] = Field(min_length=1)
    generate_reply: bool = False
    save_turns: bool = True
    link_message_id: str | None = None


class IngestSummary(BaseModel):
    conversation_id: str
    user_id: str
    skipped_do_not_save: bool = False
    added_ids: list[str] = Field(default_factory=list)
    updated_pairs: list[tuple[str, str]] = Field(default_factory=list)
    forgotten_ids: list[str] = Field(default_factory=list)
    blocked_by_policy: list[str] = Field(default_factory=list)
    blocked_by_tombstone: list[str] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ChatTurnRequest(BaseModel):
    user_id: str
    conversation_id: str
    message: str = Field(min_length=1)
    started_at: str | None = None
    learn_sync: bool = False


class ChatTurnResponse(BaseModel):
    user_id: str
    conversation_id: str
    assistant_reply: str
    retrieval_ms: float
    total_ms: float
    used_memories: list[MemoryRecord] = Field(default_factory=list)
    forgotten: ForgetResult | None = None
    do_not_save_active: bool = False
    learning_pending: bool = False
    learned_sync: IngestSummary | None = None
    learning_error: str | None = None
