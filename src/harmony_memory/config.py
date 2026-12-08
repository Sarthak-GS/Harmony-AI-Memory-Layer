"""Runtime configuration loaded cleanly from `.env` and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

SensitivityPolicy = Literal["strict", "consent", "permissive"]
ProviderName = Literal["openrouter", "groq", "openai_compat", "mock"]


def _env_bool(value: str | None, default: bool) -> bool:
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(value: str | None, default: int, minimum: int = 1) -> int:
    if value is None or not value.strip():
        return default
    parsed = int(value.strip())
    return max(minimum, parsed)


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable configuration for the Harmony Memory layer."""

    llm_provider: ProviderName
    chat_api_key: str
    chat_base_url: str
    chat_model: str
    chat_timeout_s: float
    ollama_base_url: str
    ollama_embed_model: str
    ollama_embed_api_key: str
    enable_embeddings: bool
    embed_timeout_ms: int
    sensitivity_policy: SensitivityPolicy
    retrieval_budget_ms: int
    db_path: Path
    host: str
    port: int
    assistant_reply_enabled: bool = True


def load_settings(env_file: str | Path | None = None) -> Settings:
    """Load configuration from `.env` (if present) and process environment."""
    if env_file is not None:
        load_dotenv(dotenv_path=Path(env_file), override=False)
    else:
        local_env = Path.cwd() / ".env"
        if local_env.exists():
            load_dotenv(dotenv_path=local_env, override=False)
        else:
            repo_env = Path(__file__).resolve().parents[2] / ".env"
            if repo_env.exists():
                load_dotenv(dotenv_path=repo_env, override=False)

    provider_raw = (os.getenv("HARMONY_LLM_PROVIDER") or "openrouter").strip().lower()
    if provider_raw not in {"openrouter", "groq", "openai_compat", "mock"}:
        provider_raw = "openrouter"
    provider: ProviderName = provider_raw  # type: ignore[assignment]

    if provider == "groq":
        chat_api_key = os.getenv("GROQ_API_KEY", "").strip()
        chat_base_url = (os.getenv("GROQ_BASE_URL") or "https://api.groq.com/openai/v1").rstrip("/")
        chat_model = (os.getenv("HARMONY_CHAT_MODEL") or os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b").strip()
    elif provider == "openai_compat":
        chat_api_key = os.getenv("OPENAI_API_KEY", "").strip()
        chat_base_url = (os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        chat_model = (os.getenv("HARMONY_CHAT_MODEL") or "gpt-4o-mini").strip()
    elif provider == "mock":
        chat_api_key = "mock"
        chat_base_url = "mock://local"
        chat_model = "deterministic-local"
    else:
        chat_api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        chat_base_url = (os.getenv("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1").rstrip("/")
        chat_model = (
            os.getenv("HARMONY_CHAT_MODEL")
            or os.getenv("OPENROUTER_MODEL")
            or "nvidia/nemotron-3.5-super-vl:free"
        ).strip()

    policy_raw = (os.getenv("HARMONY_SENSITIVITY_POLICY") or "consent").strip().lower()
    if policy_raw not in {"strict", "consent", "permissive"}:
        policy_raw = "consent"
    sensitivity_policy: SensitivityPolicy = policy_raw  # type: ignore[assignment]

    default_db = Path(__file__).resolve().parents[2] / "data" / "harmony_memory.db"
    db_path = Path(os.getenv("HARMONY_DB_PATH") or str(default_db)).expanduser().resolve()

    return Settings(
        llm_provider=provider,
        chat_api_key=chat_api_key,
        chat_base_url=chat_base_url,
        chat_model=chat_model,
        chat_timeout_s=float(_env_int(os.getenv("HARMONY_CHAT_TIMEOUT_S"), 45, minimum=5)),
        ollama_base_url=(os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434/v1").rstrip("/"),
        ollama_embed_model=(os.getenv("OLLAMA_EMBED_MODEL") or "nomic-embed-text:latest").strip(),
        ollama_embed_api_key=(os.getenv("OLLAMA_EMBED_API_KEY") or "ollama").strip(),
        enable_embeddings=_env_bool(os.getenv("HARMONY_ENABLE_EMBEDDINGS"), True),
        embed_timeout_ms=_env_int(os.getenv("HARMONY_EMBED_TIMEOUT_MS"), 120, minimum=20),
        sensitivity_policy=sensitivity_policy,
        retrieval_budget_ms=_env_int(os.getenv("HARMONY_RETRIEVAL_BUDGET_MS"), 250, minimum=50),
        db_path=db_path,
        host=(os.getenv("HARMONY_HOST") or "127.0.0.1").strip(),
        port=_env_int(os.getenv("HARMONY_PORT"), 8000, minimum=1),
        assistant_reply_enabled=_env_bool(os.getenv("HARMONY_ASSISTANT_REPLY"), True),
    )
