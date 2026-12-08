"""Runtime configuration loaded cleanly from `.env` and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values

SensitivityPolicy = Literal["strict", "consent", "permissive"]
ProviderName = Literal["openrouter", "groq", "gemini", "openai_compat", "mock"]
EmbedProvider = Literal["ollama", "openai"]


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
    embed_provider: EmbedProvider = "ollama"


def load_settings(env_file: str | Path | None = None) -> Settings:
    """Load configuration from `.env` (if present) and process environment."""
    target_env: Path | None = None
    if env_file is not None:
        candidate = Path(env_file)
        if candidate.exists():
            target_env = candidate
    else:
        local_env = Path.cwd() / ".env"
        repo_env = Path(__file__).resolve().parents[2] / ".env"
        if local_env.exists():
            target_env = local_env
        elif repo_env.exists():
            target_env = repo_env

    file_env: dict[str, str] = {}
    if target_env is not None:
        file_env = {
            k: v for k, v in dotenv_values(dotenv_path=target_env).items()
            if k and v is not None and v.strip()
        }

    def get_setting(key: str, *, prefer_env_file: bool = False) -> str:
        if prefer_env_file:
            return (file_env.get(key) or os.getenv(key) or "").strip()
        return (os.getenv(key) or file_env.get(key) or "").strip()

    raw_env_provider = get_setting("HARMONY_LLM_PROVIDER").lower()
    if raw_env_provider == "openai":
        raw_env_provider = "openai_compat"
    if raw_env_provider in {"openrouter", "groq", "gemini", "openai_compat", "mock"}:
        provider_raw = raw_env_provider
    elif get_setting("OPENROUTER_API_KEY", prefer_env_file=True):
        provider_raw = "openrouter"
    elif get_setting("GEMINI_API_KEYS", prefer_env_file=True) or get_setting("GEMINI_API_KEY", prefer_env_file=True):
        provider_raw = "gemini"
    elif get_setting("GROQ_API_KEY", prefer_env_file=True):
        provider_raw = "groq"
    elif get_setting("OPENAI_API_KEY", prefer_env_file=True):
        provider_raw = "openai_compat"
    else:
        provider_raw = "openrouter"
    provider: ProviderName = provider_raw  # type: ignore[assignment]

    if provider == "groq":
        chat_api_key = get_setting("GROQ_API_KEY", prefer_env_file=True)
        chat_base_url = (get_setting("GROQ_BASE_URL", prefer_env_file=True) or "https://api.groq.com/openai/v1").rstrip("/")
        chat_model = get_setting("HARMONY_CHAT_MODEL") or get_setting("GROQ_MODEL", prefer_env_file=True) or "openai/gpt-oss-120b"
    elif provider == "gemini":
        chat_api_key = get_setting("GEMINI_API_KEYS", prefer_env_file=True) or get_setting("GEMINI_API_KEY", prefer_env_file=True)
        chat_base_url = (
            get_setting("GEMINI_BASE_URL", prefer_env_file=True)
            or "https://generativelanguage.googleapis.com/v1beta/openai"
        ).rstrip("/")
        chat_model = get_setting("HARMONY_CHAT_MODEL") or get_setting("GEMINI_MODEL", prefer_env_file=True) or "gemini-2.5-flash-lite"
    elif provider == "openai_compat":
        chat_api_key = get_setting("OPENAI_API_KEY", prefer_env_file=True)
        chat_base_url = (get_setting("OPENAI_BASE_URL", prefer_env_file=True) or "https://api.openai.com/v1").rstrip("/")
        chat_model = get_setting("HARMONY_CHAT_MODEL") or get_setting("OPENAI_MODEL", prefer_env_file=True) or "gpt-4o-mini"
    elif provider == "mock":
        chat_api_key = "mock"
        chat_base_url = "mock://local"
        chat_model = "deterministic-local"
    else:
        chat_api_key = get_setting("OPENROUTER_API_KEY", prefer_env_file=True)
        chat_base_url = (get_setting("OPENROUTER_BASE_URL", prefer_env_file=True) or "https://openrouter.ai/api/v1").rstrip("/")
        chat_model = (
            get_setting("HARMONY_CHAT_MODEL")
            or get_setting("OPENROUTER_MODEL", prefer_env_file=True)
            or "nvidia/nemotron-3.5-super-vl:free"
        )

    policy_raw = (get_setting("HARMONY_SENSITIVITY_POLICY") or "consent").lower()
    if policy_raw not in {"strict", "consent", "permissive"}:
        policy_raw = "consent"
    sensitivity_policy: SensitivityPolicy = policy_raw  # type: ignore[assignment]

    repo_root = Path(__file__).resolve().parents[2]
    base_dir = repo_root if (repo_root / "pyproject.toml").exists() else Path.cwd()
    default_db = base_dir / "data" / "harmony_memory.db"
    db_path = Path(get_setting("HARMONY_DB_PATH") or str(default_db)).expanduser().resolve()

    raw_embed_prov = get_setting("HARMONY_EMBED_PROVIDER").lower()
    harmony_embed_model = get_setting("HARMONY_EMBED_MODEL")
    has_openai_embed_key = bool(
        get_setting("OPENAI_EMBED_API_KEY", prefer_env_file=True)
        or get_setting("OPENAI_API_KEY", prefer_env_file=True)
    )
    if raw_embed_prov in {"openai", "openai_compat"}:
        embed_provider: EmbedProvider = "openai"
    elif raw_embed_prov == "ollama":
        embed_provider = "ollama"
    elif provider == "openai_compat":
        embed_provider = "openai"
    elif harmony_embed_model and "nomic" not in harmony_embed_model.lower() and has_openai_embed_key:
        embed_provider = "openai"
    else:
        embed_provider = "ollama"

    if embed_provider == "openai":
        embed_base_url = (
            get_setting("OPENAI_EMBED_BASE_URL", prefer_env_file=True)
            or get_setting("OPENAI_BASE_URL", prefer_env_file=True)
            or "https://api.openai.com/v1"
        ).rstrip("/")
        embed_model = (
            get_setting("HARMONY_EMBED_MODEL")
            or get_setting("OPENAI_EMBED_MODEL", prefer_env_file=True)
            or "text-embedding-3-small"
        )
        embed_api_key = (
            get_setting("OPENAI_EMBED_API_KEY", prefer_env_file=True)
            or get_setting("OPENAI_API_KEY", prefer_env_file=True)
        )
        default_embed_timeout = 220
    else:
        embed_base_url = (get_setting("OLLAMA_BASE_URL", prefer_env_file=True) or "http://127.0.0.1:11434/v1").rstrip("/")
        embed_model = (
            get_setting("HARMONY_EMBED_MODEL")
            or get_setting("OLLAMA_EMBED_MODEL", prefer_env_file=True)
            or "nomic-embed-text:latest"
        )
        embed_api_key = get_setting("OLLAMA_EMBED_API_KEY", prefer_env_file=True) or "ollama"
        default_embed_timeout = 120

    return Settings(
        llm_provider=provider,
        chat_api_key=chat_api_key,
        chat_base_url=chat_base_url,
        chat_model=chat_model,
        chat_timeout_s=float(_env_int(get_setting("HARMONY_CHAT_TIMEOUT_S"), 45, minimum=5)),
        ollama_base_url=embed_base_url,
        ollama_embed_model=embed_model,
        ollama_embed_api_key=embed_api_key,
        enable_embeddings=_env_bool(get_setting("HARMONY_ENABLE_EMBEDDINGS"), True),
        embed_timeout_ms=_env_int(get_setting("HARMONY_EMBED_TIMEOUT_MS"), default_embed_timeout, minimum=20),
        sensitivity_policy=sensitivity_policy,
        retrieval_budget_ms=_env_int(get_setting("HARMONY_RETRIEVAL_BUDGET_MS"), 250, minimum=50),
        db_path=db_path,
        host=get_setting("HARMONY_HOST") or "127.0.0.1",
        port=_env_int(get_setting("HARMONY_PORT"), 8000, minimum=1),
        assistant_reply_enabled=_env_bool(get_setting("HARMONY_ASSISTANT_REPLY"), True),
        embed_provider=embed_provider,
    )
