"""Beginner-friendly environment setup helper for Harmony Memory."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def _read_env_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a local .env for Harmony Memory")
    parser.add_argument("--provider", choices=["openrouter", "gemini", "groq", "openai", "openai_compat", "mock"], default="openrouter")
    parser.add_argument("--policy", choices=["consent", "strict", "permissive"], default="consent")
    parser.add_argument("--import-from", type=Path, default=None, help="Optional .env file to copy keys from")
    parser.add_argument("--openrouter-key", default="")
    parser.add_argument("--gemini-key", default="")
    parser.add_argument("--groq-key", default="")
    parser.add_argument("--openai-key", default="")
    args = parser.parse_args(argv)

    provider = "openai_compat" if args.provider == "openai" else args.provider
    imported = _read_env_map(args.import_from) if args.import_from else {}
    or_key = args.openrouter_key or imported.get("OPENROUTER_API_KEY", "")
    gemini_key = args.gemini_key or imported.get("GEMINI_API_KEYS", "") or imported.get("GEMINI_API_KEY", "")
    groq_key = args.groq_key or imported.get("GROQ_API_KEY", "")
    openai_key = args.openai_key or imported.get("OPENAI_API_KEY", "")

    env_text = "\n".join(
        [
            f"HARMONY_LLM_PROVIDER={provider}",
            f"OPENROUTER_API_KEY={or_key}",
            "OPENROUTER_MODEL=nvidia/nemotron-3.5-super-vl:free",
            "OPENROUTER_BASE_URL=https://openrouter.ai/api/v1",
            f"GEMINI_API_KEY={gemini_key}",
            "GEMINI_MODEL=gemini-2.5-flash-lite",
            "GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai",
            f"GROQ_API_KEY={groq_key}",
            "GROQ_MODEL=openai/gpt-oss-120b",
            "GROQ_BASE_URL=https://api.groq.com/openai/v1",
            f"OPENAI_API_KEY={openai_key}",
            "OPENAI_MODEL=gpt-4o-mini",
            "OPENAI_BASE_URL=https://api.openai.com/v1",
            "OPENAI_EMBED_MODEL=text-embedding-3-small",
            "OLLAMA_BASE_URL=http://127.0.0.1:11434/v1",
            "OLLAMA_EMBED_MODEL=nomic-embed-text:latest",
            "OLLAMA_EMBED_API_KEY=ollama",
            "HARMONY_ENABLE_EMBEDDINGS=true",
            f"HARMONY_EMBED_TIMEOUT_MS={'220' if provider == 'openai_compat' else '120'}",
            f"HARMONY_SENSITIVITY_POLICY={args.policy}",
            "HARMONY_RETRIEVAL_BUDGET_MS=250",
            "HARMONY_DB_PATH=./data/harmony_memory.db",
            "HARMONY_HOST=127.0.0.1",
            "HARMONY_PORT=8000",
            "",
        ]
    )
    out_path = ROOT / ".env"
    out_path.write_text(env_text, encoding="utf-8")
    out_path.chmod(0o600)
    print(f"Wrote {out_path} (chmod 600, provider={provider}, policy={args.policy}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
