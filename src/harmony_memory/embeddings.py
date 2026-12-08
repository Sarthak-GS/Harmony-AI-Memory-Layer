"""OpenAI-compatible & local Ollama embedding client with hard latency budget and LRU cache."""

from __future__ import annotations

from collections import OrderedDict
import threading
import time
from typing import Sequence

import httpx

from harmony_memory.config import Settings


class EmbeddingClient:
    """Calls Ollama or OpenAI `/v1/embeddings` without forcing `dimensions` (safe for nomic-embed-text & text-embedding-3-*)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.enabled = settings.enable_embeddings
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = threading.Lock()
        self._client = httpx.Client(
            base_url=settings.ollama_base_url,
            headers={
                "Authorization": f"Bearer {settings.ollama_embed_api_key}",
                "Content-Type": "application/json",
            },
        )

    def close(self) -> None:
        self._client.close()

    def _get_cached(self, text: str) -> list[float] | None:
        with self._lock:
            vec = self._cache.get(text)
            if vec is not None:
                self._cache.move_to_end(text)
            return vec

    def _put_cached(self, text: str, vec: list[float]) -> None:
        with self._lock:
            self._cache[text] = vec
            self._cache.move_to_end(text)
            while len(self._cache) > 512:
                self._cache.popitem(last=False)

    def embed_many(self, texts: Sequence[str], *, timeout_s: float = 5.0) -> list[list[float] | None]:
        """Embed texts for ingestion/writes (not on the 300ms reply hot path)."""
        if not self.enabled or not texts:
            return [None for _ in texts]
        if self.settings.embed_provider == "openai" and not self.settings.ollama_embed_api_key.strip():
            return [None for _ in texts]

        results: list[list[float] | None] = [self._get_cached(t) for t in texts]
        missing_idx = [i for i, v in enumerate(results) if v is None]
        if not missing_idx:
            return results

        missing_texts = [texts[i] for i in missing_idx]
        try:
            resp = self._client.post(
                "/embeddings",
                json={"model": self.settings.ollama_embed_model, "input": missing_texts},
                timeout=timeout_s,
            )
            if resp.status_code != 200:
                return results
            data = resp.json().get("data") or []
            for pos, item in zip(missing_idx, data):
                vec = item.get("embedding")
                if isinstance(vec, list) and vec:
                    results[pos] = [float(x) for x in vec]
                    self._put_cached(texts[pos], results[pos])  # type: ignore[arg-type]
        except Exception:
            return results
        return results

    def embed_query_fast(self, text: str, *, budget_ms: int | None = None) -> tuple[list[float] | None, str | None]:
        """Embed a single retrieval query strictly within the millisecond budget."""
        if not self.enabled:
            return None, "embeddings_disabled"
        if self.settings.embed_provider == "openai" and not self.settings.ollama_embed_api_key.strip():
            return None, "embed_missing_api_key"
        cached = self._get_cached(text)
        if cached is not None:
            return cached, None

        timeout_ms = budget_ms if budget_ms is not None else self.settings.embed_timeout_ms
        t0 = time.perf_counter()
        try:
            resp = self._client.post(
                "/embeddings",
                json={"model": self.settings.ollama_embed_model, "input": [text]},
                timeout=max(0.02, timeout_ms / 1000.0),
            )
            if resp.status_code != 200:
                return None, f"embed_http_{resp.status_code}"
            data = resp.json().get("data") or []
            if data and isinstance(data[0].get("embedding"), list):
                vec = [float(x) for x in data[0]["embedding"]]
                self._put_cached(text, vec)
                return vec, None
            return None, "embed_empty_response"
        except httpx.TimeoutException:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
            return None, f"embed_timeout_{elapsed}ms"
        except Exception as exc:
            return None, f"embed_unavailable:{type(exc).__name__}"

    def probe(self) -> dict[str, object]:
        """Health diagnostic for the configured embedding model (Ollama or OpenAI)."""
        if not self.enabled:
            return {
                "enabled": False,
                "ok": True,
                "provider": self.settings.embed_provider,
                "model": self.settings.ollama_embed_model,
            }
        if self.settings.embed_provider == "openai" and not self.settings.ollama_embed_api_key.strip():
            return {
                "enabled": True,
                "ok": False,
                "provider": "openai",
                "model": self.settings.ollama_embed_model,
                "error": "OPENAI_API_KEY required for OpenAI embeddings",
            }
        t0 = time.perf_counter()
        try:
            resp = self._client.post(
                "/embeddings",
                json={"model": self.settings.ollama_embed_model, "input": ["ping"]},
                timeout=5.0,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if resp.status_code == 200:
                dims = len((resp.json().get("data") or [{}])[0].get("embedding") or [])
                return {
                    "enabled": True,
                    "ok": True,
                    "provider": self.settings.embed_provider,
                    "model": self.settings.ollama_embed_model,
                    "dimensions": dims,
                    "latency_ms": latency_ms,
                }
            return {
                "enabled": True,
                "ok": False,
                "provider": self.settings.embed_provider,
                "model": self.settings.ollama_embed_model,
                "error": f"HTTP {resp.status_code}: {resp.text[:200]}",
            }
        except Exception as exc:
            return {
                "enabled": True,
                "ok": False,
                "provider": self.settings.embed_provider,
                "model": self.settings.ollama_embed_model,
                "error": str(exc),
            }
