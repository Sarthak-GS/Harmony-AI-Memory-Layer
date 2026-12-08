"""Optional live provider integration tests (run manually when Ollama / API keys are configured)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from harmony_memory.config import load_settings
from harmony_memory.engine import MemoryLayer
from harmony_memory.models import ChatTurnRequest, ConversationTurn, IngestConversationRequest


class TestLiveProviders(unittest.TestCase):
    def test_ollama_live_embeddings_fast(self) -> None:
        base = load_settings()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = replace(base, llm_provider="mock", enable_embeddings=True, db_path=Path(tmp) / "ol.db")
            layer = MemoryLayer(cfg)
            try:
                probe = layer.embedder.probe()
                if not probe.get("ok"):
                    self.skipTest(f"Ollama unavailable: {probe}")
                self.assertEqual(probe.get("dimensions"), 768)
                layer.ingest_conversation(
                    IngestConversationRequest(
                        conversation_id="live_ol_1",
                        user_id="u_ol",
                        messages=[
                            ConversationTurn(role="user", content="I run a small bakery in Hackney, Rise & Crumb.")
                        ],
                    )
                )
                ret = layer.retrieve(user_id="u_ol", query="Where is my bread shop located?")
                self.assertTrue(ret.used_embeddings)
                self.assertLessEqual(ret.retrieval_ms, 300.0)
                self.assertTrue(any("hackney" in h.memory.statement.lower() for h in ret.hits))

                unrelated = layer.retrieve(user_id="u_ol", query="How do I invert a binary tree in Python?")
                self.assertLessEqual(unrelated.retrieval_ms, 300.0)
                self.assertEqual(unrelated.hits, [])
            finally:
                layer.close()

    def test_configured_llm_extraction_and_update(self) -> None:
        settings = load_settings()
        if settings.llm_provider == "mock" or not settings.chat_api_key:
            self.skipTest("No live LLM API key configured in .env")
        with tempfile.TemporaryDirectory() as tmp:
            cfg = replace(settings, db_path=Path(tmp) / "live_llm.db")
            layer = MemoryLayer(cfg)
            try:
                s1 = layer.ingest_conversation(
                    IngestConversationRequest(
                        conversation_id="live_c1",
                        user_id="u_live",
                        messages=[
                            ConversationTurn(role="user", content="Hi, I live in Delhi and always prefer answers in miles."),
                        ],
                    )
                )
                self.assertGreaterEqual(len(s1.added_ids), 1)
                s2 = layer.ingest_conversation(
                    IngestConversationRequest(
                        conversation_id="live_c2",
                        user_id="u_live",
                        messages=[
                            ConversationTurn(role="user", content="Update: I moved to Pune last week!"),
                        ],
                    )
                )
                cur = layer.store.list_memories("u_live", status="current")
                self.assertTrue(any("pune" in m.statement.lower() for m in cur), f"Expected Pune in {cur}")
                # New conversation recall + speed check
                reply = layer.chat_turn(
                    ChatTurnRequest(user_id="u_live", conversation_id="live_c3", message="Which city do I live in?")
                )
                self.assertLessEqual(reply.retrieval_ms, 300.0)
                self.assertTrue(any("pune" in m.statement.lower() for m in reply.used_memories))
                self.assertGreaterEqual(len(s2.updated_pairs) + len(s2.added_ids), 1)
            finally:
                layer.close()


if __name__ == "__main__":
    unittest.main()
