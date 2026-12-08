"""End-to-end tests: 30-conversation benchmark (u1-u6) + Starlette REST API & Web UI."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest

from starlette.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from harmony_memory.config import load_settings
from harmony_memory.engine import MemoryLayer
from harmony_memory.server import create_app
from run_conversations_eval import evaluate_conversations


class TestConversationsAndAPI(unittest.TestCase):
    def test_all_30_conversations_consent_policy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = load_settings(env_file=Path(tmp) / "none.env")
            cfg = replace(
                base,
                llm_provider="mock",
                chat_api_key="mock",
                enable_embeddings=False,
                sensitivity_policy="consent",
                db_path=Path(tmp) / "eval_consent.db",
            )
            layer = MemoryLayer(cfg)
            try:
                ok, checks = evaluate_conversations(layer, ROOT / "data" / "conversations.jsonl")
                failures = [f"{n}: {d}" for n, status, d in checks if not status]
                self.assertTrue(ok, f"Failed checks: {failures}")
            finally:
                layer.close()

    def test_all_30_conversations_strict_legal_policy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = load_settings(env_file=Path(tmp) / "none.env")
            cfg = replace(
                base,
                llm_provider="mock",
                chat_api_key="mock",
                enable_embeddings=False,
                sensitivity_policy="strict",
                db_path=Path(tmp) / "eval_strict.db",
            )
            layer = MemoryLayer(cfg)
            try:
                ok, checks = evaluate_conversations(layer, ROOT / "data" / "conversations.jsonl")
                failures = [f"{n}: {d}" for n, status, d in checks if not status]
                self.assertTrue(ok, f"Failed strict checks: {failures}")
            finally:
                layer.close()

    def test_rest_api_and_unseen_conversation_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = load_settings(env_file=Path(tmp) / "none.env")
            cfg = replace(
                base,
                llm_provider="mock",
                chat_api_key="mock",
                enable_embeddings=False,
                sensitivity_policy="consent",
                db_path=Path(tmp) / "api.db",
            )
            app = create_app(cfg)
            with TestClient(app) as client:
                # Web UI & Health
                home = client.get("/")
                self.assertEqual(home.status_code, 200)
                self.assertIn("Harmony Memory Assistant", home.text)

                h = client.get("/health")
                self.assertEqual(h.status_code, 200)
                self.assertEqual(h.json()["status"], "ok")

                # Unseen conversation 1: Learn
                c1 = client.post(
                    "/chat",
                    json={
                        "user_id": "unseen_user",
                        "conversation_id": "unseen_s1",
                        "message": "I'm vegetarian and keep everything in miles, I don't think in km.",
                        "learn_sync": True,
                    },
                )
                self.assertEqual(c1.status_code, 200)
                self.assertLessEqual(c1.json()["retrieval_ms"], 300.0)

                # Unseen conversation 2: Use in new conversation + Update units
                c2 = client.post(
                    "/chat",
                    json={
                        "user_id": "unseen_user",
                        "conversation_id": "unseen_s2",
                        "message": "I've decided to switch to kilometres for running. Give me a weekly plan.",
                        "learn_sync": True,
                    },
                )
                self.assertEqual(c2.status_code, 200)
                self.assertIn("X-Memory-Retrieval-Ms", c2.headers)

                # Inspect memories & history
                mems = client.get("/memories?user_id=unseen_user&status=all").json()["memories"]
                past = [m for m in mems if m["status"] == "past"]
                cur = [m for m in mems if m["status"] == "current"]
                self.assertEqual(len(past), 1)
                self.assertGreaterEqual(len(cur), 2)

                hist = client.get(f"/memories/{past[0]['memory_id']}/history?user_id=unseen_user")
                self.assertEqual(hist.status_code, 200)
                self.assertEqual(len(hist.json()["versions"]), 2)

                # Inspect via chat ("What do you remember about me?")
                inspect = client.post(
                    "/chat",
                    json={
                        "user_id": "unseen_user",
                        "conversation_id": "unseen_s3",
                        "message": "What do you remember about me?",
                    },
                )
                self.assertEqual(inspect.status_code, 200)
                self.assertIn("kilometres", inspect.json()["assistant_reply"].lower())

                # In-chat forget ("forget ...")
                fg = client.post(
                    "/chat",
                    json={
                        "user_id": "unseen_user",
                        "conversation_id": "unseen_s3",
                        "message": "Forget that I'm vegetarian.",
                        "learn_sync": True,
                    },
                )
                self.assertEqual(fg.status_code, 200)
                mems_after = client.get("/memories?user_id=unseen_user&status=all").json()["memories"]
                self.assertFalse(any("vegetarian" in m["statement"].lower() for m in mems_after))

                # Search & metrics
                srch = client.post("/memories/search", json={"user_id": "unseen_user", "query": "running units"})
                self.assertEqual(srch.status_code, 200)
                self.assertLessEqual(srch.json()["retrieval_ms"], 300.0)

                met = client.get("/metrics")
                self.assertEqual(met.status_code, 200)
                self.assertLessEqual(met.json()["retrieval_max_ms"], 300.0)

    def test_async_learning_serialization_and_ui_flags(self) -> None:
        import time

        with tempfile.TemporaryDirectory() as tmp:
            base = load_settings(env_file=Path(tmp) / "none.env")
            cfg = replace(
                base,
                llm_provider="mock",
                chat_api_key="mock",
                enable_embeddings=False,
                sensitivity_policy="consent",
                db_path=Path(tmp) / "async.db",
            )
            layer = MemoryLayer(cfg)
            orig_extract = layer.llm.extract_memories

            def slow_extract(*args, **kwargs):
                time.sleep(0.12)
                return orig_extract(*args, **kwargs)

            layer.llm.extract_memories = slow_extract  # type: ignore[method-assign]
            app = create_app(cfg, layer=layer)
            try:
                with TestClient(app) as client:
                    home = client.get("/")
                    self.assertIn('id="syncLearn" type="checkbox" checked', home.text)
                    self.assertIn("Sync learn", home.text)
                    self.assertIn("schedulePoll", home.text)

                    # Rapid turn 1 + turn 2 with learn_sync=False should return well under extraction delay
                    t0 = time.perf_counter()
                    r1 = client.post(
                        "/chat",
                        json={
                            "user_id": "async_u",
                            "conversation_id": "async_c1",
                            "message": "Keep everything in miles, I don't think in km.",
                            "learn_sync": False,
                        },
                    )
                    r2 = client.post(
                        "/chat",
                        json={
                            "user_id": "async_u",
                            "conversation_id": "async_c1",
                            "message": "I've decided to switch to kilometres for running.",
                            "learn_sync": False,
                        },
                    )
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    self.assertEqual(r1.status_code, 200)
                    self.assertEqual(r2.status_code, 200)
                    self.assertTrue(r1.json()["learning_pending"])
                    self.assertTrue(r2.json()["learning_pending"])
                    # Combined two-turn HTTP wall time stays below two slow extractions (~240ms)
                    self.assertLess(wall_ms, 220.0)

                    # Wait cleanly via /chat inspection (flushes pending per-user extractions)
                    inspect = client.post(
                        "/chat",
                        json={
                            "user_id": "async_u",
                            "conversation_id": "async_c1",
                            "message": "What do you remember about me?",
                        },
                    )
                    self.assertEqual(inspect.status_code, 200)
                    self.assertIn("kilometres", inspect.json()["assistant_reply"].lower())

                    mem_res = client.get("/memories?user_id=async_u&status=all").json()
                    self.assertEqual(mem_res["learning_pending"], 0)
                    past = [m for m in mem_res["memories"] if m["status"] == "past"]
                    cur = [m for m in mem_res["memories"] if m["status"] == "current"]
                    self.assertEqual(len(past), 1)
                    self.assertEqual(len(cur), 1)
                    self.assertEqual(cur[0]["supersedes_id"], past[0]["memory_id"])

                    # Verify zero duplicate message rows from async learn + chat_turn
                    recent = layer.store.get_recent_messages("async_u", "async_c1", limit=20)
                    user_msgs = [m for m in recent if m["role"] == "user"]
                    self.assertEqual(len(user_msgs), 3)  # turn 1, turn 2, inspect turn

                    # Contextual "forget that" resolves the recently linked kilometres turn
                    fg1 = client.post(
                        "/chat",
                        json={
                            "user_id": "async_u",
                            "conversation_id": "async_c1",
                            "message": "Actually forget that.",
                        },
                    )
                    self.assertEqual(fg1.status_code, 200)
                    self.assertIsNotNone(fg1.json()["forgotten"])

                    # Verify "What do you know about me?" and "oh! Forget about that." end-to-end via API
                    r3 = client.post(
                        "/chat",
                        json={
                            "user_id": "async_u",
                            "conversation_id": "async_c2",
                            "message": "I moved to Pune today.",
                            "learn_sync": True,
                        },
                    )
                    self.assertEqual(r3.status_code, 200)
                    know = client.post(
                        "/chat",
                        json={
                            "user_id": "async_u",
                            "conversation_id": "async_c2",
                            "message": "What do you know about me?",
                        },
                    )
                    self.assertEqual(know.status_code, 200)
                    self.assertIn("pune", know.json()["assistant_reply"].lower())

                    # Contextual "oh! Forget about that." resolves recently touched Pune turn
                    fg = client.post(
                        "/chat",
                        json={
                            "user_id": "async_u",
                            "conversation_id": "async_c2",
                            "message": "oh! Forget about that.",
                        },
                    )
                    self.assertEqual(fg.status_code, 200)
                    self.assertIsNotNone(fg.json()["forgotten"])
                    self.assertGreaterEqual(len(fg.json()["forgotten"]["deleted_ids"]), 1)
                    cur_after = client.get("/memories?user_id=async_u&status=current").json()["memories"]
                    self.assertEqual(cur_after, [])
            finally:
                layer.close()


if __name__ == "__main__":
    unittest.main()
