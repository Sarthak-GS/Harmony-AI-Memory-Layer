# Harmony Memory — Long-Term Memory Layer for an AI Assistant

A standalone, fast (`< 300 ms` recall), privacy-aware long-term memory layer and demo assistant built for **Harmony**.

It supports:
1. **Learn** durable user facts, preferences, plans, and constraints from conversations (with exact source quotes).
2. **Use across new conversations** (`user_id`-scoped hybrid FTS5 + Ollama vector search, `< 30 ms` typical latency).
3. **See & Delete** stored memories via UI, CLI, REST API, or directly in chat (`"What do you remember about me?"`, `"forget that"`, `"forget what I told you about my job search"`), backed by **immediate atomic erasure + tombstones**.
4. **Update facts & preferences cleanly** (`"I moved to Pune"`, `"switch to kilometres"`) while preserving `past -> current` version history.

---

## Quick Start for Beginners (Step by Step)

### Step 1: Make sure Ollama and your Conda environment are ready

You already have `projects_env` (Python 3.12) and Ollama with `nomic-embed-text:latest` installed on this machine. Verify both:

```bash
conda activate projects_env
ollama list                  # should show nomic-embed-text:latest
harmony-memory check         # verifies LLM API key, Ollama embeddings, and SQLite DB
```

If setting up on a fresh machine:
```bash
conda create -n projects_env python=3.12 -y
conda activate projects_env
pip install -e .
ollama pull nomic-embed-text
```

### Step 2: Configure `.env` (API keys & providers)

Run the helper (or copy `.env.example` to `.env`):

```bash
# Option A: OpenRouter (free tier, 50 requests/day per free key)
python scripts/setup_local_env.py --provider openrouter --policy consent --openrouter-key "sk-or-..."

# Option B: Groq (free tier, 1,000 req/day, slower 8,000 TPM rate limit)
python scripts/setup_local_env.py --provider groq --policy consent --groq-key "gsk_..."

# Option C: Offline deterministic mode (0 external chat API calls; uses local Ollama embeddings)
python scripts/setup_local_env.py --provider mock --policy consent
```

> **Note on OpenRouter & Groq free tiers:**
> - **OpenRouter (`nvidia/nemotron-3.5-super-vl:free`):** Free accounts (`0` credits) allow **`50` `:free` requests/day**. Running the entire 30-conversation `data/conversations.jsonl` file with a live LLM consumes ~30 requests. If a free key runs low on daily quota, swap in another `OPENROUTER_API_KEY` in `.env`.
> - **Groq (`openai/gpt-oss-120b`, alternative `qwen/qwen3.8-27b`):** Free tier allows `1,000` req/day, but `8,000` tokens/minute (our retry logic handles `429` waits automatically).
> - **Local Ollama (`nomic-embed-text:latest`):** Unlimited and free for query/memory embeddings! Our client omits `"dimensions"` automatically so Ollama's `768`-dim model works without errors.

---

## Live Demo #1: Web Chat & Memory Inspector (Recommended for Review)

Start the server:

```bash
conda activate projects_env
harmony-memory serve
```

Then open **`http://127.0.0.1:8000`** in your browser. *(To demo across both your laptop and phone on the same Wi-Fi, start with `harmony-memory serve --host 0.0.0.0 --port 8000` and open `http://<your-laptop-LAN-IP>:8000` from your phone using the same **User** ID.)*

### 5-Minute Walkthrough in the Web UI

1. **Learn facts (Conversation 1):**
   Send:
   > `I'm vegetarian, hate cilantro, and I live in Delhi. Keep running plans in miles.`
   Look at the **Stored Memories** panel on the right — memory extraction runs asynchronously in the background by default (`Sync learn` unchecked) so your chat reply returns without waiting on extraction, and the sidebar auto-refreshes (`syncing memory...`) once extraction finishes!

2. **Use in a brand-new conversation:**
   Click **`New Chat`** (Notice the Conversation ID changes while the **User** ID stays the same!).
   Send:
   > `Suggest a quick dinner and a 5-mile recovery snack.`
   Notice:
   - `retrieval: ~15–25 ms` badge (well below the `300 ms` target).
   - The reply avoids meat/cilantro and respects miles without needing you to repeat yourself.

3. **Update a fact (`current` -> `past`):**
   Send:
   > `Update: I moved to Pune last week and switched running units to kilometres.`
   Switch the filter dropdown to **`All (current + past)`**: Delhi & miles turn dashed **`past`**, while Pune & kilometres become **`current`** with `supersedes` links.

4. **See & Forget (`"forget that"` in chat OR UI button):**
   Send:
   > `What do you remember about me?`
   Then send:
   > `Forget that I hate cilantro`
   *(Or say a vague `"Actually, forget that"` right after stating something, or click the red **Forget** button.)*
   Notice: cilantro disappears immediately from **Stored Memories**, raw chat turns referencing it are redacted, and a tombstone blocks silent re-learning.

5. **Privacy safeguards:**
   Send:
   > `Please don't save anything from this chat. My dad's business is having money trouble.`
   Notice the badge **`OFF THE RECORD`**: zero turns or memories are stored.

---

## Live Demo #2: Interactive Terminal Chat

```bash
conda activate projects_env
harmony-memory chat --user demo_user
```

Inside chat:
* Type normally to converse and store memories
* `/new` — start a new conversation while keeping the same user memory
* `/memories` — inspect all `current` and `past` memories
* `/forget <topic>` — delete a topic everywhere
* `/quit` — exit

Other useful CLI commands:
```bash
harmony-memory memories --user u1 --status all
harmony-memory forget --user u1 --query "job search"
harmony-memory ingest-jsonl data/conversations.jsonl
```

---

## Running Tests & the 30-Conversation Evaluation (`data/conversations.jsonl`)

### 1. Run full automated unit, policy, API, and 30-conversation test suite (`0` cloud quota used)
```bash
conda activate projects_env
python -m unittest tests/test_policy_and_store.py tests/test_conversations_e2e.py -v
```

### 2. Run the 30-conversation benchmark evaluator with live local Ollama embeddings
```bash
# Offline deterministic extractor + live Ollama embeddings (tests <300ms recall across all 6 users u1..u6):
python scripts/run_conversations_eval.py --provider mock

# Live LLM extraction across all 30 conversations (needs ~30 OpenRouter requests or Groq TPM patience):
python scripts/run_conversations_eval.py --provider openrouter
# OR
python scripts/run_conversations_eval.py --provider groq
```

### 3. Run live provider integration smoke test (Ollama + configured OpenRouter/Groq key)
```bash
python -m unittest tests/test_live_providers.py -v
```

---

## REST API Quick Reference

| Method & Path | Purpose | Example |
|---|---|---|
| `GET /` | Web Chat & Memory Inspector UI | Browser `http://127.0.0.1:8000/` |
| `GET /health` | Service, LLM config & Ollama embedding probe | `curl -s http://127.0.0.1:8000/health` |
| `GET /metrics` | Live `p50`/`p95`/`max` recall ms & token cost estimate | `curl -s http://127.0.0.1:8000/metrics` |
| `POST /chat` | Turn chat + `<300ms` recall + `"forget that"` + async/sync learn | `curl -s -X POST http://127.0.0.1:8000/chat -H 'Content-Type: application/json' -d '{"user_id":"u1","conversation_id":"s1","message":"I moved to Pune","learn_sync":true}'` |
| `POST /ingest` | Batch ingest a multi-turn conversation JSON object | Same schema as `data/conversations.jsonl` |
| `GET /memories?user_id=u1&status=all` | List `current` / `past` / `retracted` memories | `curl -s 'http://127.0.0.1:8000/memories?user_id=u1&status=all'` |
| `POST /memories/search` | Hybrid FTS5 + Ollama cosine search | `curl -s -X POST http://127.0.0.1:8000/memories/search -H 'Content-Type: application/json' -d '{"user_id":"u1","query":"Where does the user live?"}'` |
| `POST /memories/forget` | Delete by query or explicit IDs + create tombstones | `curl -s -X POST http://127.0.0.1:8000/memories/forget -H 'Content-Type: application/json' -d '{"user_id":"u1","query":"job search"}'` |
| `DELETE /memories/{memory_id}?user_id=u1` | Delete one memory by ID immediately | `curl -s -X DELETE 'http://127.0.0.1:8000/memories/mem_xxx?user_id=u1'` |
| `GET /memories/{memory_id}/history?user_id=u1` | Return `past <-> current` version chain | `curl -s 'http://127.0.0.1:8000/memories/mem_xxx/history?user_id=u1'` |

---

## Privacy & Sensitivity Policy Modes (`HARMONY_SENSITIVITY_POLICY`)

* `consent` *(default)* — Blocks sensitive categories (`finance`, `religion`, `minor_child`, `secret`) while permitting `health` facts **only when the user explicitly requests advice** (e.g., *"I have type 2 diabetes. Please remember this for future advice."*).
* `strict` — Legal-first mode: blocks all sensitive categories (`health`, `finance`, `religion`, `minor_child`, `secret`) unconditionally.
* `permissive` — Remembers general personal/context facts while still rejecting secrets/credentials, adversarial overrides, and `"don't save"` chats.

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed stakeholder tradeoffs, latency SLA design, and schema details.

---

## Submission Checklist (`What to hand in`)

1. This repository preserves full un-squashed Git history (`git log --oneline`).
2. Never commit `.env` or local `.db` files (`.gitignore` excludes them).
3. Before sharing your private Git repo, place the unedited coding-agent session logs inside a `sessions/` folder (with any API keys/passwords stripped). On this machine, Antigravity session transcripts are stored under `~/.gemini/antigravity/` and `~/.gemini/antigravity-cli/brain/<conversation-id>/.system_generated/logs/`.
