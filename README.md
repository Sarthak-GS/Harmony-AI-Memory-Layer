# Harmony Memory — Long-Term Memory Layer for an AI Assistant

A standalone, fast (`< 300 ms` recall), privacy-aware long-term memory layer and demo assistant built for **Harmony**.

It supports:
1. **Learn** durable user facts, preferences, plans, and constraints from conversations (with exact source quotes).
2. **Use across new conversations** (`user_id`-scoped hybrid FTS5 + vector cosine search via local Ollama or OpenAI embeddings, `< 30 ms` typical local latency, hard-capped `< 300 ms`).
3. **See & Delete** stored memories via UI, CLI, REST API, or directly in chat (`"What do you remember about me?"`, `"forget that"`, `"forget what I told you about my job search"`), backed by **immediate atomic erasure + tombstones**.
4. **Update facts & preferences cleanly** (`"I moved to Pune"`, `"switch to kilometres"`) while preserving `past -> current` version history.

---

## Models We Used & How to Use Your Own (Zero Guesswork)

You do **not** have to guess env vars, endpoints, or defaults. Everything is configurable via CLI flags (`--provider`, `--model`) or environment variables / `.env`:

### 1. Chat & Memory-Extraction LLMs

> Always copy exact model ID strings from your provider's official model catalog/docs (`OpenAI`: `platform.openai.com/docs/models`, `Gemini`: `ai.google.dev/gemini-api/docs/models`, `OpenRouter`: `openrouter.ai/models`, `Groq`: `console.groq.com/docs/models`). Invalid or deprecated model IDs will return HTTP `400`/`404`.

| Provider | Default Model We Used | API Endpoint (`Base URL`) | API Key Variable | How to Switch Chat Model |
|---|---|---|---|---|
| **Google Gemini** (`gemini`) | `gemini-2.5-flash-lite` *(auto-falls back on `429`/`503` to `gemini-flash-lite-latest` -> `gemini-2.5-flash`)* | `https://generativelanguage.googleapis.com/v1beta/openai` | `GEMINI_API_KEY` *(or `GEMINI_API_KEYS`; comma-separated rotation)* | `--model <id>`, `GEMINI_MODEL`, or `HARMONY_CHAT_MODEL` |
| **OpenRouter** (`openrouter`) | `nvidia/nemotron-3.5-super-vl:free` | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` | `--model <id>`, `OPENROUTER_MODEL`, or `HARMONY_CHAT_MODEL` |
| **Groq** (`groq`) | `openai/gpt-oss-120b` | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` | `--model <id>`, `GROQ_MODEL`, or `HARMONY_CHAT_MODEL` |
| **OpenAI / OpenAI-compatible** (`openai` / `openai_compat`) | `gpt-4o-mini` | `https://api.openai.com/v1` *(override via `OPENAI_BASE_URL`)* | `OPENAI_API_KEY` | `--model <id>`, `OPENAI_MODEL`, or `HARMONY_CHAT_MODEL` |
| **Offline Test Mode** (`mock`) | `deterministic-local` | Local in-process | *(none; offline fixture test double for `data/conversations.jsonl` only)* | `--provider mock` |

* **Strict key check (no silent mock fallback):** Non-`mock` providers raise `API key required` immediately if no key is configured.
* **Auto-detection order (when `HARMONY_LLM_PROVIDER` / `--provider` is omitted):** `OPENROUTER_API_KEY` -> `GEMINI_API_KEYS`/`GEMINI_API_KEY` -> `GROQ_API_KEY` -> `OPENAI_API_KEY`. On a clean checkout with only `OPENAI_API_KEY` set, OpenAI is chosen automatically.

### 2. Embedding Models (Semantic Vector Search)

| Embedding Backend | Default Model We Used | Vector Dims | When Auto-Selected | Latency Budget | How to Override |
|---|---|---|---|---|---|
| **Local Ollama** (`ollama`) | `nomic-embed-text:latest` | `768` | Default for `gemini`, `openrouter`, `groq`, and `mock` | `120 ms` (`~11–20 ms` actual) | `OLLAMA_EMBED_MODEL` / `HARMONY_EMBED_MODEL`, URL via `OLLAMA_BASE_URL`, force with `HARMONY_EMBED_PROVIDER=ollama` |
| **OpenAI Embeddings** (`openai`) | `text-embedding-3-small` | `1536` | Automatically selected whenever `openai` / `OPENAI_API_KEY` LLM mode is active *(no Ollama needed)* | `220 ms` *(capped inside `retrieval_budget_ms=250`)* | `OPENAI_EMBED_MODEL` / `HARMONY_EMBED_MODEL`, key via `OPENAI_EMBED_API_KEY` or `OPENAI_API_KEY`, base URL via `OPENAI_EMBED_BASE_URL` / `OPENAI_BASE_URL`, force with `HARMONY_EMBED_PROVIDER=openai` |
| **Disabled (BM25 only)** | — | — | When `HARMONY_ENABLE_EMBEDDINGS=false` | `~1–5 ms` | Set `HARMONY_ENABLE_EMBEDDINGS=false` (SQLite FTS5 lexical search still runs) |

* **Why `"dimensions"` is omitted:** Neither Ollama (`nomic-embed-text`) nor OpenAI (`text-embedding-3-*`) requires an explicit `"dimensions"` field; omitting it lets both work natively on `/v1/embeddings`.
* **Fresh DB tip when switching embedding models:** Vector cosine comparison skips mismatched lengths safely (`768` vs `1536`), so pass a fresh `HARMONY_DB_PATH=/tmp/test.db` or delete `data/harmony_memory.db` if you change embedding models mid-stream.

### 3. Ready-to-Run Examples With Custom Models or Keys (No `.env` Required)

```bash
# Activate your Python 3.12+ environment (venv/conda), then run directly:

# 1. Pure OpenAI evaluator setup (no Ollama required — uses gpt-4o-mini + text-embedding-3-small):
OPENAI_API_KEY="sk-..." harmony-memory serve

# 2. Custom OpenAI chat + embedding models (use exact model IDs from OpenAI official docs):
OPENAI_API_KEY="sk-..." OPENAI_MODEL="gpt-4o" OPENAI_EMBED_MODEL="text-embedding-3-large" harmony-memory serve

# 3. Mix Groq/Gemini chat with OpenAI embeddings (if you don't run Ollama locally):
GROQ_API_KEY="gsk_..." OPENAI_API_KEY="sk-..." HARMONY_LLM_PROVIDER=groq HARMONY_EMBED_PROVIDER=openai harmony-memory serve

# 4. OpenAI chat with local Ollama embeddings (use exact Ollama model tag from `ollama.com/library`):
OPENAI_API_KEY="sk-..." HARMONY_EMBED_PROVIDER=ollama OLLAMA_EMBED_MODEL="nomic-embed-text:latest" harmony-memory serve

# 5. Any OpenAI-compatible proxy / vLLM / LiteLLM / custom gateway:
OPENAI_API_KEY="sk-..." OPENAI_BASE_URL="http://localhost:4000/v1" HARMONY_CHAT_MODEL="<model-id-from-gateway>" HARMONY_EMBED_PROVIDER=ollama harmony-memory serve
```

---

## Quick Start (Step by Step)

### Step 1: Install in Python 3.12+ (and optional local Ollama)

Requires **Python 3.12+** (in any `venv`, `conda`, or system Python environment):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

* If you want free local embeddings (`nomic-embed-text:latest`) instead of OpenAI embeddings (`text-embedding-3-small`), also ensure Ollama (`ollama.com`) is running with:
```bash
ollama pull nomic-embed-text
```

Then check your setup:
```bash
harmony-memory check --provider gemini   # or openai / openrouter / groq / mock
```

### Step 2: Configure `.env` (API keys & providers)

Run the helper (or copy `.env.example` to `.env`). For **Gemini**, comma-separated keys enable automatic `429` key rotation:

```bash
# Option A: OpenAI (gpt-4o-mini + text-embedding-3-small; also auto-detected whenever OPENAI_API_KEY is exported)
python scripts/setup_local_env.py --provider openai --policy consent --openai-key "sk-..."

# Option B: Google Gemini via AI Studio OpenAI-compatible API (20 req/day per project/model; supports comma-separated keys)
python scripts/setup_local_env.py --provider gemini --policy consent --gemini-key "AIza...,AIza..."

# Option C: OpenRouter (free tier, 50 requests/day per free key)
python scripts/setup_local_env.py --provider openrouter --policy consent --openrouter-key "sk-or-..."

# Option D: Groq (free tier, 1,000 req/day, slower 8,000 TPM rate limit)
python scripts/setup_local_env.py --provider groq --policy consent --groq-key "gsk_..."

# Option E: Offline deterministic test mode (0 external chat API calls; uses local Ollama embeddings)
python scripts/setup_local_env.py --provider mock --policy consent
```

### Step 3: Mandatory Pre-Flight Check (`Run Before Evaluating or Serving`)

**Always run `harmony-memory check` before launching the server, CLI, or unseen conversation tests.** This verifies your API key, embedding service, and local SQLite path cleanly in one table (exit code `0` = ready; `1` = fix the highlighted config first):

```bash
# Auto-detects provider from .env / exported API keys:
harmony-memory check

# Or test a specific provider explicitly:
OPENAI_API_KEY="sk-..." harmony-memory check --provider openai
harmony-memory check --provider gemini
harmony-memory check --provider groq
harmony-memory check --provider openrouter
```

What green output looks like:
* **`Chat LLM` -> `CONFIGURED`** *(if it shows `MISSING KEY`, set the missing API key env var before continuing)*
* **`Embeddings` -> `OK`** *(shows live Ollama `768`-dim or OpenAI `1536`-dim latency; if `UNAVAILABLE`, start Ollama or pass `OPENAI_API_KEY` / `HARMONY_EMBED_PROVIDER=openai`)*
* **`SQLite Store` -> `OK`** *(automatically resolves to `<your-cloned-repo>/data/harmony_memory.db` — or `HARMONY_DB_PATH` — on every machine with zero hardcoded paths)*

> **Notes on Providers & Models:**
> - **Google Gemini (`gemini-2.5-flash-lite` default, `gemini-flash-lite-latest`, `gemini-2.5-flash`):** All three support strict `json_schema` extraction via Google's `/v1beta/openai` endpoint (`gemini-2.5-flash-lite` is fastest; `gemini-flash-lite-latest` is a separate daily quota pool; `gemini-2.5-flash` is slower due to thinking; avoid `gemini-flash-latest` which returned transient `503`). Free AI Studio tier allows `20` req/day per project per model (`10-15` RPM), so listing multiple project keys comma-separated in `GEMINI_API_KEY` automatically rotates across keys and temporarily falls back from `gemini-2.5-flash-lite` -> `gemini-flash-lite-latest` -> `gemini-2.5-flash` (~60s cooldown, never permanently banning any key or model).
> - **OpenRouter (`nvidia/nemotron-3.5-super-vl:free`):** Free accounts (`0` credits) allow **`50` `:free` requests/day**. Running the entire 30-conversation `data/conversations.jsonl` file with a live LLM consumes ~30 requests.
> - **Groq (`openai/gpt-oss-120b`):** Free tier allows `1,000` req/day, `8,000` tokens/minute (our retry logic handles `429` waits automatically). Follow exact Groq model IDs from `console.groq.com/docs/models`.
> - **Local Ollama (`nomic-embed-text:latest`):** Unlimited and free for query/memory embeddings! Our client omits `"dimensions"` automatically so Ollama's `768`-dim model works without errors.
> - **OpenAI (`OPENAI_API_KEY`, default `gpt-4o-mini` + `text-embedding-3-small`):** Works automatically even with no `.env` file or Ollama installed when `OPENAI_API_KEY=sk-...` is set (or `--provider openai` / `HARMONY_LLM_PROVIDER=openai`). OpenAI embeddings (`text-embedding-3-small`, configurable via `OPENAI_EMBED_MODEL` / `HARMONY_EMBED_PROVIDER=openai` — follow exact OpenAI model names from `platform.openai.com/docs/models`) are selected automatically for OpenAI mode (or force local Ollama with `HARMONY_EMBED_PROVIDER=ollama`). Missing API keys for non-`mock` providers fail immediately with **`API key required`** instead of silently falling back to mock.
> - **`.env` Precedence Note:** API keys (`GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`) in `.env` take priority over stale shell environment variables with the same name, while `--provider` / `HARMONY_LLM_PROVIDER` and `--model` / `HARMONY_CHAT_MODEL` override `.env` per command.

---

## Live Demo #1: Web Chat & Memory Inspector (Recommended for Review)

Start the server with your chosen provider (`--provider` and optional `--model` override `.env` cleanly):

```bash
# Start Web UI with OpenAI (default: gpt-4o-mini + text-embedding-3-small)
OPENAI_API_KEY="sk-..." harmony-memory serve --provider openai

# Start Web UI with Google Gemini (default: gemini-2.5-flash-lite)
harmony-memory serve --provider gemini
# Or specify another Gemini model pool (separate daily quota):
harmony-memory serve --provider gemini --model gemini-flash-lite-latest

# Start Web UI with OpenRouter (default: nvidia/nemotron-3.5-super-vl:free)
harmony-memory serve --provider openrouter

# Start Web UI with Groq (default: openai/gpt-oss-120b)
harmony-memory serve --provider groq

# Start Web UI offline (deterministic fixture extractor + local Ollama embeddings)
harmony-memory serve --provider mock
```

Then open **`http://127.0.0.1:8000`** in your browser. *(To demo across both your laptop and phone on the same Wi-Fi, start with `harmony-memory serve --provider gemini --host 0.0.0.0 --port 8000` and open `http://<your-laptop-LAN-IP>:8000` from your phone using the same **User** ID.)*

### 5-Minute Walkthrough in the Web UI

1. **Learn facts (Conversation 1):**
   Send:
   > `I'm vegetarian, hate cilantro, and I live in Delhi. Keep running plans in miles.`
   * **How `Sync learn` works:** In the top toolbar, **`Sync learn` is ticked (checked) by default** so memory extraction finishes and updates the **Stored Memories** panel immediately alongside the reply (`learn_sync: true`). **Uncheck `Sync learn`** if you want faster replies without waiting on extraction — memory extraction will run asynchronously in the background (`learn_sync: false`), and the sidebar auto-refreshes (`syncing memory...`) once extraction finishes!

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

Pass `--provider` (and optional `--model`) to chat from your terminal with async memory learning and fast cross-session recall:

```bash
# Terminal CLI with OpenAI (default: gpt-4o-mini + text-embedding-3-small)
OPENAI_API_KEY="sk-..." harmony-memory chat --provider openai --user demo_user

# Terminal CLI with Google Gemini (default: gemini-2.5-flash-lite)
harmony-memory chat --provider gemini --user demo_user
# Or switch to alternate Gemini quota pool:
harmony-memory chat --provider gemini --model gemini-flash-lite-latest --user demo_user

# Terminal CLI with OpenRouter (default: nvidia/nemotron-3.5-super-vl:free)
harmony-memory chat --provider openrouter --user demo_user

# Terminal CLI with Groq (default: openai/gpt-oss-120b)
harmony-memory chat --provider groq --user demo_user

# Terminal CLI offline (deterministic fixture mode + local Ollama embeddings)
harmony-memory chat --provider mock --user demo_user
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

## Running on Unknown / Unseen Conversations (Evaluator Guide)

1. **First run `harmony-memory check` (or `OPENAI_API_KEY="sk-..." harmony-memory check --provider openai`)** to confirm your API key, embedding model (`OK`), and SQLite path are green (exit code `0`).
2. Use any live provider key (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`, or `OPENROUTER_API_KEY`) — **never use `--provider mock` for unseen conversations**, as `mock` is only an offline deterministic test fixture for `data/conversations.jsonl`.

### Option A: Batch-ingest any unseen `.jsonl` file + inspect results
Each line in your unseen `.jsonl` file should match:
`{"conversation_id": "c_new_1", "user_id": "u_new", "started_at": "2026-12-08T10:00:00Z", "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}` (`started_at` is optional).

```bash
# Run on a fresh isolated DB with your unseen JSONL file (e.g., OpenAI or Gemini/Groq/OpenRouter):
OPENAI_API_KEY="sk-..." HARMONY_DB_PATH="/tmp/unseen_eval.db" \
  harmony-memory ingest-jsonl /path/to/unseen_conversations.jsonl

# Inspect every extracted current/past memory & supersedes link for a user:
HARMONY_DB_PATH="/tmp/unseen_eval.db" harmony-memory memories --user u_new --status all --json

# Test forget or search from CLI:
HARMONY_DB_PATH="/tmp/unseen_eval.db" harmony-memory forget --user u_new --query "topic to forget"
```

*(Add `HARMONY_SENSITIVITY_POLICY=strict` if evaluating strict Legal hard-block mode, vs default `consent`.)*

### Option B: Test multi-session unseen flows over HTTP REST API
Start a clean server pointing at a fresh database (`OPENAI_API_KEY="sk-..." HARMONY_DB_PATH="/tmp/unseen_api.db" harmony-memory serve`):

```bash
# 1. Learn from an unseen message (use learn_sync:true to wait for extraction, or false for <300ms async chat):
curl -s -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"u_unseen","conversation_id":"sess_1","message":"I moved to Bangalore last month and prefer concise bullet responses.","learn_sync":true}'

# 2. Retrieve & use memory in a brand-new conversation (same user_id, new conversation_id):
curl -i -s -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"u_unseen","conversation_id":"sess_2","message":"Recommend three weekend cafes nearby."}'
# Inspect X-Memory-Retrieval-Ms header (must stay <= 300ms)

# 3. Inspect current vs past memories, version history, and semantic search:
curl -s 'http://127.0.0.1:8000/memories?user_id=u_unseen&status=all'
curl -s -X POST http://127.0.0.1:8000/memories/search \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"u_unseen","query":"Where does the user live?"}'

# 4. Verify in-chat immediate forget & tombstone erasure:
curl -s -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"u_unseen","conversation_id":"sess_2","message":"Forget where I live."}'

# 5. Or ingest a full multi-turn unseen conversation object directly:
curl -s -X POST http://127.0.0.1:8000/ingest \
  -H 'Content-Type: application/json' \
  -d '{"conversation_id":"sess_3","user_id":"u_unseen","messages":[{"role":"user","content":"..."}]}'

# 6. Check retrieval p50/p95/max latency & token metrics:
curl -s http://127.0.0.1:8000/metrics
```

---

## Running Tests & the 30-Conversation Evaluation (`data/conversations.jsonl`)

### 1. Run full automated unit, policy, API, and 30-conversation test suite (`0` cloud quota used)
```bash
python -m unittest tests/test_policy_and_store.py tests/test_conversations_e2e.py -v
```

### 2. Run the 30-conversation benchmark evaluator with live embeddings (Ollama or OpenAI)
```bash
# Offline deterministic extractor + live Ollama embeddings (tests <300ms recall across all 6 users u1..u6):
python scripts/run_conversations_eval.py --provider mock

# Live LLM extraction across all 30 conversations:
python scripts/run_conversations_eval.py --provider gemini
python scripts/run_conversations_eval.py --provider gemini --model gemini-flash-lite-latest
python scripts/run_conversations_eval.py --provider openrouter
python scripts/run_conversations_eval.py --provider groq
python scripts/run_conversations_eval.py --provider openai
```

### 3. Run live provider integration smoke test (Configured embedder + chosen chat provider)
```bash
HARMONY_LLM_PROVIDER=gemini python -m unittest tests/test_live_providers.py -v
HARMONY_LLM_PROVIDER=openrouter python -m unittest tests/test_live_providers.py -v
HARMONY_LLM_PROVIDER=groq python -m unittest tests/test_live_providers.py -v
OPENAI_API_KEY=sk-... python -m unittest tests/test_live_providers.py -v
```

---

## REST API Quick Reference

| Method & Path | Purpose | Example |
|---|---|---|
| `GET /` | Web Chat & Memory Inspector UI | Browser `http://127.0.0.1:8000/` |
| `GET /health` | Service, LLM config & embedding backend probe | `curl -s http://127.0.0.1:8000/health` |
| `GET /metrics` | Live `p50`/`p95`/`max` recall ms & token cost estimate | `curl -s http://127.0.0.1:8000/metrics` |
| `POST /chat` | Turn chat + `<300ms` recall + `"forget that"` + async/sync learn | `curl -s -X POST http://127.0.0.1:8000/chat -H 'Content-Type: application/json' -d '{"user_id":"u1","conversation_id":"s1","message":"I moved to Pune","learn_sync":true}'` |
| `POST /ingest` | Batch ingest a multi-turn conversation JSON object | Same schema as `data/conversations.jsonl` |
| `GET /memories?user_id=u1&status=all` | List `current` / `past` / `retracted` memories | `curl -s 'http://127.0.0.1:8000/memories?user_id=u1&status=all'` |
| `POST /memories/search` | Hybrid FTS5 + cosine vector search (Ollama / OpenAI) | `curl -s -X POST http://127.0.0.1:8000/memories/search -H 'Content-Type: application/json' -d '{"user_id":"u1","query":"Where does the user live?"}'` |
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
3. Complete, unedited coding-agent session log(s) are included under `sessions/` (with all API keys/secrets redacted cleanly).
