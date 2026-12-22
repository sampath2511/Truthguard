# TruthGuard — Ingestion & Truth Ledger Backend

TruthGuard is a conflict-aware document QA system. Its offline ingestion pipeline converts PDF, DOCX, and TXT documents into **verified atomic claims** stored in a Postgres + pgvector **Truth Ledger**.

Core rule: **THE LLM PROPOSES, CODE VERIFIES.** Every stored claim is deterministically verified and tied to an exact character span (`start_char`, `end_char`) in the normalized source text.

## Prerequisites

- Python 3.11+
- Docker & Docker Compose
- Anthropic API key (for live LLM extraction; tests run completely offline with `FakeLLM`)

## Setup

1. **Create and activate a virtual environment, then install dependencies:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r truthguard\requirements.txt
```

2. **Configure environment variables:**

```powershell
Copy-Item truthguard\.env.example truthguard\.env
# Edit truthguard\.env and set ANTHROPIC_API_KEY (or set LLM_PROVIDER=gemini and GEMINI_API_KEY)
```

3. **Start Postgres with pgvector:**

```powershell
cd truthguard
docker compose up -d
```

4. **Apply Alembic database migrations:**

```powershell
cd truthguard
..\.venv\Scripts\alembic upgrade head
```

## Running Tests

Run the full test suite (unit + E2E against Postgres, zero network calls):

```powershell
cd truthguard
..\.venv\Scripts\pytest -v
```

## CLI Ingestion

Ingest a single document:

```powershell
python -m truthguard.ingestion.ingest path\to\policy.pdf `
  --title "Attendance Circular 2024" `
  --issuer "Academic Office" `
  --doc-type "circular" `
  --issue-date 2024-07-01 `
  --effective-date 2024-07-01
```

Ingest a folder of documents (reads optional `<filename>.meta.json` sidecars):

```powershell
python -m truthguard.ingestion.ingest truthguard\tests\fixtures
```

## Running the API Server

```powershell
uvicorn truthguard.api.main:app --reload --port 8000
```

Endpoints:
- `GET /health` — database health check
- `POST /ingest` — upload and ingest a document (`multipart/form-data`)
- `GET /documents` — list ingested documents with claim counts
- `GET /claims?doc_id=&subject=` — query verified claims
- `GET /claims/{claim_id}/supersession` — list supersession/conflict links for a claim
- `GET /conflicts` — list supersession and conflict links with both claims and quotes
- `POST /retrieve` — run hybrid retrieval over claims and chunks
- `POST /synthesize` — retrieve and synthesize a single atomic DraftAnswer round
- `POST /ask` — run retrieve -> synthesize -> Red-Team Critic loop (`MAX_ROUNDS=2`) -> deterministic Step 5 Resolver (`Authority Calculus`), return `resolution`, `llm_info`, and persist `critic_runs` + `resolver_runs`
- `POST /critique` — run the 5 Critic checks and deterministic rules on a supplied DraftAnswer
- `POST /resolve` — run pure-code Step 5 Authority Calculus on a supplied `CheckedAnswer` or `DraftAnswer`
- `GET /critic/runs?limit=20` — list recent Critic verification audit runs
- `GET /resolver/runs?limit=20` — list recent Step 5 Resolver audit runs
- `GET /llm/status` — list configured LLM provider chain, model eligibility, OpenRouter catalog verification status, and per-model circuit breaker state (no secrets)

## Multi-Provider LLM Fallback & Resilience

TruthGuard routes all shared LLM calls (`ingestion/proposer.py`, Synthesizer, Critic optional LLM steps, and optional key mapping) through one shared fallback wrapper (`truthguard/llm_provider.py`). Every response still passes through the full deterministic verification pipeline (**LLM proposes, code verifies**).

> **Warning:** OpenRouter free endpoints may collect, store, or use submitted data according to their applicable policies. Do not enable free-model fallback for confidential, private, or sensitive documents. To forbid free OpenRouter endpoints completely, set `LLM_ALLOW_FREE_FALLBACK=false`.

Configure in `truthguard\.env` (see [`.env.example`](.env.example)):
- `LLM_PROVIDER_CHAIN` — ordered comma-separated providers (`gemini,openrouter` by default). If unset, preserves `LLM_PROVIDER` first (defaulting to `gemini,openrouter`), and appends `anthropic` automatically only when a real `ANTHROPIC_API_KEY` is configured and not already listed.
- `LLM_PROVIDER` — backward-compatible primary provider (`gemini`, `openrouter`, or `anthropic`).
- `GEMINI_API_KEY`, `GEMINI_MODEL` (default `gemini-3.5-flash-lite`), `GEMINI_FALLBACK_MODEL` (optional secondary Gemini model, defaults to empty) — verified against Gemini's model catalog at startup.
- `OPENROUTER_API_KEY`, `OPENROUTER_BASE_URL`, `OPENROUTER_MODELS` (text-only defaults `nvidia/nemotron-3-ultra-550b-a55b:free,nvidia/nemotron-3.5-lightning:free`) — OpenRouter Chat Completions backup slugs verified at startup via `GET {OPENROUTER_BASE_URL}/models`. Any `-vl` or image-input model is skipped automatically.
- `LLM_ALLOW_FREE_FALLBACK` — set `false` to block all `:free` OpenRouter models.
- `LLM_MAX_ATTEMPTS_PER_MODEL` (default `3`), `LLM_BACKOFF_BASE_SECONDS` (default `2`), `LLM_REQUEST_TIMEOUT_SECONDS` (default `60`) — exponential backoff with jitter and `Retry-After` support for transient errors (`429`, `5xx`, timeouts, connection errors). Permanent errors (`400`, `401`, `403`, `404`) never retry and mark the model `disabled` for the rest of the process.
- `LLM_CIRCUIT_BREAKER_SECONDS` (default `60`) — opens a per-`(provider, model)` circuit after transient exhaustion so subsequent requests skip straight to healthy backups until cooldown expires.
- `KEY_MERGE_MIN` (default `0.85`) — calibrated minimum similarity for merging near-duplicate ledger attributes during ingestion and via `scripts/normalize_existing_keys.py` (raw proposed attributes are preserved in `claims.raw_attribute`).

Verify live OpenRouter backup responses in an isolated temporary corpus:

```powershell
.\.venv\Scripts\python scripts\try_fallback.py
```

## Red-Team Critic Settings (Step 4)

Configure in `truthguard\.env` (defaults shown in `.env.example`):
- `CRITIC_LLM_MODE` — `hybrid` or `off` (defaults to `hybrid` if a real LLM key is set, else `off`). In `off` mode, no LLM calls are made and NLI-borderline claims stay `UNRESOLVED`.
- `CRITIC_MAX_LLM_CALLS_PER_RUN` — max Critic LLM calls per `/ask` run (default `3`).
- `CRITIC_COUNTER_QUERY_MAX` — max short counter-query phrases proposed by the Critic LLM (default `8`).
- `NLI_MODEL` — local cross-encoder model (default `cross-encoder/nli-deberta-v3-small`, ~552 MB).
- `NLI_ENTAIL_MIN` / `NLI_CONTRA_MIN` — calibrated NLI probability thresholds (default `0.65` / `0.50`; sweep via `scripts\calibrate_critic.py`).

## Resolver / Authority Calculus Settings (Step 5)

The Step 5 Resolver runs **100% deterministic code** (zero LLM calls; fixed template explanations only; never mutates ledger tables) in strict rule order:
`STATUS -> DATE -> SCOPE -> SUPERSESSION -> AUTHORITY -> RECENCY -> FINAL -> DISAGREEING LOWER TIER`.
- `SUPERSESSION_MIN_CONFIDENCE` — minimum confidence for `implicit_conflict` links to take effect in Step 4 (`SUPERSESSION`) before falling through to tier/recency checks (default `0.8`).

## Run everything

```powershell
# 1. Start Postgres + pgvector
cd truthguard
docker compose up -d

# 2. Apply database migrations
..\.venv\Scripts\alembic upgrade head

# 3. (Optional) Seed demo fixture data without an API key
cd ..
.\.venv\Scripts\python scripts\seed_demo.py

# 4. Start the FastAPI backend on port 8000
.\.venv\Scripts\uvicorn truthguard.api.main:app --reload --port 8000

# 5. In a second terminal, start the React frontend on port 3000
cd frontend
npm install
npm run dev

# 6. Open http://localhost:3000
```

## Rebuild the document

Regenerate the complete Low-Level Architecture artifact bundle (`DOCUMENTS/architecture/facts.json`, all 12 SVG/PNG diagrams in `DOCUMENTS/architecture/diagrams/`, the assembled HTML/CSS source, and `DOCUMENTS/TruthGuard_Low_Level_Architecture.pdf`) from live Postgres, OpenAPI, AST code introspection, and `pytest -v` in one command (while Docker Postgres and the FastAPI backend are running):

```powershell
.\.venv\Scripts\python scripts\build_architecture_doc.py
```

Intermediate artifacts are stored in `DOCUMENTS\architecture\` alongside the rendered PDF in `DOCUMENTS\TruthGuard_Low_Level_Architecture.pdf`.

## Rebuild the architecture summary

Regenerate the compact 5-page A4 landscape architecture PDF (`docs/TruthGuard_Architecture_5_pages.pdf`), slide-ready full-page diagram (`docs/architecture/block_diagram.svg` and 300 DPI `docs/architecture/block_diagram.png`), and companion appendix (`docs/architecture/appendix.md`) in one command:

```powershell
.\.venv\Scripts\python scripts\build_architecture_summary.py
```


