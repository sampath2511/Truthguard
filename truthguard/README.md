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
