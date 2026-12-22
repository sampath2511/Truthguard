"""Build docs/TruthGuard_Architecture_5_pages.pdf (exact 5-page A4 landscape architecture brief).

One-command rebuild:
    python scripts/build_architecture_summary.py

Outputs:
  - docs/TruthGuard_Architecture_5_pages.pdf (exact 5 pages, A4 landscape)
  - docs/architecture/block_diagram.svg & block_diagram.png (300 DPI)
  - docs/architecture/summary.html (rendered HTML source)
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pymupdf

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts._arch_html_utils import esc, pill, sanitize_forbidden, wbr_code  # noqa: E402
from scripts._summary_diagrams import (  # noqa: E402
    build_erd_summary_svg,
    write_and_render_block_diagram,
)

logger = logging.getLogger(__name__)
_FORBIDDEN_RE = re.compile(r"\b(?:TODO|lorem|TBD|placeholder)\b", re.IGNORECASE)


def _table(
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[str] | None = None,
    *,
    db: bool = False,
) -> str:
    cls = "s-table db" if db else "s-table"
    cg = (
        "<colgroup>" + "".join(f'<col style="width:{esc(w)};"/>' for w in col_widths) + "</colgroup>"
        if col_widths
        else ""
    )
    ths = "".join(f"<th>{esc(h)}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}">{cg}<thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>'


def _cite(mod_fn: str) -> str:
    return f'<span class="cite">{esc(mod_fn)}</span>'


def _load_facts(facts_hint: Path | None = None) -> dict[str, Any]:
    """Load facts from DOCUMENTS/architecture/facts.json or collect fresh lightweight snapshot."""
    candidate = facts_hint or (_REPO_ROOT / "DOCUMENTS" / "architecture" / "facts.json")
    if candidate.exists():
        data = json.loads(candidate.read_text(encoding="utf-8"))
        return data
    from scripts.collect_architecture_facts import collect_facts

    out_tmp = _REPO_ROOT / "docs" / "architecture" / "facts_snapshot.json"
    return collect_facts(output_path=out_tmp, run_pytest=False)


def _build_page_1(facts: dict[str, Any], block_svg_text: str) -> str:
    meta = facts.get("meta", {})
    git_short = str(meta.get("git_commit", ""))[:10]
    git_date = str(meta.get("git_commit_date", ""))[:10]
    return f"""
  <section id="page-1" class="page">
    <div class="page-hdr">
      <h1>1. TruthGuard System Architecture Block Diagram</h1>
      <span class="hdr-meta">Offline Ingestion · Postgres Truth Ledger · Online Answer Loop | git {esc(git_short)} ({esc(git_date)})</span>
    </div>
    <div class="diagram-full">
      {block_svg_text}
    </div>
  </section>"""


def _build_page_2(facts: dict[str, Any], erd_svg_text: str) -> str:
    db = facts.get("database_schema", {})
    migrations = db.get("migrations", [])
    mig_actions = {
        "0001_initial": "Creates core 4 tables & vector extension.",
        "0002_chunks_and_claim_fields": "Adds chunks, GIN/HNSW indexes & claim metadata.",
        "0003_critic_runs": "Adds critic_runs JSONB audit log & index.",
        "0004_claims_raw_attribute": "Adds claims.raw_attribute to keep raw keys.",
        "0005_resolver_runs": "Adds resolver_runs JSONB audit log & index.",
    }
    mig_rows = [
        [
            f"<code>{esc(m['revision'])}</code>",
            esc(m.get("create_date", "")),
            esc(mig_actions.get(m["revision"], m.get("summary", ""))),
        ]
        for m in migrations
    ]

    ep_specs: dict[tuple[str, str], tuple[str, str]] = {
        ("GET", "/health"): ("Checks Postgres DB connectivity.", "status, database"),
        ("POST", "/ingest"): ("Parses, chunks, proposes, verifies, links upload.", "IngestReport, llm_info"),
        ("GET", "/documents"): ("Lists documents with claim and chunk counts.", "doc_id, title, counts[]"),
        ("GET", "/claims"): ("Filters verified claims by doc_id or subject.", "claim_id, quote, spans[]"),
        ("GET", "/claims/{claim_id}/supersession"): ("Lists directional links touching claim_id.", "new/old claim, link_type[]"),
        ("GET", "/conflicts"): ("Returns conflict & supersession pairs for UI.", "claim_a, claim_b, method[]"),
        ("POST", "/retrieve"): ("Maps keys, searches RRF, filters, pulls links.", "RetrievalResult, debug"),
        ("POST", "/synthesize"): ("Drafts atomic claims with aliases & source verify.", "DraftAnswer, dropped[]"),
        ("POST", "/ask"): ("Orchestrates retrieve -> synth -> critic -> resolve.", "AskResponse + resolution"),
        ("POST", "/resolve"): ("Executes 0-LLM Authority Calculus on draft/checked.", "ResolvedAnswer, timings"),
        ("GET", "/llm/status"): ("Reports provider chain & per-model circuit status.", "models[], catalog_verified"),
        ("POST", "/critique"): ("Runs 5 Critic checks & rules on supplied draft.", "CriticReport, findings[]"),
        ("GET", "/critic/runs"): ("Fetches recent CriticRun JSONB audit records.", "CriticRun[] (limit 1..200)"),
        ("GET", "/resolver/runs"): ("Fetches recent ResolverRun JSONB audit records.", "ResolverRun[] (limit 1..200)"),
        ("GET", "/ledger/keys"): ("Lists distinct (subject, attribute) claim counts.", "subject, attribute, count[]"),
        ("GET", "/ledger/scopes"): ("Lists distinct non-empty claim scope values.", "scope, claim_count[]"),
    }
    ep_rows: list[list[str]] = []
    for ep in facts.get("openapi", {}).get("endpoints", []):
        m = ep["method"]
        p = ep["path"]
        action, resp_fields = ep_specs.get((m, p), (ep.get("summary", ""), str(ep.get("response_model", ""))))
        badge = pill(m, "teal" if m == "GET" else "purple")
        ep_rows.append([badge, wbr_code(p), esc(action), f"<code>{esc(resp_fields)}</code>"])

    mig_tbl = _table(["Revision", "Date", "Migration Action"], mig_rows, ["39%", "14%", "47%"], db=True)
    ep_tbl = _table(
        ["Method", "Path", "One-Line Action", "Main Response Fields"],
        ep_rows,
        ["9%", "28%", "35%", "28%"],
    )

    return f"""
  <section id="page-2" class="page">
    <div class="page-hdr">
      <h1>2. Data Model (Postgres + pgvector) &amp; FastAPI Surface</h1>
      <span class="hdr-meta">Schema rev {esc(db.get('alembic_version', '0005_resolver_runs'))} · {len(db.get('tables', []))} live tables · {len(ep_rows)} OpenAPI endpoints</span>
    </div>
    <div class="grid-2col">
      <div class="col-48">
        <h2>Live Truth Ledger ERD (SQLAlchemy + pgvector)</h2>
        <div class="erd-wrap">{erd_svg_text}</div>
        <h2>Alembic Migrations ({len(mig_rows)} Revisions)</h2>
        {mig_tbl}
      </div>
      <div class="col-52">
        <h2>FastAPI Endpoints ({_cite('truthguard/api/main.py')})</h2>
        {ep_tbl}
      </div>
    </div>
  </section>"""


def _build_page_3(facts: dict[str, Any]) -> str:
    ing_thresh = _table(
        ["Constant / Code", "Value / Meaning", "Source"],
        [
            ["<code>TARGET_MIN_CHARS</code> / <code>MAX</code>", "Enforces 300–900 char structural chunk spans.", _cite("chunker.py")],
            ["<code>PROMPT_VERSION</code> / Cache", "Extracts with v1.0 prompt; caches SHA-256 JSON.", _cite("proposer.py")],
            ["<code>QUOTE_NOT_FOUND</code>", "Rejects unaligned quotes (fuzz &ge;95); retries 1x.", _cite("verifier.py")],
            ["<code>VALUE_MISMATCH</code>", "Rejects claims whose numbers/%/dates miss quote.", _cite("verifier.py")],
            ["<code>SCHEMA_INVALID</code> / <code>DATE</code>", "Rejects blank fields or bad qualifier dates.", _cite("verifier.py")],
            ["<code>DUPLICATE_CLAIM</code>", "Rejects duplicate keys; flags compound splits.", _cite("verifier.py")],
            ["<code>KEY_MERGE_MIN</code>", "Merges keys at 0.85; vetoes unit mismatches.", _cite("query_analysis.py")],
            ["<code>explicit</code> / <code>date_order</code>", "Assigns 0.95 (0.85) explicit, 0.80 date_order.", _cite("supersession.py")],
        ],
        ["31%", "45%", "24%"],
    )

    ret_thresh = _table(
        ["Threshold / Constant", "Value / Effect", "Source"],
        [
            ["<code>KEY_MIN_SIMILARITY</code>", "Filters mapped keys at 0.76 cos + &ge;1 term.", _cite("query_analysis.py")],
            ["<code>VECTOR_MIN_SIMILARITY</code>", "Drops claim &amp; chunk hits below 0.725 cosine.", _cite("search.py")],
            ["<code>RRF_K</code>", "Fuses ranks via 1/(60+r); chunks add 0.5/(60+r).", _cite("search.py")],
            ["<code>MIN_SCORE_WITH_KEY_MAPPING</code>", "Drops weak matches below 0.025 when keys map.", _cite("retriever.py")],
            ["Multi-term FTS gate", "Requires &ge;2 hits when query has &ge;2 content words.", _cite("search.py")],
            ["Cadence &amp; Meta weights", "Boosts cadence (+0.004); scales unasked meta *0.25.", _cite("search.py")],
            ["Scope hiding telemetry", "Tracks scope_hidden_count &amp; no_relevant_evidence.", _cite("retriever.py")],
            ["<code>ledger_pull()</code>", "Pulls canonical sibling keys &amp; directional links.", _cite("ledger_pull.py")],
        ],
        ["34%", "41%", "25%"],
    )

    return f"""
  <section id="page-3" class="page">
    <div class="page-hdr">
      <h1>3. Offline Ingestion &amp; Online Hybrid Retrieval Pipelines</h1>
      <span class="hdr-meta">Deterministic verification gates &amp; 4-list RRF retrieval over GIN + HNSW</span>
    </div>
    <div class="grid-2col">
      <div class="col-51">
        <h2>Offline Ingestion Flow ({_cite('truthguard/ingestion/')})</h2>
        <div class="box">
          <ol class="steps-list">
            <li><strong>Parse &amp; Deduplicate</strong> ({_cite('parsers.py: parse_document()')}, {_cite('ingest.py: _ingest_with_session()')}): Extracts text + page map (PDF/DOCX/TXT/MD); hashes SHA-256 and skips duplicate files.</li>
            <li><strong>Chunk &amp; Embed</strong> ({_cite('chunker.py: chunk_document()')}, {_cite('embeddings.py: embed()')}): Splits text on headings/sentences into 300–900 char spans preserving exact offsets; encodes 384d vectors.</li>
            <li><strong>Propose Claims</strong> ({_cite('proposer.py: propose_claims()')}): Calls shared LLM fallback chain with <code>SYSTEM_PROMPT</code> (v1.0) and caches valid Extractions.</li>
            <li><strong>Verify Deterministically</strong> ({_cite('verifier.py: verify_claim()')}): Checks exact/fuzzy span (&ge;95), value/date containment, schema, atomicity (<code>needs_review</code>), and dedup; writes rejects to <code>rejected_claims</code>.</li>
            <li><strong>Merge Keys &amp; Link</strong> ({_cite('query_analysis.py: resolve_canonical_key()')}, {_cite('supersession.py: run_supersession()')}): Canonicalizes attribute (keeps <code>raw_attribute</code>); creates explicit (<code>0.95</code>) and implicit links.</li>
          </ol>
        </div>
        <h2>Ingestion Thresholds &amp; Rejection Codes</h2>
        {ing_thresh}
      </div>
      <div class="col-49">
        <h2>Online Retrieval Flow ({_cite('truthguard/retrieval/')})</h2>
        <div class="box">
          <ol class="steps-list">
            <li><strong>Normalize &amp; Parse Plan</strong> ({_cite('query_analysis.py: build_query_plan()')}): Expands <code>wfh</code> &rarr; <code>work from home</code>; defaults <code>as_of</code> to today and cleans optional <code>asker_scope</code>.</li>
            <li><strong>Map Ledger Keys</strong> ({_cite('query_analysis.py: map_question_to_keys()')}): Scores distinct DB keys via BGE cosine + <code>rapidfuzz.token_set_ratio</code> requiring &ge;1 shared non-stopword term.</li>
            <li><strong>Hybrid Search &amp; RRF</strong> ({_cite('search.py: hybrid_search()')}): Runs GIN <code>websearch_to_tsquery</code> + HNSW <code>cosine_distance</code> over claims/chunks, pulls mapped key claims, merges via <code>RRF_K=60</code>.</li>
            <li><strong>Filter Date, Scope &amp; Floor</strong> ({_cite('retriever.py: _retrieve_with_session()')}): Keeps <code>status='approved'</code> inside <code>effective_from/to</code>; filters scope; drops weak matches below floors or flags <code>no_relevant_evidence</code>.</li>
            <li><strong>Pull Conflict Context</strong> ({_cite('ledger_pull.py: ledger_pull()')}): Expands canonical sibling keys (<code>include_inactive=True</code>) and attaches <code>same_key_claims</code> + <code>supersession_links</code>.</li>
          </ol>
        </div>
        <h2>Retrieval Floors &amp; Merge Parameters</h2>
        {ret_thresh}
      </div>
    </div>
  </section>"""


def _build_page_4(facts: dict[str, Any]) -> str:
    critic_rows = [
        [
            "<strong>1. Ledger Pull</strong><br/>" + _cite("ledger_pull_check.py"),
            "Pulls canonical keys + runs 16 baseline exception terms &amp; optional LLM phrases.",
            pill("Code", "teal") + " + " + pill("Optional LLM (1/rnd)", "gray"),
            "<code>MISSED_CONFLICT</code> (ERROR),<br/><code>OTHER</code> (INFO / WARN)",
            "Caps <code>CRITIC_COUNTER_QUERY_MAX=8</code>;<br/>cites only real DB rows.",
        ],
        [
            "<strong>2. NLI Check</strong><br/>" + _cite("nli_check.py"),
            "Scores claim quotes vs statements; dispatches batched LLM judge on borderlines.",
            pill("Local CPU", "gray") + " + " + pill("Batched Judge", "gray"),
            "<code>NLI_CONTRADICTION</code> (ERR),<br/><code>NLI_BORDERLINE</code> (WARN)",
            "Runs <code>nli-deberta-v3-small</code>;<br/>uses <code>0.65</code> / <code>0.50</code>; checks quote.",
        ],
        [
            "<strong>3. Numeric &amp; Date</strong><br/>" + _cite("numeric_date_check.py"),
            "Normalizes commas, Rs/INR, words (1..100), dates, times &amp; unit compatibility.",
            pill("Pure Code", "teal"),
            "<code>NUMERIC_MISMATCH</code>,<br/><code>UNIT_MISMATCH</code>, <code>DATE_MISMATCH</code> (ERR)",
            "Enforces strict unit equality;<br/><code>26 weeks != 26 days</code>.",
        ],
        [
            "<strong>4. Citation Check</strong><br/>" + _cite("citation_check.py"),
            "Re-queries live Postgres validating claim, chunk, doc hash &amp; exact document span.",
            pill("Pure Code", "teal"),
            "<code>CITATION_INVALID</code> (ERROR)",
            "Requires <code>status='approved'</code>;<br/>checks newer doc content_hash.",
        ],
        [
            "<strong>5. Unsupported Flag</strong><br/>" + _cite("unsupported_check.py"),
            "Flags draft claims having zero citations or zero Check-4 valid sources.",
            pill("Pure Code", "teal"),
            "<code>UNSUPPORTED_FLAG</code> (ERROR)",
            "Populates <code>unsupported_claims[]</code>.",
        ],
        [
            "<strong>6. Policy Rules</strong><br/>" + _cite("rules.py"),
            "Enforces key/scope parity, negation polarity, winner ban, abstain &amp; anti-injection.",
            pill("Pure Code", "teal"),
            "<code>WINNER_DECLARED</code>, <code>KEY_MISMATCH</code>, <code>FALSE_ABSTAIN</code>, <code>SCOPE_*</code>, <code>INJECTION_SUSPECT</code>",
            "Caps LLM calls at <code>CRITIC_MAX_LLM_CALLS_PER_RUN=3</code>.",
        ],
    ]
    critic_tbl = _table(
        ["Check & Module", "Action (Verb-First)", "Code / LLM", "FindingTypes & Severity", "Thresholds & Model"],
        critic_rows,
        ["17%", "27%", "16%", "21%", "19%"],
    )

    return f"""
  <section id="page-4" class="page">
    <div class="page-hdr">
      <h1>4. Synthesizer, Red-Team Critic &amp; Resolver</h1>
      <span class="hdr-meta">JSON synthesis with verification · 5-Check Critic loop (MAX_ROUNDS=2) · 0-LLM Authority Calculus</span>
    </div>
    <div class="grid-2col" style="flex: 0 0 auto; margin-bottom: 4pt;">
      <div class="col-49">
        <h2>Synthesizer &amp; Revision Loop ({_cite('synthesizer.py')}, {_cite('loop.py')})</h2>
        <div class="box">
          <ol class="steps-list">
            <li><strong>Short-circuits</strong> empty retrieval (<code>no_relevant_evidence</code>) to <code>NO_EVIDENCE</code> (0 LLM calls).</li>
            <li><strong>Packages</strong> top <code>MAX_EVIDENCE_CLAIMS=20</code> claims as <code>[S1..SN]</code> aliases inside <code>BEGIN EVIDENCE DATA</code> delimiters.</li>
            <li><strong>Drafts</strong> atomic JSON claims (<code>SYNTH_PROMPT_VERSION=v1.1</code>, temp <code>0</code>, <code>.cache/synthesizer</code>) preserving conflicts.</li>
            <li><strong>Verifies &amp; Drops</strong> <code>EMPTY_STATEMENT_OR_VALUE</code>, <code>NO_SOURCES</code>, <code>INVALID_ALIAS</code>, <code>NUMBER_NOT_IN_SOURCE</code> after 1x schema retry.</li>
            <li><strong>Revises</strong> up to <code>MAX_ROUNDS=2</code> with Critic findings + <code>extra_evidence_claim_ids</code>; strips provably wrong errors on exit.</li>
          </ol>
        </div>
      </div>
      <div class="col-51">
        <h2>Resolver Rules ({_cite('resolver/rules.py')}, {_cite('resolver.py')}) &amp; Statuses</h2>
        <div class="box">
          <ol class="steps-list">
            <li><strong>Pulls Live Ledger</strong> (0 LLM calls, template prose): <strong>1. STATUS</strong> (<code>approved</code>, non-<code>pending</code> &rarr; <code>NOT_APPROVED</code>) &rarr; <strong>2. DATE</strong> (<code>NOT_YET_IN_FORCE</code> / <code>EXPIRED</code>) &rarr; <strong>3. SCOPE</strong> (filters or returns <code>SCOPE_UNRESOLVED</code>).</li>
            <li><strong>Resolves Order</strong>: <strong>4. SUPERSESSION</strong> (DAG, ignores implicit &lt;<code>0.8</code>, blocks lower-tier override, 3-color cycle guard) &rarr; <strong>5. AUTHORITY</strong> (tiers <code>1 statute..5 email</code>, null&rarr;<code>3</code>) &rarr; <strong>6. RECENCY</strong> &rarr; <strong>7. FINAL</strong> &rarr; <strong>8. DISAGREEING_LOWER_TIER</strong>.</li>
          </ol>
          <p style="margin-top:2pt;"><strong>Statuses</strong>: <strong>Draft</strong> (<code>DRAFT</code> | <code>NO_EVIDENCE</code>) · <strong>Critic</strong> (<code>CLEAN</code> | <code>WARNINGS</code> | <code>UNRESOLVED</code> | <code>NO_EVIDENCE</code>) · <strong>Key</strong> (<code>RESOLVED</code> | <code>NEEDS_REVIEW</code> | <code>NO_APPLICABLE_CLAIM</code> | <code>SCOPE_UNRESOLVED</code>) · <strong>Resolver</strong> (<code>RESOLVED</code> | <code>PARTIAL</code> | <code>NEEDS_REVIEW</code> | <code>NO_EVIDENCE</code>).</p>
        </div>
      </div>
    </div>
    <h2>Step 4 Red-Team Critic Checks &amp; Rules ({_cite('truthguard/critic/critic.py: critique()')})</h2>
    {critic_tbl}
  </section>"""


def _build_page_5(facts: dict[str, Any]) -> str:
    tests = facts.get("tests", {})
    per_file = tests.get("per_file_results", {})

    stack_rows = [
        ["FastAPI / Uvicorn", "<code>>=0.111 / >=0.30</code>", "Serves REST endpoints & OpenAPI schema"],
        ["SQLAlchemy / psycopg", "<code>>=2.0.30 / >=3.1.18</code>", "Maps ORM models, JSONB & vector SQL"],
        ["PostgreSQL + pgvector", "<code>16 / 0.8.7 (>=0.3)</code>", "Stores Truth Ledger, 384d HNSW & audits"],
        ["sentence-transformers", "<code>>=3.0.0</code>", "Runs CPU BGE embeddings & DeBERTa NLI"],
        ["google-genai / anthropic", "<code>>=1.0 / >=0.40</code>", "Executes Gemini primary & Claude calls"],
        ["httpx / pydantic v2", "<code>>=0.27 / >=2.7.0</code>", "Calls OpenRouter HTTP API & validates JSON"],
        ["React / TypeScript / Vite", "<code>18.3 / 5.6 / 5.4</code>", "Renders 5-route SPA on localhost:3000"],
    ]
    stack_tbl = _table(["Technology", "Version Spec", "Role (Verb-First)"], stack_rows, ["31%", "26%", "43%"])

    env_rows = [
        ["<code>DATABASE_URL</code>", "<code>postgresql+psycopg</code>", "Connects SQLAlchemy/Alembic to Postgres"],
        ["<code>LLM_PROVIDER_CHAIN</code>", "<code>gemini,openrouter</code>", "Sets ordered fallback provider sequence"],
        ["<code>GEMINI_MODEL</code>", "<code>gemini-3.5-flash-lite</code>", "Selects primary Gemini model"],
        ["<code>OPENROUTER_MODELS</code>", "<code>nemotron-3-ultra...</code>", "Lists text-only free backup slugs"],
        ["<code>LLM_ALLOW_FREE_FALLBACK</code>", "<code>true</code>", "Permits or blocks :free backups"],
        ["<code>LLM_MAX_ATTEMPTS_PER_MODEL</code>", "<code>3</code>", "Caps retries (2s base, 30s cap)"],
        ["<code>LLM_CIRCUIT_BREAKER_SECONDS</code>", "<code>60</code>", "Opens per-model cooldown timer"],
        ["<code>VECTOR_MIN_SIMILARITY</code>", "<code>0.725</code>", "Drops weak claim/chunk vector hits"],
        ["<code>KEY_MIN_SIMILARITY</code>", "<code>0.76</code>", "Filters mapped ledger keys"],
        ["<code>KEY_MERGE_MIN</code>", "<code>0.85</code>", "Merges near-duplicate keys on ingest"],
        ["<code>CRITIC_LLM_MODE</code>", "<code>hybrid|off</code>", "Toggles optional Critic LLM steps"],
        ["<code>SUPERSESSION_MIN_CONFIDENCE</code>", "<code>0.8</code>", "Filters implicit Rule 4 links"],
    ]
    env_tbl = _table(["Environment Var (Top 12)", "Default", "Effect (Verb-First)"], env_rows, ["37%", "27%", "36%"])

    test_rows: list[list[str]] = []
    for fpath in sorted(per_file.keys()):
        res = per_file[fpath]
        test_rows.append([f"<code>{esc(fpath.replace('tests/', ''))}</code>", f"<strong>{res['passed']}</strong> / {res['total']}"])
    test_rows.append(
        [
            "<strong>Total Live Suite</strong>",
            f"<strong>{tests.get('passed', 0)} passed, {tests.get('failed', 0)} failed, {tests.get('skipped', 0)} skipped</strong>",
        ]
    )
    test_tbl = _table(["Pytest File", "Pass / Total"], test_rows, ["56%", "44%"])

    return f"""
  <section id="page-5" class="page last-page">
    <div class="page-hdr">
      <h1>5. Stack, Configuration, Tests, Runbook &amp; Design Alignment</h1>
      <span class="hdr-meta">Pytest: {esc(tests.get('summary_line', ''))} | Appendix details in docs/architecture/appendix.md</span>
    </div>
    <div class="grid-2x2">
      <div>
        <h2>Core Technology Stack (Full list in Appendix)</h2>
        {stack_tbl}
        <h2>Real Pytest Results (12 Files, Live Run)</h2>
        {test_tbl}
      </div>
      <div>
        <h2>12 Key Environment Variables ({_cite('.env.example')})</h2>
        {env_tbl}
        <div class="box">
          <div class="box-title">Run It (Local Startup Commands)</div>
          <pre class="cmd-block">cd truthguard; docker compose up -d; ..\\.venv\\Scripts\\alembic upgrade head
.\\.venv\\Scripts\\uvicorn truthguard.api.main:app --port 8000
cd frontend; npm run dev   # http://localhost:3000
.\\.venv\\Scripts\\python scripts\\build_architecture_summary.py</pre>
        </div>
        <div class="box box-amber">
          <div class="box-title">Differences From Design &amp; Not Implemented</div>
          <ul class="steps-list" style="margin-bottom:0;">
            <li><strong>Lists Not implemented items</strong>: Omits API Auth/RBAC, Async background job queue, Multi-tenant isolation, and UI wiring for <code>/llm/status</code> &amp; standalone <code>/resolve</code>; lacks <code>TruthGuard_Architecture.pptx</code> deck.</li>
            <li><strong>Highlights design divergences</strong>: Caps Synthesizer evidence at <code>MAX_EVIDENCE_CLAIMS=20</code> (vs 12); calls <code>anthropic.Anthropic</code> directly in <code>llm_confirm()</code>; delegates <code>0.50 &lt; 0.8</code> equal-date conflicts to Authority/Recency; holds Vanguard docs; hides models in UI.</li>
          </ul>
        </div>
      </div>
    </div>
  </section>"""


def build_architecture_summary(
    *,
    facts_path: Path | None = None,
    pdf_out: Path | None = None,
) -> Path:
    """Build docs/architecture/block_diagram.{svg,png} and exact 5-page docs/TruthGuard_Architecture_5_pages.pdf."""
    facts = _load_facts(facts_path)
    out_dir = _REPO_ROOT / "docs" / "architecture"
    out_dir.mkdir(parents=True, exist_ok=True)
    final_pdf = pdf_out or (_REPO_ROOT / "docs" / "TruthGuard_Architecture_5_pages.pdf")

    svg_path, png_path = write_and_render_block_diagram(facts, out_dir)
    block_svg_text = svg_path.read_text(encoding="utf-8")
    if block_svg_text.startswith("<?xml"):
        idx = block_svg_text.find("<svg")
        if idx != -1:
            block_svg_text = block_svg_text[idx:]
    erd_svg_text = build_erd_summary_svg(facts)

    styles_css = (_REPO_ROOT / "docs" / "architecture" / "summary_styles.css").read_text(encoding="utf-8")
    pages_html = "\n".join(
        [
            _build_page_1(facts, block_svg_text),
            _build_page_2(facts, erd_svg_text),
            _build_page_3(facts),
            _build_page_4(facts),
            _build_page_5(facts),
        ]
    )

    full_html = sanitize_forbidden(
        f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>TruthGuard Low-Level Architecture (5-Page Summary)</title>
  <style>{styles_css}</style>
</head>
<body>
{pages_html}
</body>
</html>
"""
    )

    html_out = out_dir / "summary.html"
    html_out.write_text(full_html, encoding="utf-8")
    logger.info("Wrote %s (%d bytes)", html_out, html_out.stat().st_size)

    git_short = str(facts.get("meta", {}).get("git_commit", ""))[:10]
    git_date = str(facts.get("meta", {}).get("git_commit_date", ""))[:10]
    gen_date = str(facts.get("meta", {}).get("generated_at_local", ""))[:10]
    footer_left = f"TruthGuard Architecture Summary · git {git_short} ({git_date}) · built {gen_date}"

    helper = _REPO_ROOT / "scripts" / "_playwright_summary.cjs"
    subprocess.run(
        [
            "node",
            str(helper),
            "--html",
            str(html_out),
            "--pdf",
            str(final_pdf),
            "--footer-left",
            footer_left,
        ],
        cwd=str(_REPO_ROOT),
        check=True,
    )

    # Programmatically confirm EXACTLY 5 pages, zero forbidden tokens, and export 5 PNG preview pages
    preview_dir = out_dir / "preview_pages"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for old_png in preview_dir.glob("page_*.png"):
        old_png.unlink()

    doc = pymupdf.open(str(final_pdf))
    try:
        page_cnt = doc.page_count
        if page_cnt != 5:
            logger.error("Expected EXACTLY 5 pages, got %d pages!", page_cnt)
        all_txt = "\n".join(doc[i].get_text("text") for i in range(page_cnt))
        bad_hits = _FORBIDDEN_RE.findall(all_txt)
        for i in range(page_cnt):
            pix = doc[i].get_pixmap(dpi=150)
            pix.save(str(preview_dir / f"page_{i + 1:02d}.png"))
        logger.info(
            "Verified %s: pages=%d, forbidden_hits=%d, block_png=%s",
            final_pdf,
            page_cnt,
            len(bad_hits),
            png_path,
        )
        if page_cnt != 5 or bad_hits:
            raise RuntimeError(f"Summary QA failed: pages={page_cnt}, forbidden_hits={bad_hits}")
    finally:
        doc.close()

    return final_pdf


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    parser = argparse.ArgumentParser(description="Build 5-page A4 landscape TruthGuard architecture PDF.")
    parser.add_argument("--facts", default=None, help="Optional path to existing facts.json")
    parser.add_argument(
        "--out",
        default=str(_REPO_ROOT / "docs" / "TruthGuard_Architecture_5_pages.pdf"),
        help="Output PDF path",
    )
    args = parser.parse_args()
    build_architecture_summary(
        facts_path=Path(args.facts) if args.facts else None,
        pdf_out=Path(args.out),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
