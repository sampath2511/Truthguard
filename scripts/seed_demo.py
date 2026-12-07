"""Seed the TruthGuard Postgres database with the 4 demo fixture documents using FakeLLM."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from truthguard.ingestion.ingest import ingest_file  # noqa: E402
from truthguard.tests.test_ingest_e2e import FIXTURES_DIR, FakeLLM  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)


def main() -> int:
    """Ingest all 4 fixture documents idempotently without requiring an API key."""
    llm = FakeLLM()
    reports = []
    for fpath in sorted(FIXTURES_DIR.glob("*.txt")):
        meta = json.loads(Path(f"{fpath}.meta.json").read_text(encoding="utf-8"))
        report = ingest_file(
            fpath,
            meta=meta,
            llm_client=llm,
            use_cache=False,
        )
        reports.append(report.model_dump())

    sys.stdout.write(json.dumps(reports, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
