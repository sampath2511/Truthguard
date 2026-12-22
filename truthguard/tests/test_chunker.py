"""Unit tests for truthguard.ingestion.chunker."""

from __future__ import annotations

from pathlib import Path

from truthguard.ingestion.chunker import chunk_document
from truthguard.ingestion.parsers import parse_txt

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def test_chunker_offset_invariant_on_all_fixtures() -> None:
    fixture_files = sorted(FIXTURES_DIR.glob("*.txt"))
    assert len(fixture_files) >= 4

    for fpath in fixture_files:
        parsed = parse_txt(fpath)
        chunks = chunk_document(parsed.text)
        assert len(chunks) >= 1
        for chunk in chunks:
            assert parsed.text[chunk.start_char : chunk.end_char] == chunk.text
            assert chunk.text.strip() == chunk.text


def test_chunker_splits_oversized_without_mid_sentence_break() -> None:
    sentences = [
        f"Clause {i} states that the attendance threshold for department {i} is 75 percent."
        for i in range(1, 25)
    ]
    long_text = "SECTION 1. GENERAL RULES\n\n" + " ".join(sentences)
    chunks = chunk_document(long_text, min_chars=200, max_chars=500)

    assert len(chunks) >= 3
    for chunk in chunks:
        assert long_text[chunk.start_char : chunk.end_char] == chunk.text
        # Every chunk except possibly the heading should end cleanly at sentence punctuation
        if len(chunk.text) > 50:
            assert chunk.text[-1] in ".!?"
