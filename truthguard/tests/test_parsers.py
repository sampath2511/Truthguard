"""Unit tests for truthguard.ingestion.parsers."""

from __future__ import annotations

from pathlib import Path

import docx
import fitz

from truthguard.ingestion.parsers import (
    page_for_offset,
    parse_document,
    parse_docx,
    parse_pdf,
    parse_txt,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def test_parse_txt_stable_hash_and_page_map() -> None:
    path = FIXTURES_DIR / "attendance_2022.txt"
    doc1 = parse_txt(path)
    doc2 = parse_document(path)

    assert doc1.text == doc2.text
    assert doc1.content_hash == doc2.content_hash
    assert len(doc1.content_hash) == 64
    assert doc1.page_map == [(0, len(doc1.text), 1)]
    assert page_for_offset(doc1.page_map, 0) == 1
    assert page_for_offset(doc1.page_map, len(doc1.text) - 1) == 1


def test_parse_pdf_multipage_page_map(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    pdf = fitz.open()
    p1 = pdf.new_page()
    p1.insert_text((72, 72), "Page one policy text.")
    p2 = pdf.new_page()
    p2.insert_text((72, 72), "Page two policy text.")
    pdf.save(str(pdf_path))
    pdf.close()

    parsed = parse_document(pdf_path)
    assert len(parsed.page_map) == 2
    s1, e1, n1 = parsed.page_map[0]
    s2, e2, n2 = parsed.page_map[1]
    assert n1 == 1 and n2 == 2
    assert "Page one policy text." in parsed.text[s1:e1]
    assert "Page two policy text." in parsed.text[s2:e2]
    assert page_for_offset(parsed.page_map, s1 + 2) == 1
    assert page_for_offset(parsed.page_map, s2 + 2) == 2

    # Hash stability
    assert parsed.content_hash == parse_pdf(pdf_path).content_hash


def test_parse_docx_paragraphs_and_tables(tmp_path: Path) -> None:
    docx_path = tmp_path / "sample.docx"
    d = docx.Document()
    d.add_heading("Fee Policy", level=1)
    d.add_paragraph("All students must pay fees on time.")
    table = d.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Category"
    table.cell(0, 1).text = "Amount"
    table.cell(1, 0).text = "UG"
    table.cell(1, 1).text = "Rs 1200"
    d.save(str(docx_path))

    parsed = parse_docx(docx_path)
    assert "Fee Policy" in parsed.text
    assert "All students must pay fees on time." in parsed.text
    assert "UG | Rs 1200" in parsed.text
    assert parsed.page_map == [(0, len(parsed.text), 1)]
