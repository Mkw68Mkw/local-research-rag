"""Production table extraction, Markdown serialization, and chunking."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from app.ingestion import (
    TextBlock,
    chunk_blocks,
    extract_pdf_blocks,
    markdown_table,
    normalize_table_cell,
)

HR = Path(__file__).resolve().parents[1] / "data" / "pdfs" / "Z_RL_Handbuch_Human_Resources.pdf"
SYNTHETIC = Path(__file__).resolve().parent / "datasets" / "synthetic_testhandbuch.pdf"


def test_multiline_cells_keep_numbers_and_wording() -> None:
    assert (
        normalize_table_cell("Bis und mit dem Kalenderjahr, in dem das 20. Altersjahr vollendet\nwird sowie den Lernenden")
        == "Bis und mit dem Kalenderjahr, in dem das 20. Altersjahr vollendet wird sowie den Lernenden"
    )
    assert normalize_table_cell("Verwaltungsdirek-\ntor:in") == "Verwaltungsdirektor:in"
    assert normalize_table_cell("Kurzbezeichnu\nng") == "Kurzbezeichnung"
    assert normalize_table_cell("Doktorierende\nSNF") == "Doktorierende SNF"
    assert normalize_table_cell("226.8") == "226.8"
    assert normalize_table_cell("210.0") == "210.0"


def test_markdown_uses_the_first_extracted_row_as_header() -> None:
    markdown = markdown_table(
        [
            ["Alter", "Tage", "Stunden"],
            ["Bis und mit dem Kalenderjahr, in dem das 20. Altersjahr vollendet\nwird sowie den Lernenden", "27", "226.8"],
            ["Vom Beginn des Kalenderjahres an, in dem das 21. Altersjahr\nvollendet wird", "25", "210.0"],
        ]
    )
    assert markdown.splitlines()[0] == "| Alter | Tage | Stunden |"
    assert "sowie den Lernenden" in markdown
    assert "226.8" in markdown
    assert "210.0" in markdown
    assert "100 % folgender Ferienanspruch" not in markdown


def test_small_tables_stay_in_one_chunk() -> None:
    table = (
        "| Alter | Tage | Stunden |\n"
        "| --- | --- | --- |\n"
        "| Bis 24 Jahre | 28 | 224 |\n"
        "| 25 bis 49 Jahre | 26 | 208 |"
    )
    blocks = [
        TextBlock(9, "5.2 Ferienanspruch", True, page_end=9),
        TextBlock(9, "Der Anspruch richtet sich nach dem Alter.", False, page_end=9),
        TextBlock(9, table, False, page_end=10, is_table=True),
        TextBlock(10, "Die Ferien sind im laufenden Kalenderjahr zu beziehen.", False, page_end=10),
    ]
    chunks = chunk_blocks(blocks, max_tokens=40)
    table_chunks = [chunk for chunk in chunks if "| Alter | Tage | Stunden |" in chunk.text]
    assert len(table_chunks) == 1
    assert "| Bis 24 Jahre | 28 | 224 |" in table_chunks[0].text
    assert "| 25 bis 49 Jahre | 26 | 208 |" in table_chunks[0].text
    assert table_chunks[0].page_start == 9
    assert table_chunks[0].page_end == 10


def test_hr_vacation_table_is_one_markdown_table() -> None:
    blocks = extract_pdf_blocks(HR)
    tables = [block for block in blocks if block.is_table and "226.8" in block.text and "210.0" in block.text]
    assert len(tables) == 1
    table = tables[0]
    assert table.page_number == 25
    assert table.last_page() == 26
    lines = [line for line in table.text.splitlines() if line.startswith("|")]
    assert lines[0] == "| Alter | Tage | Stunden |"
    assert lines[1] == "| --- | --- | --- |"
    data_rows = lines[2:]
    assert len(data_rows) == 4
    assert data_rows[0].startswith("| Bis und mit dem Kalenderjahr, in dem das 20. Altersjahr vollendet wird sowie den Lernenden | 27 | 226.8 |")
    assert data_rows[1].startswith("| Vom Beginn des Kalenderjahres an, in dem das 21. Altersjahr vollendet wird | 25 | 210.0 |")
    assert data_rows[2].startswith("| Vom Beginn des Kalenderjahres an, in dem das 50. Altersjahr vollendet wird | 27 | 226.8 |")
    assert data_rows[3].startswith("| Vom Beginn des Kalenderjahres an, in dem das 60. Altersjahr vollendet wird | 32 | 268.8 |")

    texts = [block.text for block in blocks]
    assert "7.3 Ferien" in texts
    assert any("folgender Ferienanspruch zu (§ 79 Abs. 1 VVO)" in text for text in texts)
    assert "Alter Tage Stunden" not in texts
    assert not any(text.startswith("Vom Beginn des Kalenderjahres an, in dem das 50. Altersjahr") and "|" not in text for text in texts)

    chunks = chunk_blocks(blocks, max_tokens=512)
    vacation_chunks = [chunk for chunk in chunks if "| Alter | Tage | Stunden |" in chunk.text]
    assert len(vacation_chunks) == 1
    assert vacation_chunks[0].page_start <= 25
    assert vacation_chunks[0].page_end >= 26
    assert "268.8" in vacation_chunks[0].text
    assert "7.3 Ferien" in vacation_chunks[0].text


def test_synthetic_cross_page_vacation_table_keeps_all_rows() -> None:
    blocks = extract_pdf_blocks(SYNTHETIC)
    tables = [block for block in blocks if block.is_table and "Alter im Kalenderjahr" in block.text]
    assert len(tables) == 1
    table = tables[0]
    assert table.page_number == 9
    assert table.last_page() == 10
    assert "| Bis 24 Jahre | 28 | 224 |" in table.text
    assert "| 25 bis 49 Jahre | 26 | 208 |" in table.text
    assert "| 50 bis 59 Jahre | 30 | 240 |" in table.text
    assert "| Ab 60 Jahren | 34 | 272 |" in table.text
    texts = [block.text for block in blocks]
    assert "5.2 Ferienanspruch" in texts
    assert "50 bis 59 Jahre 30 240" not in texts


def test_plain_pdf_without_ruled_tables_keeps_text(tmp_path: Path) -> None:
    path = tmp_path / "plain.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Nur ein Absatz ohne Tabelle.")
    document.save(path)
    document.close()
    blocks = extract_pdf_blocks(path)
    assert [block.text for block in blocks] == ["Nur ein Absatz ohne Tabelle."]
    assert not any(block.is_table for block in blocks)
