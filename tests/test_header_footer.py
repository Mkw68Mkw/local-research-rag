"""Isolated tests for repeating header and footer removal."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from app.ingestion import extract_pdf_blocks

ARIAL = Path(r"C:\Windows\Fonts\arial.ttf")
PAGE_WIDTH = 595
PAGE_HEIGHT = 842


def _font_kwargs() -> dict:
    kwargs: dict = {"fontsize": 11}
    if ARIAL.exists():
        kwargs["fontfile"] = str(ARIAL)
        kwargs["fontname"] = "arial"
    return kwargs


def write_layout_pdf(path: Path, pages: list[list[tuple[str, float, float]]]) -> None:
    """Write one text insert per item: (text, x, y)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open()
    try:
        kwargs = _font_kwargs()
        for items in pages:
            page = document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
            for text, x, y in items:
                page.insert_text((x, y), text, **kwargs)
        document.save(path)
    finally:
        document.close()


def block_texts(path: Path) -> list[str]:
    return [block.text for block in extract_pdf_blocks(path)]


def test_repeated_headers_and_footers_are_removed(tmp_path: Path) -> None:
    path = tmp_path / "with_margins.pdf"
    pages = []
    for number in range(1, 5):
        pages.append(
            [
                ("Laufkopf Intern", 56, 40),
                (f"Inhalt Seite {number} bleibt erhalten.", 56, 160),
                (f"Version 1.2 gueltig ab 01.02.2026 Seite {number} von 4", 56, 810),
            ]
        )
    write_layout_pdf(path, pages)
    blocks = extract_pdf_blocks(path)
    texts = [block.text for block in blocks]
    assert "Laufkopf Intern" not in texts
    assert not any(text.startswith("Version 1.2") for text in texts)
    assert [block.page_number for block in blocks] == [1, 2, 3, 4]
    assert texts == [
        "Inhalt Seite 1 bleibt erhalten.",
        "Inhalt Seite 2 bleibt erhalten.",
        "Inhalt Seite 3 bleibt erhalten.",
        "Inhalt Seite 4 bleibt erhalten.",
    ]


def test_document_without_headers_or_footers_is_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "plain.pdf"
    pages = [[(f"Nur Inhalt {number}.", 56, 160)] for number in range(1, 5)]
    write_layout_pdf(path, pages)
    blocks = extract_pdf_blocks(path)
    assert [block.text for block in blocks] == [
        "Nur Inhalt 1.",
        "Nur Inhalt 2.",
        "Nur Inhalt 3.",
        "Nur Inhalt 4.",
    ]
    assert [block.page_number for block in blocks] == [1, 2, 3, 4]


def test_dynamic_page_numbers_are_normalized_for_matching(tmp_path: Path) -> None:
    path = tmp_path / "pages.pdf"
    pages = []
    for number in range(1, 6):
        pages.append(
            [
                (f"Kapiteltext {number} mit eigenem Inhalt.", 56, 180),
                (f"Seite {number} von 5", 480, 810),
            ]
        )
    write_layout_pdf(path, pages)
    texts = block_texts(path)
    assert texts == [f"Kapiteltext {number} mit eigenem Inhalt." for number in range(1, 6)]
    assert not any(text.startswith("Seite ") for text in texts)


def test_documents_with_fewer_than_three_pages_keep_margin_text(tmp_path: Path) -> None:
    path = tmp_path / "short.pdf"
    pages = []
    for number in range(1, 3):
        pages.append(
            [
                ("Kurzer Laufkopf", 56, 40),
                (f"Kurzer Inhalt {number}.", 56, 160),
                (f"Seite {number} von 2", 480, 810),
            ]
        )
    write_layout_pdf(path, pages)
    texts = block_texts(path)
    assert texts.count("Kurzer Laufkopf") == 2
    assert "Seite 1 von 2" in texts
    assert "Seite 2 von 2" in texts
    assert "Kurzer Inhalt 1." in texts
    assert "Kurzer Inhalt 2." in texts


def test_repeated_body_text_is_not_removed(tmp_path: Path) -> None:
    path = tmp_path / "body_repeat.pdf"
    pages = []
    for number in range(1, 5):
        pages.append(
            [
                ("Laufkopf Intern", 56, 40),
                ("Weiterfuehrende Informationen:", 56, 220),
                (f"Einzigartiger Absatz {number}.", 56, 260),
            ]
        )
    write_layout_pdf(path, pages)
    texts = block_texts(path)
    assert "Laufkopf Intern" not in texts
    assert texts.count("Weiterfuehrende Informationen:") == 4
    assert "Einzigartiger Absatz 1." in texts


def test_unique_margin_content_is_preserved(tmp_path: Path) -> None:
    path = tmp_path / "unique_margin.pdf"
    pages = []
    for number in range(1, 5):
        items = [
            ("Laufkopf Intern", 56, 40),
            (f"Fliesstext {number}.", 56, 180),
        ]
        if number == 2:
            items.append(("Fussnote nur auf dieser Seite.", 56, 810))
        pages.append(items)
    write_layout_pdf(path, pages)
    blocks = extract_pdf_blocks(path)
    texts = [block.text for block in blocks]
    assert "Laufkopf Intern" not in texts
    footnote = [block for block in blocks if block.text == "Fussnote nur auf dieser Seite."]
    assert len(footnote) == 1
    assert footnote[0].page_number == 2


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Repeating table headers inside the 10% header band are indistinguishable "
        "from running headers under position, repetition, and exact-match rules."
    ),
)
def test_repeating_table_headers_at_page_margin_are_kept(tmp_path: Path) -> None:
    """Repeating table headers in the header band are a known false-positive risk.

    The detector only sees stable repeated margin blocks. The assertion stays
    strict so a later safeguard can make this pass without relaxing the case.
    """
    path = tmp_path / "table_header.pdf"
    pages = []
    for number in range(1, 5):
        pages.append(
            [
                ("Spalte A    Spalte B    Spalte C", 56, 40),
                (f"Wert {number}a    Wert {number}b    Wert {number}c", 56, 70),
                (f"Tabellenzeile {number} bleibt Inhalt.", 56, 180),
            ]
        )
    write_layout_pdf(path, pages)
    texts = block_texts(path)
    assert texts.count("Spalte A    Spalte B    Spalte C") == 4
    assert "Wert 1a    Wert 1b    Wert 1c" in texts
    assert "Tabellenzeile 4 bleibt Inhalt." in texts


def test_mixed_margin_and_body_block_is_kept(tmp_path: Path) -> None:
    path = tmp_path / "mixed.pdf"
    document = pymupdf.open()
    kwargs = _font_kwargs()
    try:
        for number in range(1, 5):
            page = document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
            page.insert_text((56, 40), "Laufkopf Intern", **kwargs)
            # One text box starts in the header band and continues into the body.
            page.insert_textbox(
                pymupdf.Rect(56, 50, 540, 220),
                f"Gemischter Block {number}\nDieser Absatz gehoert zum Inhalt.",
                **kwargs,
            )
        document.save(path)
    finally:
        document.close()

    blocks = extract_pdf_blocks(path)
    texts = [block.text for block in blocks]
    assert "Laufkopf Intern" not in texts
    assert any("Gemischter Block 1" in text and "Inhalt" in text for text in texts)
    assert any("Gemischter Block 4" in text for text in texts)
    assert {block.page_number for block in blocks} == {1, 2, 3, 4}


def test_page_references_stay_with_remaining_blocks(tmp_path: Path) -> None:
    path = tmp_path / "pages_kept.pdf"
    pages = []
    for number in range(1, 5):
        pages.append(
            [
                ("Laufkopf Intern", 56, 40),
                (f"Seiteninhalt {number}.", 56, 200),
                (f"Seite {number} von 4", 480, 810),
            ]
        )
    write_layout_pdf(path, pages)
    blocks = extract_pdf_blocks(path)
    assert [(block.page_number, block.text) for block in blocks] == [
        (1, "Seiteninhalt 1."),
        (2, "Seiteninhalt 2."),
        (3, "Seiteninhalt 3."),
        (4, "Seiteninhalt 4."),
    ]
