"""Heading detection, document titles, and content preservation."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from app.ingestion import (
    _drop_repeated_margin_blocks,
    _is_mixed_margin_block,
    _LayoutBlock,
    _margin_metadata,
    _parse_text_block,
    _replace_tables,
    choose_document_title,
    document_title,
    extract_pdf_blocks,
    normalize_whitespace,
)

SYNTHETIC = Path(__file__).resolve().parent / "datasets" / "synthetic_testhandbuch.pdf"
HR = Path(__file__).resolve().parents[1] / "data" / "pdfs" / "Z_RL_Handbuch_Human_Resources.pdf"


def _insert(page: pymupdf.Page, text: str, y: float, *, bold: bool = False, size: float = 11) -> None:
    page.insert_text(
        (72, y),
        text,
        fontsize=size,
        fontname="hebo" if bold else "helv",
    )


def _save(path: Path, builder) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open()
    try:
        builder(document)
        document.save(path)
    finally:
        document.close()
    return path


def _joined(blocks) -> str:
    return normalize_whitespace("\n".join(block.text for block in blocks))


def _kept_texts_before_headings(path: Path) -> list[str]:
    document = pymupdf.open(path)
    try:
        layout_blocks: list[_LayoutBlock] = []
        for page_number, page in enumerate(document, start=1):
            page_width = float(page.rect.width)
            page_height = float(page.rect.height)
            data = page.get_text("dict") or {}
            for block in data.get("blocks") or []:
                parsed = _parse_text_block(block)
                if parsed is None:
                    continue
                text, bold, size, line_count = parsed
                bbox = block.get("bbox") or (0.0, 0.0, 0.0, 0.0)
                layout_blocks.append(
                    _LayoutBlock(
                        page_number=page_number,
                        text=text,
                        bold=bold,
                        size=size,
                        x0=float(bbox[0]),
                        y0=float(bbox[1]),
                        x1=float(bbox[2]),
                        y1=float(bbox[3]),
                        page_width=page_width,
                        page_height=page_height,
                        mixed_margin=_is_mixed_margin_block(block, page_height),
                        line_count=line_count,
                    )
                )
        metadata = _margin_metadata(document, layout_blocks)
        kept = _drop_repeated_margin_blocks(
            layout_blocks, int(document.page_count), path.name, metadata
        )
        kept = _replace_tables(document, kept)
        return [block.text for block in kept]
    finally:
        document.close()


def test_outline_matches_same_size_headings_and_keeps_levels(tmp_path: Path) -> None:
    def build(document: pymupdf.Document) -> None:
        page = document.new_page()
        _insert(page, "Handbook Title", 80, bold=True, size=11)
        _insert(page, "1. First Chapter", 140, bold=True, size=11)
        _insert(page, "Body text under the first chapter.", 170)
        _insert(page, "1.1 Details", 220, bold=True, size=11)
        _insert(page, "More body text.", 250)
        document.set_toc(
            [
                [1, "Handbook Title", 1],
                [2, "1. First Chapter", 1],
                [3, "1.1 Details", 1],
            ]
        )

    path = _save(tmp_path / "outline.pdf", build)
    blocks = extract_pdf_blocks(path)
    headings = [(block.text, block.heading_level) for block in blocks if block.is_heading]
    assert headings == [
        ("Handbook Title", 1),
        ("1. First Chapter", 2),
        ("1.1 Details", 3),
    ]


def test_outline_requires_text_match_and_uses_position_only_to_disambiguate(tmp_path: Path) -> None:
    path = tmp_path / "disambiguate.pdf"
    document = pymupdf.open()
    page = document.new_page()
    _insert(page, "Repeated Heading", 80, bold=True)
    _insert(page, "Unrelated body.", 120)
    _insert(page, "Repeated Heading", 400, bold=True)
    _insert(page, "Later body.", 430)
    document.set_toc([[1, "Repeated Heading", 1]])
    toc = document.get_toc(simple=False)
    toc[0][3]["to"] = pymupdf.Point(72, 390)
    document.set_toc(toc)
    document.save(path)
    document.close()

    blocks = extract_pdf_blocks(path)
    matched = [block for block in blocks if block.is_heading and block.text == "Repeated Heading"]
    assert len(matched) == 1
    assert matched[0].page_number == 1
    later = [block for block in blocks if block.text == "Repeated Heading"]
    assert later[1].is_heading
    assert not later[0].is_heading

    missing = tmp_path / "missing.pdf"
    document = pymupdf.open()
    page = document.new_page()
    _insert(page, "Visible body only.", 120)
    document.set_toc([[1, "Missing Heading", 1]])
    document.save(missing)
    document.close()
    missing_blocks = extract_pdf_blocks(missing)
    assert not any(block.is_heading for block in missing_blocks)
    assert any(block.text == "Visible body only." for block in missing_blocks)


def test_split_number_and_title_blocks_are_merged_for_outline(tmp_path: Path) -> None:
    path = tmp_path / "split.pdf"
    document = pymupdf.open()
    page = document.new_page()
    _insert(page, "2.2", 100, bold=True)
    _insert(page, "Split Heading Title", 118, bold=True)
    _insert(page, "Paragraph after the split heading.", 160)
    document.set_toc([[1, "2.2 Split Heading Title", 1]])
    document.save(path)
    document.close()

    blocks = extract_pdf_blocks(path)
    headings = [block.text for block in blocks if block.is_heading]
    assert headings == ["2.2 Split Heading Title"]
    assert "Paragraph after the split heading." in _joined(blocks)


def test_multiline_heading_in_one_block_matches_outline(tmp_path: Path) -> None:
    path = tmp_path / "multiline.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_textbox(
        pymupdf.Rect(72, 80, 220, 150),
        "2.2 Long heading that wraps onto a second line",
        fontsize=11,
        fontname="hebo",
    )
    _insert(page, "Body after the wrapped heading.", 180)
    document.set_toc([[1, "2.2 Long heading that wraps onto a second line", 1]])
    document.save(path)
    document.close()

    blocks = extract_pdf_blocks(path)
    headings = [block for block in blocks if block.is_heading]
    assert len(headings) == 1
    assert headings[0].text == "2.2 Long heading that wraps onto a second line"


def test_toc_lines_are_not_headings_for_size_or_numbering(tmp_path: Path) -> None:
    path = tmp_path / "toc.pdf"
    document = pymupdf.open()
    page = document.new_page()
    _insert(page, "Document Title", 70, bold=True, size=16)
    _insert(page, "Inhaltsverzeichnis", 110, bold=True, size=13)
    _insert(page, "1. First Chapter 3", 140, bold=True, size=12)
    _insert(page, "1.1 Details ........ 3", 160, bold=True, size=11)
    page2 = document.new_page()
    _insert(page2, "1. First Chapter", 80, bold=True, size=16)
    _insert(page2, "Chapter body.", 110)
    document.save(path)
    document.close()

    blocks = extract_pdf_blocks(path)
    headings = [block.text for block in blocks if block.is_heading]
    assert "Document Title" in headings
    assert "1. First Chapter" in headings
    assert "Inhaltsverzeichnis" not in headings
    assert "1. First Chapter 3" not in headings
    assert "1.1 Details ........ 3" not in headings


def test_numbered_lists_table_values_and_numbered_body_are_not_headings(tmp_path: Path) -> None:
    path = tmp_path / "nontoc.pdf"
    document = pymupdf.open()
    page = document.new_page()
    _insert(page, "1. Real Heading", 80, bold=True, size=14)
    _insert(page, "1. Prepare the documents and send them today.", 120, bold=True, size=11)
    _insert(page, "1. Jahr 48 600", 150, bold=True, size=11)
    _insert(page, "See section 1.2 for the numbered body reference.", 180, size=11)
    _insert(page, "Table header", 220, bold=True, size=9)
    document.save(path)
    document.close()

    blocks = extract_pdf_blocks(path)
    headings = [block.text for block in blocks if block.is_heading]
    assert headings == ["1. Real Heading"]
    texts = [block.text for block in blocks]
    assert "1. Prepare the documents and send them today." in texts
    assert "1. Jahr 48 600" in texts
    assert "See section 1.2 for the numbered body reference." in texts
    assert "Table header" in texts


def test_heuristic_levels_shift_when_unnumbered_title_is_present(tmp_path: Path) -> None:
    path = tmp_path / "levels.pdf"
    document = pymupdf.open()
    page = document.new_page()
    _insert(page, "Document Title", 70, bold=True, size=16)
    _insert(page, "1. Chapter", 120, bold=True, size=14)
    _insert(page, "1.1 Section", 160, bold=True, size=12)
    _insert(page, "Body.", 190)
    document.save(path)
    document.close()

    blocks = extract_pdf_blocks(path)
    headings = [(block.text, block.heading_level) for block in blocks if block.is_heading]
    assert headings == [
        ("Document Title", 1),
        ("1. Chapter", 2),
        ("1.1 Section", 3),
    ]


def test_metadata_title_precedes_visual_title_and_filename(tmp_path: Path) -> None:
    path = tmp_path / "meta.pdf"
    document = pymupdf.open()
    page = document.new_page()
    _insert(page, "Visual Title", 80, bold=True, size=16)
    _insert(page, "Body.", 120)
    document.set_metadata({"title": "Metadata Title"})
    document.save(path)
    document.close()

    blocks = extract_pdf_blocks(path)
    assert document_title(blocks) == "Visual Title"
    assert choose_document_title(path, blocks) == "Metadata Title"


def test_filename_title_is_ignored_in_metadata(tmp_path: Path) -> None:
    path = tmp_path / "plain_name.pdf"
    document = pymupdf.open()
    page = document.new_page()
    _insert(page, "No heading here, just a sentence.", 80)
    document.set_metadata({"title": "plain_name.pdf"})
    document.save(path)
    document.close()

    blocks = extract_pdf_blocks(path)
    assert choose_document_title(path, blocks) == "plain_name"


def test_content_preservation_on_reference_handbooks() -> None:
    for path in (SYNTHETIC, HR):
        before = _kept_texts_before_headings(path)
        after = [block.text for block in extract_pdf_blocks(path)]
        assert normalize_whitespace("\n".join(before)) == normalize_whitespace("\n".join(after))
        assert before == after
