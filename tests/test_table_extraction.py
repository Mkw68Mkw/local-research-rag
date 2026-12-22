"""Checks for the native table-extraction diagnostic that do not open PDFs."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "evaluate_table_extraction.py"
spec = importlib.util.spec_from_file_location("evaluate_table_extraction", MODULE_PATH)
extraction = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules["evaluate_table_extraction"] = extraction
spec.loader.exec_module(extraction)


def test_markdown_keeps_cell_wording_and_line_breaks() -> None:
    cells = [
        ["Alter", "Tage", "Stunden"],
        ["Bis und mit dem Kalenderjahr, in dem das 20. Altersjahr vollendet\nwird sowie den Lernenden", "27", "226.8"],
        ["Vom Beginn des Kalenderjahres an, in dem das 21. Altersjahr\nvollendet wird", "25", "210.0"],
    ]
    markdown = extraction.markdown_from_cells(cells, ["Alter", "Tage", "Stunden"], False)
    assert markdown.startswith("| Alter | Tage | Stunden |\n| --- | --- | --- |\n")
    assert "sowie den Lernenden" in markdown
    assert "226.8" in markdown
    assert "210.0" in markdown
    assert "vollendet<br>wird sowie den Lernenden" in markdown


def test_external_header_does_not_drop_the_first_extracted_row() -> None:
    cells = [
        ["Alter", "Tage", "Stunden"],
        ["Bis und mit dem Kalenderjahr, in dem das 20. Altersjahr vollendet\nwird sowie den Lernenden", "27", "226.8"],
    ]
    markdown = extraction.markdown_from_cells(
        cells,
        ["100 % folgender Ferienanspruch zu (§ 79 Abs. 1 VVO):", "", ""],
        True,
    )
    assert markdown.splitlines()[0] == "| 100 % folgender Ferienanspruch zu (§ 79 Abs. 1 VVO): |  |  |"
    assert "| Alter | Tage | Stunden |" in markdown
    assert "226.8" in markdown


def test_cross_page_candidates_keep_continuations_unmerged() -> None:
    document = {
        "document": "hr",
        "pages": [
            {
                "page": 25,
                "height": 841.89,
                "strategies": {
                    "lines": {
                        "tables": [
                            {
                                "bbox": [90.53, 672.25, 523.03, 752.23],
                                "col_count": 3,
                                "header_names": ["caption", "", ""],
                            }
                        ]
                    },
                    "lines_strict": {"tables": []},
                    "text": {"tables": []},
                },
            },
            {
                "page": 26,
                "height": 841.89,
                "strategies": {
                    "lines": {
                        "tables": [
                            {
                                "bbox": [90.5, 127.85, 523.06, 187.31],
                                "col_count": 3,
                                "header_names": ["Vom Beginn des Kalenderjahres an, in dem das 50. Altersjahr\nvollendet wird", "27", "226.8"],
                            }
                        ]
                    },
                    "lines_strict": {"tables": []},
                    "text": {"tables": []},
                },
            },
        ],
    }
    pages = {page["page"]: page for page in document["pages"]}
    assert extraction._looks_like_body_text(
        {
            "col_count": 3,
            "cells": [
                ["Für die Mitarbeitenden der ZHAW gilt sinngemäss der Verhaltenskodex des Kantons Zürich", None, ""],
                ["(vom Regierungsrat am 13. Dezember 2017 verabschiedet und auf den 1. Januar 2018 in Kraft", None, None],
            ],
        }
    )
    found = extraction._cross_page_candidates(document, pages)
    assert found == [
        {
            "document": "hr",
            "strategy": "lines",
            "pages": [25, 26],
            "cols": 3,
            "left_header": ["caption", "", ""],
            "right_header": [
                "Vom Beginn des Kalenderjahres an, in dem das 50. Altersjahr\nvollendet wird",
                "27",
                "226.8",
            ],
            "repeated_header": False,
            "merged": False,
        }
    ]
