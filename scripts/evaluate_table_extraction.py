"""Evaluate native PyMuPDF table detection on the two reference handbooks.

Calls page.find_tables() with the installed PyMuPDF version. Does not change
ingestion, merge tables across pages, or apply document-specific rules.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "evaluations" / "table_extraction"
DOCUMENTS = {
    "synthetic": ROOT / "tests" / "datasets" / "synthetic_testhandbuch.pdf",
    "hr": ROOT / "data" / "pdfs" / "Z_RL_Handbuch_Human_Resources.pdf",
}
STRATEGIES = ("lines", "lines_strict", "text")
LINE_STRATEGIES = ("lines", "lines_strict")
HR_VACATION_PAGES = (25, 26)
VACATION_MARKERS = (
    "sowie den Lernenden",
    "20. Altersjahr",
    "21. Altersjahr",
    "50. Altersjahr",
    "60. Altersjahr",
    "226.8",
    "210.0",
    "268.8",
)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    args = _parse_args()
    output_dir = Path(args.output_dir) if args.output_dir else _default_output_dir()
    json_path = output_dir / "evaluation.json"
    markdown_path = output_dir / "evaluation.md"
    if json_path.exists() or markdown_path.exists():
        print(f"error: refusing to overwrite existing evaluation: {output_dir}", flush=True)
        return 1

    started_at = datetime.now(timezone.utc)
    run_started = time.perf_counter()
    documents = []
    try:
        for name, path in DOCUMENTS.items():
            if not path.is_file():
                raise FileNotFoundError(f"PDF not found: {path}")
            print(f"evaluating {name}: {path}", flush=True)
            documents.append(_evaluate_document(name, path))
    except (OSError, RuntimeError) as exc:
        print(f"error: {exc}", flush=True)
        return 1

    payload = {
        "configuration": {
            "started_at": started_at.isoformat(),
            "pymupdf_version": pymupdf.__version__,
            "layout_package_available": pymupdf._get_layout is not None,
            "strategies": list(STRATEGIES),
            "use_layout": False,
            "cross_page_merging": False,
            "documents": {name: str(path) for name, path in DOCUMENTS.items()},
            "total_seconds": round(time.perf_counter() - run_started, 4),
        },
        "documents": documents,
        "investigation": _investigate(documents),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(_render_markdown(payload), encoding="utf-8")
    print(f"json={json_path}", flush=True)
    print(f"markdown={markdown_path}", flush=True)
    return 0


def markdown_from_cells(cells: list[list[str | None]], header_names: list[str | None], header_external: bool) -> str:
    """Render extracted cells as Markdown without changing cell wording."""
    if not cells and not header_names:
        return ""
    width = max([len(header_names), *(len(row) for row in cells)], default=0)
    if width == 0:
        return ""

    def render_row(row: list[str | None]) -> str:
        padded = list(row) + [None] * (width - len(row))
        return "| " + " | ".join(_markdown_cell(cell) for cell in padded) + " |"

    if header_external and any((name or "").strip() for name in header_names):
        header = list(header_names) + [""] * (width - len(header_names))
        body = cells
    elif cells:
        header = list(cells[0]) + [None] * (width - len(cells[0]))
        body = cells[1:]
    else:
        header = list(header_names)
        body = []
    lines = [render_row(header), "| " + " | ".join("---" for _ in range(width)) + " |"]
    lines.extend(render_row(row) for row in body)
    return "\n".join(lines) + "\n"


def _evaluate_document(name: str, path: Path) -> dict:
    document = pymupdf.open(path)
    pages = []
    try:
        for page in document:
            page_record = {
                "page": page.number + 1,
                "width": round(page.rect.width, 2),
                "height": round(page.rect.height, 2),
                "drawing_count": len(page.get_drawings()),
                "strategies": {},
            }
            for strategy in STRATEGIES:
                page_record["strategies"][strategy] = _evaluate_page(name, page, strategy)
            pages.append(page_record)
            counts = ", ".join(
                f"{strategy}={len(page_record['strategies'][strategy]['tables'])}"
                for strategy in STRATEGIES
            )
            print(f"  page {page.number + 1}: {counts}", flush=True)
    finally:
        document.close()
    return {"document": name, "path": str(path), "page_count": len(pages), "pages": pages}


def _evaluate_page(document: str, page: pymupdf.Page, strategy: str) -> dict:
    started = time.perf_counter()
    finder = page.find_tables(strategy=strategy, use_layout=False)
    tables = []
    if finder is None:
        return {
            "strategy": strategy,
            "error": "find_tables returned no result",
            "tables": [],
            "seconds": round(time.perf_counter() - started, 4),
        }
    for index, table in enumerate(finder.tables, start=1):
        tables.append(_table_record(document, page, table, strategy, index))
    return {
        "strategy": strategy,
        "error": None,
        "tables": tables,
        "seconds": round(time.perf_counter() - started, 4),
    }


def _table_record(document: str, page: pymupdf.Page, table, strategy: str, index: int) -> dict:
    started = time.perf_counter()
    cells = table.extract()
    header = table.header
    header_names = list(header.names) if header is not None else []
    header_external = bool(header.external) if header is not None else False
    markdown = markdown_from_cells(cells, header_names, header_external)
    library_markdown = table.to_markdown(clean=False, fill_empty=False)
    bbox = [round(float(value), 2) for value in table.bbox]
    page_area = float(page.rect.width * page.rect.height)
    table_area = max(0.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
    return {
        "document": document,
        "table_index": index,
        "page": page.number + 1,
        "strategy": strategy,
        "bbox": bbox,
        "row_count": table.row_count,
        "col_count": table.col_count,
        "header_names": header_names,
        "header_external": header_external,
        "cells": cells,
        "markdown": markdown,
        "library_markdown": library_markdown,
        "none_cells": sum(1 for row in cells for cell in row if cell is None),
        "empty_cells": sum(1 for row in cells for cell in row if cell == ""),
        "multiline_cells": sum(1 for row in cells for cell in row if cell and "\n" in cell),
        "hyphenated_cells": sum(1 for row in cells for cell in row if cell and "-\n" in cell),
        "drawings_in_bbox": _drawings_in_bbox(page, bbox),
        "page_area_ratio": round(table_area / page_area, 4) if page_area else None,
        "near_page_top": bbox[1] <= page.rect.height * 0.20,
        "near_page_bottom": bbox[3] >= page.rect.height * 0.80,
        "seconds": round(time.perf_counter() - started, 4),
    }


def _drawings_in_bbox(page: pymupdf.Page, bbox: list[float]) -> int:
    rect = pymupdf.Rect(bbox)
    count = 0
    for drawing in page.get_drawings():
        drawing_rect = pymupdf.Rect(drawing["rect"])
        # Ruling lines often have zero width or height, which Rect.intersects misses.
        if drawing_rect.width == 0:
            drawing_rect.x0 -= 0.5
            drawing_rect.x1 += 0.5
        if drawing_rect.height == 0:
            drawing_rect.y0 -= 0.5
            drawing_rect.y1 += 0.5
        if drawing_rect.intersects(rect):
            count += 1
    return count


def _markdown_cell(cell: str | None) -> str:
    if cell is None:
        return ""
    return cell.replace("|", "\\|").replace("\n", "<br>")


def _investigate(documents: list[dict]) -> dict:
    findings = {
        "strategy_counts": {},
        "bordered_tables": [],
        "text_strategy_tables": [],
        "pages_with_only_text_tables": [],
        "multiline_cells": [],
        "hyphenated_cells": [],
        "merged_or_missing_cells": [],
        "repeated_headers": [],
        "cross_page_candidates": [],
        "likely_false_positives": [],
        "duplicated_cell_text": [],
        "hr_vacation_table": [],
    }
    for document in documents:
        pages = {page["page"]: page for page in document["pages"]}
        findings["strategy_counts"][document["document"]] = _strategy_counts(document)
        for page in document["pages"]:
            line_tables = sum(len(page["strategies"][strategy]["tables"]) for strategy in LINE_STRATEGIES)
            text_tables = page["strategies"]["text"]["tables"]
            if text_tables and line_tables == 0:
                findings["pages_with_only_text_tables"].append(
                    {"document": document["document"], "page": page["page"], "text_tables": len(text_tables)}
                )
            for strategy, result in page["strategies"].items():
                for table in result["tables"]:
                    label = _label(document["document"], table)
                    if strategy in LINE_STRATEGIES:
                        findings["bordered_tables"].append(
                            {**label, "drawings_in_bbox": table["drawings_in_bbox"]}
                        )
                    if strategy == "text":
                        findings["text_strategy_tables"].append(label)
                        if (table["page_area_ratio"] or 0) >= 0.5:
                            findings["likely_false_positives"].append(
                                {**label, "reason": "text strategy covered at least half the page"}
                            )
                    if strategy in LINE_STRATEGIES and _looks_like_body_text(table):
                        findings["likely_false_positives"].append(
                            {**label, "reason": "line strategy extracted body text as a sparse grid"}
                        )
                    if table["multiline_cells"]:
                        findings["multiline_cells"].append({**label, "count": table["multiline_cells"]})
                    if table["hyphenated_cells"]:
                        findings["hyphenated_cells"].append({**label, "count": table["hyphenated_cells"]})
                    if table["none_cells"]:
                        findings["merged_or_missing_cells"].append({**label, "none_cells": table["none_cells"]})
                    duplicates = _duplicate_cells(table["cells"])
                    if duplicates:
                        findings["duplicated_cell_text"].append({**label, "values": duplicates})
        findings["repeated_headers"].extend(_repeated_headers(document, pages))
        findings["cross_page_candidates"].extend(_cross_page_candidates(document, pages))
        if document["document"] == "hr":
            findings["hr_vacation_table"] = _vacation_findings(document, pages)
    return findings


def _strategy_counts(document: dict) -> dict:
    counts = {}
    for strategy in STRATEGIES:
        tables = [
            table
            for page in document["pages"]
            for table in page["strategies"][strategy]["tables"]
        ]
        counts[strategy] = {
            "tables": len(tables),
            "pages_with_tables": sum(1 for page in document["pages"] if page["strategies"][strategy]["tables"]),
            "detection_seconds": round(
                sum(page["strategies"][strategy]["seconds"] for page in document["pages"]),
                4,
            ),
        }
    return counts


def _looks_like_body_text(table: dict) -> bool:
    rows = table["cells"]
    if not rows or table["col_count"] < 2:
        return False
    first_column = [row[0] for row in rows if row and row[0]]
    extra_cells = [cell for row in rows for cell in row[1:]]
    if not first_column or not extra_cells:
        return False
    extra_empty = sum(1 for cell in extra_cells if not cell) / len(extra_cells)
    average_first = sum(len(cell) for cell in first_column) / len(first_column)
    return extra_empty >= 0.8 and average_first >= 40


def _label(document: str, table: dict) -> dict:
    return {
        "document": document,
        "page": table["page"],
        "strategy": table["strategy"],
        "table_index": table["table_index"],
        "rows": table["row_count"],
        "cols": table["col_count"],
    }


def _duplicate_cells(cells: list[list[str | None]]) -> list[str]:
    duplicates = []
    for row in cells:
        seen: dict[str, int] = {}
        for cell in row:
            if not cell:
                continue
            seen[cell] = seen.get(cell, 0) + 1
        duplicates.extend(value for value, count in seen.items() if count > 1)
    return duplicates


def _repeated_headers(document: dict, pages: dict[int, dict]) -> list[dict]:
    found = []
    for strategy in STRATEGIES:
        previous = None
        for page_number in sorted(pages):
            tables = pages[page_number]["strategies"][strategy]["tables"]
            current = tables[0]["header_names"] if tables else None
            if previous and current and previous == current and any(current):
                found.append(
                    {
                        "document": document["document"],
                        "strategy": strategy,
                        "pages": [page_number - 1, page_number],
                        "header_names": current,
                    }
                )
            previous = current
    return found


def _cross_page_candidates(document: dict, pages: dict[int, dict]) -> list[dict]:
    found = []
    for strategy in STRATEGIES:
        for page_number in sorted(pages):
            nxt = pages.get(page_number + 1)
            if nxt is None:
                continue
            page_height = pages[page_number]["height"]
            next_height = nxt["height"]
            ending = [
                table
                for table in pages[page_number]["strategies"][strategy]["tables"]
                if table["bbox"][3] >= page_height * 0.50
            ]
            starting = [
                table
                for table in nxt["strategies"][strategy]["tables"]
                if table["bbox"][1] <= next_height * 0.30
            ]
            for left in ending:
                for right in starting:
                    if left["col_count"] != right["col_count"]:
                        continue
                    found.append(
                        {
                            "document": document["document"],
                            "strategy": strategy,
                            "pages": [page_number, page_number + 1],
                            "cols": left["col_count"],
                            "left_header": left["header_names"],
                            "right_header": right["header_names"],
                            "repeated_header": left["header_names"] == right["header_names"],
                            "merged": False,
                        }
                    )
    return found


def _vacation_findings(document: dict, pages: dict[int, dict]) -> list[dict]:
    findings = []
    for strategy in STRATEGIES:
        tables = []
        cell_texts = []
        for page_number in HR_VACATION_PAGES:
            page = pages.get(page_number)
            if page is None:
                continue
            for table in page["strategies"][strategy]["tables"]:
                tables.append(
                    {
                        "page": page_number,
                        "rows": table["row_count"],
                        "cols": table["col_count"],
                        "header_names": table["header_names"],
                        "header_external": table["header_external"],
                        "bbox": table["bbox"],
                        "cells": table["cells"],
                        "markdown": table["markdown"],
                    }
                )
                cell_texts.extend(cell or "" for row in table["cells"] for cell in row)
                cell_texts.extend(name or "" for name in table["header_names"])
        findings.append(
            {
                "document": document["document"],
                "strategy": strategy,
                "pages": list(HR_VACATION_PAGES),
                "tables": tables,
                "markers_found": {
                    marker: any(marker in (text or "").replace("\n", "") for text in cell_texts)
                    for marker in VACATION_MARKERS
                },
                "markers_after_joining_cells": {
                    marker: marker in "".join(text.replace("\n", "") for text in cell_texts)
                    for marker in VACATION_MARKERS
                },
                "cross_page_merged": False,
            }
        )
    return findings


def _render_markdown(payload: dict) -> str:
    config = payload["configuration"]
    investigation = payload["investigation"]
    lines = [
        "# Native PyMuPDF table extraction",
        "",
        "Diagnostic only. Ingestion, schema, and the index are unchanged.",
        "",
        f"- started_at: {config['started_at']}",
        f"- pymupdf_version: {config['pymupdf_version']}",
        f"- layout_package_available: {config['layout_package_available']}",
        f"- strategies: {', '.join(config['strategies'])}",
        f"- use_layout: {config['use_layout']}",
        f"- cross_page_merging: {config['cross_page_merging']}",
        f"- total_seconds: {config['total_seconds']}",
        "",
        "## Investigation",
        "",
    ]
    lines.extend(_render_findings(payload))
    lines.extend(["", "### Counts", ""])
    lines.append(f"- bordered or line-detected tables: {len(investigation['bordered_tables'])}")
    lines.append(f"- text-strategy tables: {len(investigation['text_strategy_tables'])}")
    lines.append(f"- pages with only text-strategy tables: {len(investigation['pages_with_only_text_tables'])}")
    lines.append(f"- tables with multiline cells: {len(investigation['multiline_cells'])}")
    lines.append(f"- tables with hyphenated line breaks: {len(investigation['hyphenated_cells'])}")
    lines.append(f"- tables with missing cell geometry: {len(investigation['merged_or_missing_cells'])}")
    lines.append(f"- repeated headers on consecutive pages: {len(investigation['repeated_headers'])}")
    lines.append(f"- cross-page candidates, not merged: {len(investigation['cross_page_candidates'])}")
    lines.append(f"- likely false positives: {len(investigation['likely_false_positives'])}")
    lines.append(f"- tables with repeated values in the same row: {len(investigation['duplicated_cell_text'])}")
    lines.extend(["", "### HR vacation table, pages 25–26", ""])
    for item in investigation["hr_vacation_table"]:
        found = ", ".join(
            f"{marker}={'yes' if present else 'no'}" for marker, present in item["markers_found"].items()
        )
        joined = ", ".join(
            f"{marker}={'yes' if present else 'no'}"
            for marker, present in item["markers_after_joining_cells"].items()
        )
        lines.append(f"- {item['strategy']}: tables={len(item['tables'])}; markers inside individual cells: {found}")
        lines.append(f"  - markers after joining neighbouring cells: {joined}")
        for table in item["tables"]:
            lines.append(
                f"  - page {table['page']}: {table['rows']}x{table['cols']} "
                f"header={table['header_names']!r} bbox={table['bbox']}"
            )
            lines.append("")
            lines.append(table["markdown"])
    lines.append("")
    for document in payload["documents"]:
        lines.extend([f"## {document['document']}", ""])
        for page in document["pages"]:
            for strategy in STRATEGIES:
                result = page["strategies"][strategy]
                if not result["tables"] and not result["error"]:
                    continue
                lines.extend(
                    [
                        f"### Page {page['page']} / {strategy}",
                        "",
                        f"- detection_seconds: {result['seconds']}",
                        "",
                    ]
                )
                if result["error"]:
                    lines.extend([f"error: {result['error']}", ""])
                for table in result["tables"]:
                    lines.extend(
                        [
                            f"#### Table {table['table_index']}",
                            "",
                            f"- document: {table['document']}",
                            f"- bbox: {table['bbox']}",
                            f"- rows: {table['row_count']}",
                            f"- cols: {table['col_count']}",
                            f"- header_names: {table['header_names']}",
                            f"- header_external: {table['header_external']}",
                            f"- extraction_seconds: {table['seconds']}",
                            f"- multiline_cells: {table['multiline_cells']}",
                            f"- hyphenated_cells: {table['hyphenated_cells']}",
                            f"- none_cells: {table['none_cells']}",
                            f"- drawings_in_bbox: {table['drawings_in_bbox']}",
                            "",
                            "Extracted cells:",
                            "",
                            "```",
                            json.dumps(table["cells"], ensure_ascii=False, indent=2),
                            "```",
                            "",
                            "Markdown:",
                            "",
                            table["markdown"],
                        ]
                    )
    return "\n".join(lines)


def _render_findings(payload: dict) -> list[str]:
    investigation = payload["investigation"]
    lines = ["### Strategy comparison", ""]
    for document, counts in investigation["strategy_counts"].items():
        for strategy, item in counts.items():
            lines.append(
                f"- {document} / {strategy}: tables={item['tables']}, "
                f"pages={item['pages_with_tables']}, detection_seconds={item['detection_seconds']}"
            )
    only_text = investigation["pages_with_only_text_tables"]
    lines.extend(
        [
            "",
            "### Bordered and borderless tables",
            "",
            "Line-based detection is the native path for ruled tables. "
            "Text-based detection also reports a table on pages where line detection finds none.",
            f"Pages with only text-strategy tables: {len(only_text)}.",
            "",
            "### Cross-page candidates",
            "",
            "Tables are recorded per page and are not merged.",
        ]
    )
    line_candidates = [
        item for item in investigation["cross_page_candidates"] if item["strategy"] in LINE_STRATEGIES
    ]
    if not line_candidates:
        lines.append("No line-strategy cross-page candidates were found.")
    for item in line_candidates:
        kind = "repeated header" if item["repeated_header"] else "continuation without repeated header"
        lines.append(
            f"- {item['document']} / {item['strategy']} pages {item['pages'][0]}–{item['pages'][1]}: "
            f"{item['cols']} columns, {kind}"
        )
    lines.extend(["", "### Likely false positives", ""])
    unique_reasons = {}
    for item in investigation["likely_false_positives"]:
        unique_reasons.setdefault(item["reason"], 0)
        unique_reasons[item["reason"]] += 1
    for reason, count in unique_reasons.items():
        lines.append(f"- {reason}: {count}")
    return lines


def _default_output_dir() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return OUTPUT_ROOT / stamp


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate native PyMuPDF table extraction.")
    parser.add_argument("--output-dir", default="", help="Directory for evaluation.json and evaluation.md.")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
