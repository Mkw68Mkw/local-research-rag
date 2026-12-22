"""PDF discovery, text extraction, chunking, and index synchronization."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.embeddings import Embedder
from app.vectorstore import ChunkRecord, VectorStore

logger = logging.getLogger(__name__)

# Words and punctuation, including German letters. This is an approximate tokenizer,
# not the Qwen vocabulary: it keeps chunks near the requested token budget without
# downloading a tokenizer model.
TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_SOFT_HYPHEN = "\u00ad"

# Empirical starting values for repeating header and footer blocks.
_HEADER_SEARCH_AREA = 0.10
_FOOTER_SEARCH_AREA = 0.10
_REPETITION_THRESHOLD = 0.70
_POSITION_TOLERANCE = 0.01
_MIN_OCCURRENCES = 3
_PAGE_NUMBER_RES = (
    re.compile(r"(?i)\bseite\s+\d+\s+von\s+\d+\b"),
    re.compile(r"(?i)\bpage\s+\d+\s+of\s+\d+\b"),
    re.compile(r"(?i)\bpagina\s+\d+\s+(?:di|de)\s+\d+\b"),
    re.compile(r"(?i)\b(?:seite|page|pagina)\s+\d+\b"),
    re.compile(r"\b\d+\s*/\s*\d+\b"),
)
_VERSION_RE = re.compile(
    r"(?i)\b(?:version|versión|versione)\s*[:.]?\s*([0-9]+(?:\.[0-9]+)*)"
)
_VALID_FROM_RE = re.compile(
    r"(?i)\b(?:gültig ab|gueltig ab|valid from|valido dal)\s*[:.]?\s*"
    r"(\d{1,2}[./-]\d{1,2}[./-]\d{2,4})"
)
_DOT_LEADER_RE = re.compile(r"\.{3,}|…{2,}|·{3,}")
_TOC_TITLE_RE = re.compile(
    r"(?i)^(inhaltsverzeichnis|inhalt|contents|table of contents)(?:\s*\(.*\))?$"
)
_NUMBERED_HEADING_RE = re.compile(
    r"^(?:(?P<anhang>anhang)\s+(?P<anhang_num>\d+)\s*[:.]?\s+|(?P<num>\d+(?:\.\d+)*)\.?\s+)\S",
    re.IGNORECASE,
)
_HEADING_MAX_CHARS = 200
_HEADING_MAX_LINES = 3


class PdfReadError(Exception):
    """Raised when a PDF cannot be opened or has no usable text."""


@dataclass(frozen=True)
class PageText:
    """Text extracted from a single PDF page. Page numbers are 1-based."""

    page_number: int
    text: str


@dataclass(frozen=True)
class TextChunk:
    """A retrieval chunk that may span pages, with both page bounds retained."""

    index: int
    text: str
    page_start: int
    page_end: int
    document_title: str = ""


@dataclass(frozen=True)
class TextBlock:
    """One PDF text block in reading order.

    `is_heading` is set from the PDF outline or from font and numbering heuristics.
    `font_size` keeps the visual size so the document title can be chosen once.
    `heading_level` is 1-based when `is_heading` is true, otherwise 0.
    """

    page_number: int
    text: str
    is_heading: bool
    font_size: float = 0.0
    heading_level: int = 0
    page_end: int = 0
    is_table: bool = False

    def last_page(self) -> int:
        return self.page_end or self.page_number


@dataclass
class IngestReport:
    """Summary of one ingestion run."""

    indexed: list[str] = field(default_factory=list)
    reindexed: list[str] = field(default_factory=list)
    skipped_unchanged: list[str] = field(default_factory=list)
    skipped_duplicate: list[str] = field(default_factory=list)
    skipped_empty: list[str] = field(default_factory=list)
    skipped_unreadable: list[str] = field(default_factory=list)
    removed_obsolete: list[str] = field(default_factory=list)
    chunks_written: int = 0

    def summary(self) -> str:
        return "\n".join(
            [
                f"Indexed: {len(self.indexed)}",
                f"Reindexed: {len(self.reindexed)}",
                f"Unchanged: {len(self.skipped_unchanged)}",
                f"Duplicates skipped: {len(self.skipped_duplicate)}",
                f"Empty skipped: {len(self.skipped_empty)}",
                f"Unreadable skipped: {len(self.skipped_unreadable)}",
                f"Obsolete removed: {len(self.removed_obsolete)}",
                f"Chunks written: {self.chunks_written}",
            ]
        )


@dataclass(frozen=True)
class _Token:
    page_number: int
    start: int
    end: int


@dataclass(frozen=True)
class _LayoutBlock:
    """One extracted text block with the layout data needed for margin detection."""

    page_number: int
    text: str
    bold: bool
    size: float
    x0: float
    y0: float
    x1: float
    y1: float
    page_width: float
    page_height: float
    mixed_margin: bool
    line_count: int = 1
    page_end: int = 0
    is_table: bool = False


def normalize_whitespace(text: str) -> str:
    """Collapse noisy whitespace while keeping paragraph breaks."""
    text = text.replace("\x00", "")
    text = text.replace("\u00a0", " ").replace(_SOFT_HYPHEN, "")
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    # Rejoin words split by a line-break hyphen, which is common in PDF extraction.
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def count_tokens(text: str) -> int:
    return len(TOKEN_RE.findall(text))


def extract_pdf(path: Path) -> list[PageText]:
    """Extract normalized text page by page. Empty pages are omitted."""
    import pymupdf

    try:
        document = pymupdf.open(path)
    except Exception as exc:
        raise PdfReadError(f"Unreadable PDF '{path.name}': {exc}") from exc

    try:
        if getattr(document, "needs_pass", False) or getattr(document, "is_encrypted", False):
            if not document.authenticate(""):
                raise PdfReadError(f"Encrypted PDF skipped: {path.name}")
        pages: list[PageText] = []
        for page_number, page in enumerate(document, start=1):
            raw = page.get_text("text") or ""
            text = normalize_whitespace(raw)
            if text:
                pages.append(PageText(page_number=page_number, text=text))
        return pages
    except PdfReadError:
        raise
    except Exception as exc:
        raise PdfReadError(f"Unreadable PDF '{path.name}': {exc}") from exc
    finally:
        document.close()


def extract_pdf_blocks(path: Path) -> list[TextBlock]:
    """Read text blocks and mark headings from the outline or local heuristics.

    Repeating header and footer blocks are removed before the body font size and
    heading flags are computed. Page numbers stay attached to the remaining blocks.
    """
    import pymupdf

    try:
        document = pymupdf.open(path)
    except Exception as exc:
        raise PdfReadError(f"Unreadable PDF '{path.name}': {exc}") from exc

    try:
        if getattr(document, "needs_pass", False) or getattr(document, "is_encrypted", False):
            if not document.authenticate(""):
                raise PdfReadError(f"Encrypted PDF skipped: {path.name}")
        layout_blocks: list[_LayoutBlock] = []
        page_count = int(document.page_count)
        toc = document.get_toc(simple=False) or []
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
        kept = _drop_repeated_margin_blocks(layout_blocks, page_count, path.name, metadata)
        kept = _replace_tables(document, kept)
        return _assign_headings(kept, toc)
    except PdfReadError:
        raise
    except Exception as exc:
        raise PdfReadError(f"Unreadable PDF '{path.name}': {exc}") from exc
    finally:
        document.close()


def chunk_pages(pages: list[PageText], chunk_size: int, overlap: int) -> list[TextChunk]:
    """Split pages into overlapping token windows without dropping page bounds.

    A window may cover more than one page. `page_start` and `page_end` record
    that span so later citations stay attached to the source pages.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    page_text = {page.page_number: page.text for page in pages}
    tokens: list[_Token] = []
    for page in pages:
        for match in TOKEN_RE.finditer(page.text):
            tokens.append(_Token(page.page_number, match.start(), match.end()))
    if not tokens:
        return []

    step = chunk_size - overlap
    chunks: list[TextChunk] = []
    start = 0
    index = 0
    while start < len(tokens):
        window = tokens[start : start + chunk_size]
        rendered = _render_window(window, page_text)
        if rendered:
            chunks.append(
                TextChunk(
                    index=index,
                    text=rendered,
                    page_start=window[0].page_number,
                    page_end=window[-1].page_number,
                )
            )
            index += 1
        if start + chunk_size >= len(tokens):
            break
        start += step
    return chunks


def document_title(blocks: list[TextBlock]) -> str:
    """Return the first heading with the largest font size, or an empty string."""
    headings = [block for block in blocks if block.is_heading and block.font_size > 0]
    if not headings:
        return ""
    largest = max(block.font_size for block in headings)
    for block in headings:
        if block.font_size == largest:
            return block.text
    return ""


def chunk_blocks(
    blocks: list[TextBlock],
    max_tokens: int,
    *,
    document_title: str = "",
) -> list[TextChunk]:
    """Chunk by heading and paragraph, using `max_tokens` only as a ceiling.

    Adjacent sections are not merged and do not overlap. A section that exceeds
    the ceiling is split on sentence boundaries. The heading stays with each piece.
    `document_title` is copied onto every chunk and is not written into the text.
    """
    if max_tokens < 1:
        raise ValueError("max_tokens must be at least 1")
    chunks: list[TextChunk] = []
    for section in _group_sections(blocks):
        for text, page_start, page_end in _split_section(section, max_tokens):
            if not text:
                continue
            chunks.append(
                TextChunk(
                    index=len(chunks),
                    text=text,
                    page_start=page_start,
                    page_end=page_end,
                    document_title=document_title,
                )
            )
    return chunks


def embedding_input(title: str, text: str) -> str:
    """Prefix the title once. A chunk that already starts with the title stays unchanged."""
    body = text.strip()
    heading = title.strip()
    if not heading or body.startswith(heading):
        return body
    return f"{heading}\n{body}"


def make_chunk_id(content_hash: str, chunk_index: int, chunk_size: int, overlap: int) -> str:
    """Stable id for one chunk of a document version and chunking configuration."""
    raw = f"{content_hash}:{chunk_size}:{overlap}:{chunk_index}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def discover_pdfs(pdf_dir: Path) -> list[Path]:
    if not pdf_dir.exists():
        logger.warning("PDF directory does not exist: %s", pdf_dir)
        return []
    found = {
        path.resolve()
        for path in pdf_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pdf"
    }
    return sorted(found)


def source_key(path: Path, pdf_dir: Path) -> str:
    return path.resolve().relative_to(pdf_dir.resolve()).as_posix()


def ingest_pdfs(pdf_dir: Path, store: VectorStore, embedder: Embedder) -> IngestReport:
    """Index new and changed PDFs, skip duplicates, and delete obsolete chunks."""
    report = IngestReport()
    pdf_dir = pdf_dir.resolve()
    files = discover_pdfs(pdf_dir)
    indexed = store.list_indexed()
    current_keys = {source_key(path, pdf_dir) for path in files}

    for existing_path in sorted(set(indexed) - current_keys):
        removed = store.delete_source(existing_path)
        logger.info("Removed %s obsolete chunks for missing file %s", removed, existing_path)
        report.removed_obsolete.append(existing_path)

    indexed = store.list_indexed()
    indexed_hashes = set(indexed.values())
    seen_hashes: dict[str, str] = {}

    for path in files:
        key = source_key(path, pdf_dir)
        try:
            digest = file_sha256(path)
        except OSError as exc:
            logger.warning("Unreadable PDF %s: %s", key, exc)
            report.skipped_unreadable.append(key)
            continue

        existing_hash = indexed.get(key)
        if existing_hash == digest:
            seen_hashes[digest] = key
            report.skipped_unchanged.append(key)
            continue

        if digest in seen_hashes or digest in indexed_hashes:
            owner = seen_hashes.get(digest) or next(
                (item for item, item_hash in indexed.items() if item_hash == digest),
                None,
            )
            logger.warning(
                "Skipping duplicate PDF %s; content is already indexed as %s",
                key,
                owner or digest[:12],
            )
            if existing_hash:
                store.delete_source(key)
                indexed_hashes.discard(existing_hash)
                indexed.pop(key, None)
            report.skipped_duplicate.append(key)
            seen_hashes.setdefault(digest, owner or key)
            continue

        try:
            blocks = extract_pdf_blocks(path)
        except PdfReadError as exc:
            logger.warning("%s", exc)
            report.skipped_unreadable.append(key)
            continue

        if not blocks:
            logger.warning("Skipping empty PDF %s", key)
            report.skipped_empty.append(key)
            if existing_hash:
                store.delete_source(key)
                indexed_hashes.discard(existing_hash)
            continue

        title = choose_document_title(path, blocks)
        chunks = chunk_blocks(blocks, store.chunk_size, document_title=title)
        if not chunks:
            logger.warning("Skipping PDF %s because chunking produced no text", key)
            report.skipped_empty.append(key)
            continue

        records = [
            ChunkRecord(
                chunk_id=make_chunk_id(digest, chunk.index, store.chunk_size, store.chunk_overlap),
                text=chunk.text,
                source_path=key,
                filename=path.name,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                chunk_index=chunk.index,
                content_hash=digest,
                document_title=chunk.document_title,
            )
            for chunk in chunks
        ]
        try:
            embeddings = embedder.embed_documents(
                [embedding_input(record.document_title, record.text) for record in records]
            )
        except Exception:
            logger.exception("Embedding failed for %s", key)
            raise

        previous_ids = store.ids_for_source(key) if existing_hash else []
        store.upsert_chunks(records, embeddings)
        stale_ids = [chunk_id for chunk_id in previous_ids if chunk_id not in {record.chunk_id for record in records}]
        if stale_ids:
            store.delete_ids(stale_ids)
        if existing_hash:
            indexed_hashes.discard(existing_hash)
            report.reindexed.append(key)
        else:
            report.indexed.append(key)
        indexed[key] = digest
        indexed_hashes.add(digest)
        seen_hashes[digest] = key
        report.chunks_written += len(records)
        logger.info("Indexed %s (%s chunks)", key, len(records))

    return report


@dataclass
class _Section:
    heading: str
    heading_page: int
    paragraphs: list[tuple[int, int, str, bool]]

    def pages(self) -> list[int]:
        found = [page for start, end, _, _ in self.paragraphs for page in (start, end)]
        if self.heading:
            found.append(self.heading_page)
        return found


def _normalize_margin_text(text: str) -> str:
    """Normalize a margin block for exact comparison, including dynamic page numbers."""
    normalized = normalize_whitespace(text).replace("\n", " ")
    normalized = re.sub(r" {2,}", " ", normalized).strip()
    for pattern in _PAGE_NUMBER_RES:
        normalized = pattern.sub("#", normalized)
    return normalized


def _line_boxes(block: dict) -> list[tuple[float, float, float, float]]:
    boxes: list[tuple[float, float, float, float]] = []
    for line in block.get("lines") or []:
        pieces = [
            str(span.get("text") or "")
            for span in (line.get("spans") or [])
            if str(span.get("text") or "").strip()
        ]
        bbox = line.get("bbox")
        if not pieces or not bbox:
            continue
        boxes.append((float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])))
    return boxes


def _is_mixed_margin_block(block: dict, page_height: float) -> bool:
    """Keep blocks whose lines sit both inside and outside a margin band."""
    if page_height <= 0:
        return True
    lines = _line_boxes(block)
    if not lines:
        return True
    header_flags = [(y0 / page_height) <= _HEADER_SEARCH_AREA for _, y0, _, _ in lines]
    footer_flags = [(y1 / page_height) >= (1.0 - _FOOTER_SEARCH_AREA) for _, _, _, y1 in lines]
    if any(header_flags) and not all(header_flags):
        return True
    if any(footer_flags) and not all(footer_flags):
        return True
    return False


def _margin_zone(block: _LayoutBlock) -> str | None:
    if block.mixed_margin or block.page_width <= 0 or block.page_height <= 0:
        return None
    if (block.y0 / block.page_height) <= _HEADER_SEARCH_AREA:
        return "header"
    if (block.y1 / block.page_height) >= (1.0 - _FOOTER_SEARCH_AREA):
        return "footer"
    return None


def _positions_are_stable(blocks: list[_LayoutBlock], zone: str) -> bool:
    rel_x0 = [block.x0 / block.page_width for block in blocks]
    rel_x1 = [block.x1 / block.page_width for block in blocks]
    if zone == "header":
        rel_y = [block.y0 / block.page_height for block in blocks]
    else:
        rel_y = [block.y1 / block.page_height for block in blocks]
    return (
        max(rel_x0) - min(rel_x0) <= _POSITION_TOLERANCE
        and max(rel_x1) - min(rel_x1) <= _POSITION_TOLERANCE
        and max(rel_y) - min(rel_y) <= _POSITION_TOLERANCE
    )


def _margin_metadata(document: object, blocks: list[_LayoutBlock]) -> dict[str, str]:
    """Capture title, version, and validity date from metadata and margin text."""
    metadata = getattr(document, "metadata", None) or {}
    title = str(metadata.get("title") or "").strip()
    version = ""
    valid_from = ""
    for block in blocks:
        if _margin_zone(block) is None:
            continue
        if not version:
            match = _VERSION_RE.search(block.text)
            if match:
                version = match.group(1)
        if not valid_from:
            match = _VALID_FROM_RE.search(block.text)
            if match:
                valid_from = match.group(1)
        if version and valid_from:
            break
    return {"title": title, "version": version, "valid_from": valid_from}


def _drop_repeated_margin_blocks(
    blocks: list[_LayoutBlock],
    page_count: int,
    filename: str,
    metadata: dict[str, str],
) -> list[_LayoutBlock]:
    """Remove only stable, repeating header and footer blocks."""
    groups: dict[tuple[str, str], list[_LayoutBlock]] = {}
    for block in blocks:
        zone = _margin_zone(block)
        if zone is None:
            continue
        key = (zone, _normalize_margin_text(block.text))
        if not key[1]:
            continue
        groups.setdefault(key, []).append(block)

    remove_ids: set[int] = set()
    detected: list[tuple[str, str, list[_LayoutBlock]]] = []
    for (zone, normalized), group in groups.items():
        pages = {block.page_number for block in group}
        if len(pages) < _MIN_OCCURRENCES:
            continue
        if page_count < 1 or (len(pages) / page_count) < _REPETITION_THRESHOLD:
            continue
        if not _positions_are_stable(group, zone):
            logger.info(
                "header_footer keep unstable pattern file=%s zone=%s pages=%s text=%r",
                filename,
                zone,
                len(pages),
                normalized,
            )
            continue
        detected.append((zone, normalized, group))
        remove_ids.update(id(block) for block in group)

    if detected:
        logger.info(
            "header_footer file=%s pages=%s removed_blocks=%s title=%r version=%r valid_from=%r",
            filename,
            page_count,
            len(remove_ids),
            metadata.get("title") or "",
            metadata.get("version") or "",
            metadata.get("valid_from") or "",
        )
        for zone, normalized, group in detected:
            sample = group[0]
            logger.info(
                "header_footer pattern file=%s zone=%s pages=%s/%s bbox=(%.1f,%.1f,%.1f,%.1f) text=%r",
                filename,
                zone,
                len({block.page_number for block in group}),
                page_count,
                sample.x0,
                sample.y0,
                sample.x1,
                sample.y1,
                normalized,
            )
            for block in group:
                logger.info(
                    "header_footer removed file=%s page=%s bbox=(%.1f,%.1f,%.1f,%.1f) text=%r",
                    filename,
                    block.page_number,
                    block.x0,
                    block.y0,
                    block.x1,
                    block.y1,
                    block.text,
                )
    elif any(metadata.values()):
        logger.info(
            "header_footer file=%s pages=%s removed_blocks=0 title=%r version=%r valid_from=%r",
            filename,
            page_count,
            metadata.get("title") or "",
            metadata.get("version") or "",
            metadata.get("valid_from") or "",
        )

    return [block for block in blocks if id(block) not in remove_ids]


_TABLE_STRATEGY = "lines_strict"
_TABLE_BBOX_PAD = 2.0
_TABLE_X_TOLERANCE = 24.0


@dataclass(frozen=True)
class _TableFragment:
    page_start: int
    page_end: int
    x0: float
    y0: float
    x1: float
    y1: float
    page_height: float
    end_y1: float
    end_page_height: float
    rows: tuple[tuple[str, ...], ...]
    regions: tuple[tuple[int, float, float, float, float], ...]


def normalize_table_cell(value: str | None) -> str:
    """Join wrapped cell lines without changing numbers or cell wording."""
    if value is None:
        return ""
    text = normalize_whitespace(str(value))
    lines = [line for line in text.split("\n") if line]
    if not lines:
        return ""
    merged = lines[0]
    for line in lines[1:]:
        if merged[-1:].isalpha() and line.isalpha() and line.islower() and len(line) <= 3:
            merged += line
        else:
            merged = f"{merged} {line}"
    return merged


def markdown_table(rows: list[list[str | None]] | tuple[tuple[str, ...], ...]) -> str:
    """Serialize extracted rows as Markdown. The first row is the header."""
    cleaned = [[normalize_table_cell(cell) for cell in row] for row in rows]
    cleaned = [row for row in cleaned if any(cell for cell in row)]
    if not cleaned:
        return ""
    width = max(len(row) for row in cleaned)
    padded = [row + [""] * (width - len(row)) for row in cleaned]

    def render(row: list[str]) -> str:
        return "| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |"

    lines = [render(padded[0]), "| " + " | ".join("---" for _ in range(width)) + " |"]
    lines.extend(render(row) for row in padded[1:])
    return "\n".join(lines)


def _replace_tables(document: object, blocks: list[_LayoutBlock]) -> list[_LayoutBlock]:
    fragments = _detect_table_fragments(document)
    tables = _merge_table_fragments(fragments)
    if not tables:
        return blocks
    remaining = list(blocks)
    inserted: list[_LayoutBlock] = []
    for table in tables:
        markdown = markdown_table(table.rows)
        if not markdown:
            continue
        kept: list[_LayoutBlock] = []
        removed = 0
        for block in remaining:
            if _block_in_table(block, table):
                removed += 1
                continue
            kept.append(block)
        if removed == 0:
            continue
        remaining = kept
        sample = next((block for block in blocks if block.page_number == table.page_start), None)
        inserted.append(
            _LayoutBlock(
                page_number=table.page_start,
                text=markdown,
                bold=False,
                size=sample.size if sample is not None else 0.0,
                x0=table.x0,
                y0=table.y0,
                x1=table.x1,
                y1=table.y1,
                page_width=sample.page_width if sample is not None else 0.0,
                page_height=table.page_height,
                mixed_margin=False,
                line_count=markdown.count("\n") + 1,
                page_end=table.page_end,
                is_table=True,
            )
        )
    remaining.extend(inserted)
    remaining.sort(key=lambda block: (block.page_number, block.y0, block.x0))
    return remaining


def _detect_table_fragments(document: object) -> list[_TableFragment]:
    fragments: list[_TableFragment] = []
    for page_number, page in enumerate(document, start=1):
        try:
            finder = page.find_tables(strategy=_TABLE_STRATEGY, use_layout=False)
        except Exception:
            logger.info("table detection failed page=%s", page_number)
            continue
        if finder is None:
            continue
        for table in finder.tables:
            fragment = _table_fragment(page_number, page, table)
            if fragment is not None:
                fragments.append(fragment)
    fragments.sort(key=lambda item: (item.page_start, item.y0, item.x0))
    return fragments


def _table_fragment(page_number: int, page: object, table: object) -> _TableFragment | None:
    try:
        raw_rows = table.extract()
    except Exception:
        return None
    if not raw_rows:
        return None
    rows = tuple(tuple(normalize_table_cell(cell) for cell in row) for row in raw_rows)
    if not _reliable_table(rows):
        return None
    bbox = [float(value) for value in table.bbox]
    return _TableFragment(
        page_start=page_number,
        page_end=page_number,
        x0=bbox[0],
        y0=bbox[1],
        x1=bbox[2],
        y1=bbox[3],
        page_height=float(page.rect.height),
        end_y1=bbox[3],
        end_page_height=float(page.rect.height),
        rows=rows,
        regions=((page_number, bbox[0], bbox[1], bbox[2], bbox[3]),),
    )


def _reliable_table(rows: tuple[tuple[str, ...], ...]) -> bool:
    if len(rows) < 2:
        return False
    width = max((len(row) for row in rows), default=0)
    if width < 2:
        return False
    filled = [cell for row in rows for cell in row if cell]
    if len(filled) < 3:
        return False
    extra = [cell for row in rows for cell in row[1:]]
    first = [row[0] for row in rows if row and row[0]]
    if extra and first:
        extra_empty = sum(1 for cell in extra if not cell) / len(extra)
        average_first = sum(len(cell) for cell in first) / len(first)
        if extra_empty >= 0.8 and average_first >= 40:
            return False
    return True


def _merge_table_fragments(fragments: list[_TableFragment]) -> list[_TableFragment]:
    merged: list[_TableFragment] = []
    index = 0
    while index < len(fragments):
        current = fragments[index]
        next_index = index + 1
        while next_index < len(fragments) and _can_merge_tables(current, fragments[next_index]):
            current = _merge_two_tables(current, fragments[next_index])
            next_index += 1
        merged.append(current)
        index = next_index
    return merged


def _can_merge_tables(left: _TableFragment, right: _TableFragment) -> bool:
    if right.page_start != left.page_end + 1:
        return False
    if _table_width(left) != _table_width(right):
        return False
    if abs(left.x0 - right.x0) > _TABLE_X_TOLERANCE or abs(left.x1 - right.x1) > _TABLE_X_TOLERANCE:
        return False
    if left.end_y1 < left.end_page_height * 0.50:
        return False
    if right.y0 > right.page_height * 0.30:
        return False
    return left.rows[0] != right.rows[0]


def _merge_two_tables(left: _TableFragment, right: _TableFragment) -> _TableFragment:
    return _TableFragment(
        page_start=left.page_start,
        page_end=right.page_end,
        x0=min(left.x0, right.x0),
        y0=left.y0,
        x1=max(left.x1, right.x1),
        y1=left.y1,
        page_height=left.page_height,
        end_y1=right.end_y1,
        end_page_height=right.end_page_height,
        rows=left.rows + right.rows,
        regions=left.regions + right.regions,
    )


def _table_width(table: _TableFragment) -> int:
    return max((len(row) for row in table.rows), default=0)


def _block_in_table(block: _LayoutBlock, table: _TableFragment) -> bool:
    if block.is_table:
        return False
    for page_number, x0, y0, x1, y1 in table.regions:
        if block.page_number != page_number:
            continue
        if (
            block.x1 < x0 - _TABLE_BBOX_PAD
            or block.x0 > x1 + _TABLE_BBOX_PAD
            or block.y1 < y0 - _TABLE_BBOX_PAD
            or block.y0 > y1 + _TABLE_BBOX_PAD
        ):
            continue
        overlap_x = min(block.x1, x1) - max(block.x0, x0)
        overlap_y = min(block.y1, y1) - max(block.y0, y0)
        block_area = max(block.x1 - block.x0, 1.0) * max(block.y1 - block.y0, 1.0)
        if overlap_x > 0 and overlap_y > 0 and (overlap_x * overlap_y) / block_area >= 0.5:
            return True
    return False


def _parse_text_block(block: dict) -> tuple[str, bool, float, int] | None:
    if block.get("type", 0) != 0:
        return None
    lines: list[str] = []
    sizes: list[float] = []
    bolds: list[bool] = []
    for line in block.get("lines") or []:
        pieces: list[str] = []
        for span in line.get("spans") or []:
            raw = str(span.get("text") or "")
            if not raw.strip():
                continue
            pieces.append(raw)
            sizes.append(float(span.get("size") or 0))
            font = str(span.get("font") or "")
            flags = int(span.get("flags") or 0)
            bolds.append(bool(flags & 16) or "bold" in font.lower())
        if pieces:
            lines.append("".join(pieces).strip())
    if not lines:
        return None
    text = normalize_whitespace("\n".join(lines)).replace("\n", " ")
    text = re.sub(r" {2,}", " ", text).strip()
    if not text:
        return None
    return text, bool(bolds) and all(bolds), max(sizes) if sizes else 0.0, len(lines)


def choose_document_title(path: Path, blocks: list[TextBlock]) -> str:
    """Prefer a usable PDF metadata title, then the visual heading, then the filename."""
    metadata_title = _read_metadata_title(path)
    if metadata_title:
        return metadata_title
    return document_title(blocks) or path.stem


def _read_metadata_title(path: Path) -> str:
    import pymupdf

    try:
        document = pymupdf.open(path)
    except Exception:
        return ""
    try:
        raw = str((document.metadata or {}).get("title") or "")
    finally:
        document.close()
    return _usable_metadata_title(raw, path)


def _usable_metadata_title(title: str, path: Path) -> str:
    cleaned = normalize_whitespace(title).replace("\n", " ").strip()
    if len(cleaned) < 3:
        return ""
    lowered = cleaned.casefold()
    names = {path.name.casefold(), path.stem.casefold(), f"{path.stem.casefold()}.pdf"}
    if lowered in names or lowered.endswith(".pdf"):
        return ""
    return cleaned


def _assign_headings(blocks: list[_LayoutBlock], toc: list) -> list[TextBlock]:
    """Mark outline headings first, then apply local heuristics to the rest."""
    working = list(blocks)
    outline_levels: dict[int, int] = {}
    if toc:
        working, outline_levels = _match_outline_headings(working, toc)
    body_size = _body_font_size(
        [(block.page_number, block.text, block.bold, block.size) for block in working]
    )
    heading_flags = [False] * len(working)
    levels = [0] * len(working)
    for index, level in outline_levels.items():
        heading_flags[index] = True
        levels[index] = level
    for index, block in enumerate(working):
        if heading_flags[index] or _is_toc_line(block.text):
            continue
        if _size_heading(block, body_size) or _numbered_heading(block):
            heading_flags[index] = True
    title_offset = _heading_level_offset(working, heading_flags, toc)
    visual_title = _visual_title_text(working, heading_flags)
    for index, block in enumerate(working):
        if not heading_flags[index]:
            continue
        if levels[index] <= 0:
            levels[index] = _heuristic_heading_level(block.text, visual_title, title_offset)
    return [
        TextBlock(
            page_number=block.page_number,
            text=block.text,
            is_heading=heading_flags[index] and not block.is_table,
            font_size=round(block.size, 1),
            heading_level=0 if block.is_table else levels[index],
            page_end=block.page_end or block.page_number,
            is_table=block.is_table,
        )
        for index, block in enumerate(working)
    ]


def _match_outline_headings(
    blocks: list[_LayoutBlock],
    toc: list,
) -> tuple[list[_LayoutBlock], dict[int, int]]:
    """Match outline titles to blocks on the destination page.

    Text equality is required. The destination y-position only chooses among
    several text matches on that page.
    """
    working = list(blocks)
    marked: dict[int, int] = {}
    used: set[int] = set()
    for entry in toc:
        if len(entry) < 3:
            continue
        level = int(entry[0] or 0)
        title = str(entry[1] or "")
        page = int(entry[2] or 0)
        if level < 1 or not title.strip() or page < 1:
            continue
        dest_y = _toc_dest_y(entry)
        match_index = _outline_block_index(working, used, title, page, dest_y)
        if match_index is None:
            merged = _merge_split_outline_heading(working, used, title, page, dest_y)
            if merged is None:
                continue
            working, match_index = merged
            used = _shift_indexes_after_merge(used, match_index)
            marked = _shift_levels_after_merge(marked, match_index)
        used.add(match_index)
        marked[match_index] = level
    return working, marked


def _outline_block_index(
    blocks: list[_LayoutBlock],
    used: set[int],
    title: str,
    page: int,
    dest_y: float | None,
) -> int | None:
    title_key = _heading_key(title)
    candidates = [
        index
        for index, block in enumerate(blocks)
        if index not in used and block.page_number == page and _heading_key(block.text) == title_key
    ]
    if not candidates:
        return None
    if dest_y is None or len(candidates) == 1:
        return candidates[0]
    return min(candidates, key=lambda index: abs(blocks[index].y0 - dest_y))


def _merge_split_outline_heading(
    blocks: list[_LayoutBlock],
    used: set[int],
    title: str,
    page: int,
    dest_y: float | None,
) -> tuple[list[_LayoutBlock], int] | None:
    title_key = _heading_key(title)
    candidates: list[int] = []
    for index, block in enumerate(blocks[:-1]):
        nxt = blocks[index + 1]
        if index in used or (index + 1) in used:
            continue
        if block.page_number != page or nxt.page_number != page:
            continue
        combined = _heading_key(f"{block.text} {nxt.text}")
        if combined == title_key:
            candidates.append(index)
    if not candidates:
        return None
    if dest_y is None or len(candidates) == 1:
        chosen = candidates[0]
    else:
        chosen = min(candidates, key=lambda index: abs(blocks[index].y0 - dest_y))
    merged = _merge_layout_blocks(blocks[chosen], blocks[chosen + 1])
    updated = blocks[:chosen] + [merged] + blocks[chosen + 2 :]
    return updated, chosen


def _shift_indexes_after_merge(indexes: set[int], chosen: int) -> set[int]:
    shifted: set[int] = set()
    for index in indexes:
        if index <= chosen:
            shifted.add(index)
        elif index == chosen + 1:
            continue
        else:
            shifted.add(index - 1)
    return shifted


def _shift_levels_after_merge(levels: dict[int, int], chosen: int) -> dict[int, int]:
    shifted: dict[int, int] = {}
    for index, level in levels.items():
        if index <= chosen:
            shifted[index] = level
        elif index == chosen + 1:
            continue
        else:
            shifted[index - 1] = level
    return shifted


def _merge_layout_blocks(first: _LayoutBlock, second: _LayoutBlock) -> _LayoutBlock:
    text = normalize_whitespace(f"{first.text} {second.text}").replace("\n", " ")
    text = re.sub(r" {2,}", " ", text).strip()
    return _LayoutBlock(
        page_number=first.page_number,
        text=text,
        bold=first.bold and second.bold,
        size=max(first.size, second.size),
        x0=min(first.x0, second.x0),
        y0=min(first.y0, second.y0),
        x1=max(first.x1, second.x1),
        y1=max(first.y1, second.y1),
        page_width=first.page_width,
        page_height=first.page_height,
        mixed_margin=first.mixed_margin or second.mixed_margin,
        line_count=first.line_count + second.line_count,
        page_end=max(first.page_end or first.page_number, second.page_end or second.page_number),
        is_table=first.is_table or second.is_table,
    )


def _toc_dest_y(entry: list | tuple) -> float | None:
    if len(entry) < 4 or not isinstance(entry[3], dict):
        return None
    target = entry[3].get("to")
    if target is None:
        return None
    try:
        return float(getattr(target, "y"))
    except (TypeError, ValueError, AttributeError):
        try:
            return float(target[1])
        except (TypeError, ValueError, IndexError, KeyError):
            return None


def _heading_key(text: str) -> str:
    cleaned = normalize_whitespace(text).replace("\n", " ")
    cleaned = re.sub(r" {2,}", " ", cleaned).strip()
    return cleaned.casefold()


def _is_toc_line(text: str) -> bool:
    cleaned = normalize_whitespace(text).replace("\n", " ")
    cleaned = re.sub(r" {2,}", " ", cleaned).strip()
    if not cleaned:
        return False
    if _TOC_TITLE_RE.match(cleaned):
        return True
    if _DOT_LEADER_RE.search(cleaned):
        return True
    if not _NUMBERED_HEADING_RE.match(cleaned) or len(cleaned) > 120:
        return False
    parts = cleaned.split()
    if len(parts) < 2 or not re.fullmatch(r"\d{1,3}", parts[-1]):
        return False
    previous = parts[-2].rstrip(".:")
    return not previous.isdigit()


def _size_heading(block: _LayoutBlock, body_size: float) -> bool:
    return block.bold and block.size > body_size + 0.5


def _numbered_heading(block: _LayoutBlock) -> bool:
    text = normalize_whitespace(block.text).replace("\n", " ").strip()
    if not block.bold or not text or _is_toc_line(text):
        return False
    if block.line_count > _HEADING_MAX_LINES or len(text) > _HEADING_MAX_CHARS:
        return False
    if text[-1] in ".!?":
        return False
    match = _NUMBERED_HEADING_RE.match(text)
    if match is None:
        return False
    remainder = text[match.end() - 1 :].strip()
    if not any(char.isalpha() for char in remainder):
        return False
    tokens = remainder.split()
    numeric = sum(1 for token in tokens if re.fullmatch(r"\d+(?:[.,]\d+)?", token.rstrip(".,;:")))
    return not (numeric and numeric * 2 >= len(tokens))


def _heading_number_depth(text: str) -> int:
    match = _NUMBERED_HEADING_RE.match(normalize_whitespace(text).replace("\n", " ").strip())
    if match is None:
        return 0
    if match.group("anhang"):
        return 1
    number = match.group("num") or ""
    return number.count(".") + 1 if number else 0


def _heading_level_offset(
    blocks: list[_LayoutBlock],
    heading_flags: list[bool],
    toc: list,
) -> int:
    """Shift numbered heuristic levels when a document title occupies level 1."""
    if toc:
        for entry in toc:
            if len(entry) < 2:
                continue
            if int(entry[0] or 0) == 1 and _heading_number_depth(str(entry[1] or "")) == 0:
                return 1
        return 0
    visual = _visual_title_text(blocks, heading_flags)
    if visual and _heading_number_depth(visual) == 0:
        return 1
    return 0


def _visual_title_text(blocks: list[_LayoutBlock], heading_flags: list[bool]) -> str:
    headings = [
        block
        for block, is_heading in zip(blocks, heading_flags)
        if is_heading and block.size > 0
    ]
    if not headings:
        return ""
    largest = max(round(block.size, 1) for block in headings)
    for block in headings:
        if round(block.size, 1) == largest:
            return block.text
    return ""


def _heuristic_heading_level(text: str, visual_title: str, title_offset: int) -> int:
    if visual_title and _heading_key(text) == _heading_key(visual_title):
        return 1
    depth = _heading_number_depth(text)
    if depth:
        return depth + title_offset
    return 1 + title_offset if title_offset else 1


def _body_font_size(blocks: list[tuple[int, str, bool, float]]) -> float:
    """Most common non-bold size. Headings are the bold text larger than this."""
    sizes = [round(size, 1) for _, _, bold, size in blocks if not bold and size > 0]
    if not sizes:
        sizes = [round(size, 1) for _, _, _, size in blocks if size > 0]
    if not sizes:
        return 0.0
    return float(max(set(sizes), key=sizes.count))


def _group_sections(blocks: list[TextBlock]) -> list[_Section]:
    sections: list[_Section] = []
    current: _Section | None = None
    for block in blocks:
        if block.is_heading:
            if current is not None:
                sections.append(current)
            current = _Section(block.text, block.page_number, [])
            continue
        if current is not None and current.heading:
            current.paragraphs.append((block.page_number, block.last_page(), block.text, block.is_table))
            continue
        if current is not None:
            sections.append(current)
        sections.append(_Section("", 0, [(block.page_number, block.last_page(), block.text, block.is_table)]))
        current = None
    if current is not None and (current.heading or current.paragraphs):
        sections.append(current)
    return sections


def _render_section(heading: str, paragraphs: list[str]) -> str:
    body = "\n\n".join(paragraph for paragraph in paragraphs if paragraph)
    if heading and body:
        return f"{heading}\n{body}"
    return heading or body


def _sentences(paragraph: str) -> list[str]:
    parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", paragraph.strip()) if part.strip()]
    return parts or ([paragraph.strip()] if paragraph.strip() else [])


def _split_section(section: _Section, max_tokens: int) -> list[tuple[str, int, int]]:
    paragraphs = [text for _, _, text, _ in section.paragraphs]
    full = _render_section(section.heading, paragraphs)
    pages = section.pages()
    if not full or not pages:
        return []
    if count_tokens(full) <= max_tokens:
        return [(full, min(pages), max(pages))]

    pieces: list[tuple[str, int, int]] = []
    current: list[tuple[int, int, str, bool]] = []

    def flush() -> None:
        if not current and not section.heading:
            return
        text = _render_section(section.heading, _join_section_units(current))
        piece_pages = [page for start, end, _, _ in current for page in (start, end)]
        if section.heading:
            piece_pages.append(section.heading_page)
        if text and piece_pages:
            pieces.append((text, min(piece_pages), max(piece_pages)))
        current.clear()

    for page_start, page_end, paragraph, is_table in section.paragraphs:
        units = (
            [(page_start, page_end, paragraph, True)]
            if is_table
            else [(page_start, page_end, sentence, False) for sentence in _sentences(paragraph)]
        )
        for start, end, unit, unit_is_table in units:
            alone = _render_section(section.heading, [unit])
            if count_tokens(alone) > max_tokens:
                flush()
                if unit_is_table:
                    page_start_bound = min(start, section.heading_page or start)
                    page_end_bound = max(end, section.heading_page or end)
                    pieces.append((alone, page_start_bound, page_end_bound))
                else:
                    pieces.extend(
                        _split_oversized(section.heading, section.heading_page, start, unit, max_tokens)
                    )
                continue
            trial = _render_section(section.heading, _join_section_units(current + [(start, end, unit, unit_is_table)]))
            if current and count_tokens(trial) > max_tokens:
                flush()
            current.append((start, end, unit, unit_is_table))
    flush()
    return pieces


def _join_section_units(units: list[tuple[int, int, str, bool]]) -> list[str]:
    rendered: list[str] = []
    prose: list[str] = []
    for _, _, text, is_table in units:
        if is_table:
            if prose:
                rendered.append(" ".join(prose))
                prose = []
            rendered.append(text)
        else:
            prose.append(text)
    if prose:
        rendered.append(" ".join(prose))
    return rendered


def _split_oversized(
    heading: str,
    heading_page: int,
    page: int,
    sentence: str,
    max_tokens: int,
) -> list[tuple[str, int, int]]:
    """Token-split one sentence that is itself larger than the ceiling."""
    prefix = f"{heading}\n" if heading else ""
    budget = max_tokens - count_tokens(prefix)
    pieces: list[tuple[str, int, int]] = []
    if budget < 1:
        if heading:
            pieces.append((heading, heading_page, heading_page))
        windows = chunk_pages([PageText(page, sentence)], max_tokens, 0)
        return pieces + [(window.text, window.page_start, window.page_end) for window in windows]
    windows = chunk_pages([PageText(page, sentence)], budget, 0)
    for window in windows:
        pages = [window.page_start, window.page_end]
        if heading:
            pages.append(heading_page)
        pieces.append((f"{prefix}{window.text}", min(pages), max(pages)))
    return pieces


def _render_window(window: list[_Token], page_text: dict[int, str]) -> str:
    parts: list[str] = []
    page_number = window[0].page_number
    slice_start = window[0].start
    slice_end = window[0].end
    for token in window[1:]:
        if token.page_number != page_number:
            parts.append(page_text[page_number][slice_start:slice_end].strip())
            page_number = token.page_number
            slice_start = token.start
            slice_end = token.end
        else:
            slice_end = token.end
    parts.append(page_text[page_number][slice_start:slice_end].strip())
    return "\n\n".join(part for part in parts if part)
