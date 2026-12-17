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

    `is_heading` comes from the PDF font size and bold flag, not from punctuation.
    `font_size` keeps the heading level so the document title can be chosen once.
    """

    page_number: int
    text: str
    is_heading: bool
    font_size: float = 0.0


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
    """Read text blocks with heading marks taken from bold text larger than the body."""
    import pymupdf

    try:
        document = pymupdf.open(path)
    except Exception as exc:
        raise PdfReadError(f"Unreadable PDF '{path.name}': {exc}") from exc

    try:
        if getattr(document, "needs_pass", False) or getattr(document, "is_encrypted", False):
            if not document.authenticate(""):
                raise PdfReadError(f"Encrypted PDF skipped: {path.name}")
        raw: list[tuple[int, str, bool, float]] = []
        for page_number, page in enumerate(document, start=1):
            data = page.get_text("dict") or {}
            for block in data.get("blocks") or []:
                parsed = _parse_text_block(block)
                if parsed is None:
                    continue
                text, bold, size = parsed
                raw.append((page_number, text, bold, size))
        body_size = _body_font_size(raw)
        return [
            TextBlock(
                page_number=page_number,
                text=text,
                is_heading=bold and size > body_size + 0.5,
                font_size=round(size, 1),
            )
            for page_number, text, bold, size in raw
        ]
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
    """Return the first bold heading with the largest font size, or an empty string."""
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

        title = document_title(blocks) or path.stem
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
    paragraphs: list[tuple[int, str]]

    def pages(self) -> list[int]:
        found = [page for page, _ in self.paragraphs]
        if self.heading:
            found.append(self.heading_page)
        return found


def _parse_text_block(block: dict) -> tuple[str, bool, float] | None:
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
    return text, bool(bolds) and all(bolds), max(sizes) if sizes else 0.0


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
            current.paragraphs.append((block.page_number, block.text))
            continue
        if current is not None:
            sections.append(current)
        sections.append(_Section("", 0, [(block.page_number, block.text)]))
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
    paragraphs = [text for _, text in section.paragraphs]
    full = _render_section(section.heading, paragraphs)
    pages = section.pages()
    if not full or not pages:
        return []
    if count_tokens(full) <= max_tokens:
        return [(full, min(pages), max(pages))]

    sentences = [
        (page, sentence)
        for page, paragraph in section.paragraphs
        for sentence in _sentences(paragraph)
    ]
    if not sentences:
        return [(full, min(pages), max(pages))]

    pieces: list[tuple[str, int, int]] = []
    current: list[tuple[int, str]] = []

    def flush() -> None:
        if not current and not section.heading:
            return
        text = _render_section(section.heading, [" ".join(sentence for _, sentence in current)])
        piece_pages = [page for page, _ in current]
        if section.heading:
            piece_pages.append(section.heading_page)
        if text and piece_pages:
            pieces.append((text, min(piece_pages), max(piece_pages)))
        current.clear()

    for page, sentence in sentences:
        alone = _render_section(section.heading, [sentence])
        if count_tokens(alone) > max_tokens:
            flush()
            pieces.extend(
                _split_oversized(section.heading, section.heading_page, page, sentence, max_tokens)
            )
            continue
        trial = _render_section(
            section.heading,
            [" ".join(item for _, item in current) + (" " if current else "") + sentence],
        )
        if current and count_tokens(trial) > max_tokens:
            flush()
        current.append((page, sentence))
    flush()
    return pieces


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
