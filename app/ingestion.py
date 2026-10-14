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
            pages = extract_pdf(path)
        except PdfReadError as exc:
            logger.warning("%s", exc)
            report.skipped_unreadable.append(key)
            continue

        if not pages:
            logger.warning("Skipping empty PDF %s", key)
            report.skipped_empty.append(key)
            if existing_hash:
                store.delete_source(key)
                indexed_hashes.discard(existing_hash)
            continue

        chunks = chunk_pages(pages, store.chunk_size, store.chunk_overlap)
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
            )
            for chunk in chunks
        ]
        try:
            embeddings = embedder.embed_documents([record.text for record in records])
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
