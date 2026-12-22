"""Query embedding and top-k vector retrieval."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.embeddings import Embedder
from app.vectorstore import VectorStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved passage.

    `distance` is Chroma's cosine distance (lower is closer).
    `similarity` is `1 - distance`, clamped to [0, 1]. It is not a calibrated
    confidence score and should not be shown as one.
    """

    chunk_id: str
    text: str
    filename: str
    source_path: str
    page: int
    page_end: int
    distance: float
    similarity: float
    document_title: str = ""


def retrieval_query_from_user_turns(turns: list[str]) -> str:
    """Use the latest user message, expanding short follow-ups with the previous turn."""
    cleaned = [turn.strip() for turn in turns if turn and turn.strip()]
    if not cleaned:
        raise ValueError("No user message to retrieve")
    latest = cleaned[-1]
    if len(latest.split()) < 8 and len(cleaned) >= 2:
        return f"{cleaned[-2]}\n{latest}"
    return latest


def retrieve(
    query: str,
    store: VectorStore,
    embedder: Embedder,
    top_k: int,
) -> list[RetrievedChunk]:
    """Embed `query` and return the nearest chunks with source metadata."""
    text = query.strip()
    if not text:
        raise ValueError("Query is empty")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    embedding = embedder.embed_query(text)
    hits = store.query(embedding, top_k)
    results: list[RetrievedChunk] = []
    for hit in hits:
        metadata = hit.metadata
        distance = float(hit.distance)
        similarity = max(0.0, min(1.0, 1.0 - distance))
        results.append(
            RetrievedChunk(
                chunk_id=hit.chunk_id,
                text=hit.text,
                filename=str(metadata.get("filename") or ""),
                source_path=str(metadata.get("source_path") or ""),
                page=int(metadata.get("page_start") or 0),
                page_end=int(metadata.get("page_end") or metadata.get("page_start") or 0),
                distance=distance,
                similarity=similarity,
                document_title=str(metadata.get("document_title") or ""),
            )
        )
    return results


def log_retrieval_debug(
    *,
    original_query: str,
    retrieval_query: str,
    retrieval_history: list[str],
    configured_top_k: int,
    hits: list[RetrievedChunk],
    source_context: str,
) -> None:
    """Log one retrieval for diagnosis. Does not change the returned chunks."""
    lines = [
        "retrieval_debug",
        f"original_query={original_query}",
        f"retrieval_query={retrieval_query}",
        "retrieval_history=" + ("\n".join(retrieval_history) if retrieval_history else "(none)"),
        f"configured_top_k={configured_top_k}",
        "reranking=disabled",
        "initial_vector_search_is_final_ranking=true",
        "rerank_score=n/a",
        f"retrieved_chunks={len(hits)}",
    ]
    for rank, hit in enumerate(hits, start=1):
        lines.extend(
            [
                f"--- vector_rank={rank} final_rank={rank}",
                f"chunk_id={hit.chunk_id}",
                f"chroma_cosine_distance={hit.distance}",
                f"similarity_1_minus_distance={hit.similarity}",
                f"document_title={hit.document_title}",
                f"section_heading={_section_heading(hit.text)}",
                f"page_range={hit.page}-{hit.page_end}",
                "chunk_content:",
                hit.text,
            ]
        )
    lines.extend(["generation_source_context:", source_context or "(none; model not called)"])
    logger.info("\n".join(lines))


def _section_heading(text: str) -> str:
    """Return the heading prefix stored at the start of a section chunk."""
    heading, separator, _body = text.partition("\n")
    if not separator:
        return ""
    return heading
