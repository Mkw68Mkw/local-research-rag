"""Query embedding and top-k vector retrieval."""

from __future__ import annotations

from dataclasses import dataclass

from app.embeddings import Embedder
from app.vectorstore import VectorStore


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
