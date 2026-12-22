"""Persistent ChromaDB store for PDF chunks.

Embeddings are always supplied by the caller. The collection records the embedding
model and chunking settings and refuses to open when those do not match.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Sequence

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import Settings

logger = logging.getLogger(__name__)

# Bumped when stored chunks or their embeddings change in a way the token
# settings cannot describe. Version 3 adds the document title to metadata
# and to the embedding input. Version 4 changes heading detection and can
# therefore change chunk boundaries and stored titles. Version 5 replaces
# reliably detected ruled tables with Markdown and can therefore change
# chunk text and page spans.
SCHEMA_VERSION = "5"
VECTOR_SPACE = "cosine"


class IncompatibleCollectionError(Exception):
    """Raised when an existing collection was built with different index settings."""


class PrecomputedEmbeddingFunction:
    """Stops Chroma from downloading its default ONNX embedding model.

    Vectors are produced by Ollama and passed into upsert and query explicitly.
    """

    @staticmethod
    def name() -> str:
        return "precomputed-ollama"

    def __call__(self, input):  # noqa: A002 - Chroma's interface uses this name
        raise RuntimeError("Pass Ollama embeddings explicitly; this collection does not embed text.")

    def embed_query(self, input):  # noqa: A002
        raise RuntimeError("Pass Ollama embeddings explicitly; this collection does not embed text.")

    @staticmethod
    def build_from_config(config):
        return PrecomputedEmbeddingFunction()

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def validate_config(config):
        return config

    def default_space(self) -> str:
        return VECTOR_SPACE

    @staticmethod
    def supported_spaces() -> list[str]:
        return [VECTOR_SPACE, "l2", "ip"]

    def is_legacy(self) -> bool:
        # Vectors are supplied by Ollama. Chroma must not try to reconstruct an embedder.
        return True


@dataclass(frozen=True)
class ChunkRecord:
    """One chunk prepared for the vector store."""

    chunk_id: str
    text: str
    source_path: str
    filename: str
    page_start: int
    page_end: int
    chunk_index: int
    content_hash: str
    document_title: str = ""

    def metadata(self) -> dict[str, str | int]:
        return {
            "source_path": self.source_path,
            "filename": self.filename,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "chunk_index": self.chunk_index,
            "content_hash": self.content_hash,
            "document_title": self.document_title,
        }


@dataclass(frozen=True)
class VectorHit:
    """Raw nearest-neighbor hit. Distance is Chroma's cosine distance."""

    chunk_id: str
    text: str
    metadata: dict
    distance: float


class VectorStore:
    """Cosine-distance Chroma collection stored under `data/chroma`."""

    def __init__(
        self,
        client: chromadb.PersistentClient,
        collection,
        *,
        chunk_size: int,
        chunk_overlap: int,
        embedding_model: str,
    ) -> None:
        self._client = client
        self._collection = collection
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_model = embedding_model

    @classmethod
    def open(cls, settings: Settings) -> VectorStore:
        settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(
            path=str(settings.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        collection = _load_or_create_collection(client, settings)
        _validate_collection(collection, settings)
        return cls(
            client,
            collection,
            chunk_size=settings.chunk_size_tokens,
            chunk_overlap=settings.chunk_overlap_tokens,
            embedding_model=settings.embedding_model,
        )

    def count(self) -> int:
        return int(self._collection.count())

    def list_indexed(self) -> dict[str, str]:
        """Return `source_path -> content_hash` for every indexed document."""
        documents: dict[str, str] = {}
        for _chunk_id, metadata in self._iter_metadata():
            if not metadata:
                continue
            source_path = str(metadata.get("source_path") or "")
            content_hash = str(metadata.get("content_hash") or "")
            if source_path and content_hash:
                documents[source_path] = content_hash
        return documents

    def delete_source(self, source_path: str) -> int:
        """Delete every chunk belonging to one relative PDF path."""
        removed = 0
        while True:
            batch = self._collection.get(
                where={"source_path": source_path},
                include=["metadatas"],
                limit=500,
            )
            ids = batch.get("ids") or []
            if not ids:
                break
            self._collection.delete(ids=ids)
            removed += len(ids)
            if len(ids) < 500:
                break
        return removed

    def delete_ids(self, ids: Sequence[str]) -> None:
        if ids:
            self._collection.delete(ids=list(ids))

    def upsert_chunks(
        self,
        chunks: Sequence[ChunkRecord],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunk and embedding counts do not match")
        if not chunks:
            return
        batch_size = 128
        for start in range(0, len(chunks), batch_size):
            batch = list(chunks[start : start + batch_size])
            vectors = [list(map(float, vector)) for vector in embeddings[start : start + batch_size]]
            self._collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                documents=[chunk.text for chunk in batch],
                embeddings=vectors,
                metadatas=[chunk.metadata() for chunk in batch],
            )

    def query(self, embedding: Sequence[float], top_k: int) -> list[VectorHit]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        total = self.count()
        if total == 0:
            return []
        result = self._collection.query(
            query_embeddings=[list(map(float, embedding))],
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
        )
        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        hits: list[VectorHit] = []
        for chunk_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
            if not text:
                continue
            hits.append(
                VectorHit(
                    chunk_id=str(chunk_id),
                    text=str(text),
                    metadata=dict(metadata or {}),
                    distance=float(distance),
                )
            )
        return hits

    def ids_for_source(self, source_path: str) -> list[str]:
        found: list[str] = []
        offset = 0
        while True:
            batch = self._collection.get(
                where={"source_path": source_path},
                include=["metadatas"],
                limit=500,
                offset=offset,
            )
            ids = list(batch.get("ids") or [])
            if not ids:
                break
            found.extend(ids)
            if len(ids) < 500:
                break
            offset += len(ids)
        return found

    def _iter_metadata(self):
        offset = 0
        page_size = 500
        while True:
            batch = self._collection.get(include=["metadatas"], limit=page_size, offset=offset)
            ids = batch.get("ids") or []
            metadatas = batch.get("metadatas") or []
            if not ids:
                break
            yield from zip(ids, metadatas)
            if len(ids) < page_size:
                break
            offset += len(ids)


def _expected_metadata(settings: Settings) -> dict[str, str | int]:
    return {
        "schema_version": SCHEMA_VERSION,
        "embedding_model": settings.embedding_model,
        "vector_space": VECTOR_SPACE,
        "chunk_size": settings.chunk_size_tokens,
        "chunk_overlap": settings.chunk_overlap_tokens,
    }


def _load_or_create_collection(client, settings: Settings):
    existing = _get_existing_collection(client, settings.collection_name)
    if existing is not None:
        return existing
    metadata = _expected_metadata(settings)
    embedding_function = PrecomputedEmbeddingFunction()
    attempts = [
        {
            "name": settings.collection_name,
            "metadata": {**metadata, "hnsw:space": VECTOR_SPACE},
            "embedding_function": embedding_function,
            "configuration": {"hnsw": {"space": VECTOR_SPACE}},
        },
        {
            "name": settings.collection_name,
            "metadata": {**metadata, "hnsw:space": VECTOR_SPACE},
            "embedding_function": embedding_function,
        },
    ]
    last_error: Exception | None = None
    for kwargs in attempts:
        try:
            logger.info("Creating Chroma collection %s", settings.collection_name)
            return client.create_collection(**kwargs)
        except TypeError as exc:
            last_error = exc
            continue
        except ValueError as exc:
            last_error = exc
            if "hnsw" not in str(exc).lower() and "configuration" not in str(exc).lower():
                raise
            continue
    raise IncompatibleCollectionError(
        f"Could not create Chroma collection '{settings.collection_name}': {last_error}"
    )


def _get_existing_collection(client, name: str):
    try:
        return client.get_collection(name=name, embedding_function=PrecomputedEmbeddingFunction())
    except Exception as exc:
        if _is_missing_collection(exc):
            return None
        if "embedding" in str(exc).lower():
            raise IncompatibleCollectionError(
                f"Chroma collection '{name}' uses a different embedding function. "
                "Delete the Chroma directory or set a new COLLECTION_NAME."
            ) from exc
        raise


def _is_missing_collection(exc: Exception) -> bool:
    if type(exc).__name__ in {"NotFoundError", "InvalidCollectionException"}:
        return True
    message = str(exc).lower()
    return "does not exist" in message or "not found" in message


def _validate_collection(collection, settings: Settings) -> None:
    metadata = dict(collection.metadata or {})
    expected = _expected_metadata(settings)
    mismatches: list[str] = []
    for key, value in expected.items():
        actual = metadata.get(key)
        if str(actual) != str(value):
            mismatches.append(f"{key} is {actual!r}, expected {value!r}")
    if mismatches:
        detail = "; ".join(mismatches)
        raise IncompatibleCollectionError(
            f"Chroma collection '{settings.collection_name}' cannot be reused ({detail}). "
            f"Delete '{settings.chroma_dir}' or choose a new COLLECTION_NAME."
        )
