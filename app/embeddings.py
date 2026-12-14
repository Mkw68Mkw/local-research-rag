"""Ollama embedding client.

Document and query embeddings both use `/api/embed` and the configured model.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Iterator, Protocol

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)


class OllamaError(Exception):
    """Raised when the local Ollama API cannot complete a request."""


class Embedder(Protocol):
    """Embedding provider used for both documents and queries."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed passage texts with the document embedding model."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query with the same model used for documents."""

    def close(self) -> None:
        """Release network resources."""


def post_ollama_json(
    client: httpx.Client,
    url: str,
    payload: dict,
    *,
    retries: int,
    backoff_seconds: float,
    operation: str,
) -> dict:
    """POST JSON to Ollama and retry timeouts and transport failures."""
    last_error: Exception | None = None
    attempts = max(1, retries)
    for attempt in range(1, attempts + 1):
        try:
            response = client.post(url, json=payload)
            if response.status_code >= 400:
                message = _response_error(response)
                if response.status_code < 500:
                    raise OllamaError(
                        f"Ollama {operation} failed ({response.status_code}): {message}"
                    )
                raise httpx.HTTPStatusError(
                    message,
                    request=response.request,
                    response=response,
                )
            data = response.json()
            if not isinstance(data, dict):
                raise OllamaError(f"Ollama {operation} returned an unexpected response")
            if data.get("error"):
                raise OllamaError(f"Ollama {operation} failed: {data['error']}")
            return data
        except OllamaError:
            raise
        except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
            last_error = exc
            logger.warning(
                "Ollama %s attempt %s/%s failed: %s",
                operation,
                attempt,
                attempts,
                exc,
            )
            if attempt == attempts:
                break
            _sleep_before_retry(backoff_seconds, attempt)
    raise OllamaError(
        f"Ollama {operation} failed after {attempts} attempts: {last_error}. "
        "Check that Ollama is running and the model is pulled."
    ) from last_error


def iter_ollama_ndjson(
    client: httpx.Client,
    url: str,
    payload: dict,
    *,
    retries: int,
    backoff_seconds: float,
    operation: str,
) -> Iterator[dict]:
    """Stream newline-delimited JSON from Ollama, retrying only before the first chunk."""
    last_error: Exception | None = None
    attempts = max(1, retries)
    for attempt in range(1, attempts + 1):
        started = False
        try:
            with client.stream("POST", url, json=payload) as response:
                if response.status_code >= 400:
                    raw_body = response.read().decode("utf-8", errors="replace")
                    message = _error_text(raw_body) or raw_body[:500]
                    if response.status_code < 500:
                        raise OllamaError(
                            f"Ollama {operation} failed ({response.status_code}): {message}"
                        )
                    raise httpx.HTTPStatusError(
                        message,
                        request=response.request,
                        response=response,
                    )
                for line in response.iter_lines():
                    text = line.strip()
                    if not text:
                        continue
                    try:
                        event = json.loads(text)
                    except json.JSONDecodeError as exc:
                        raise OllamaError(f"Ollama {operation} returned invalid JSON") from exc
                    if not isinstance(event, dict):
                        raise OllamaError(f"Ollama {operation} returned an unexpected stream event")
                    if event.get("error"):
                        raise OllamaError(f"Ollama {operation} failed: {event['error']}")
                    started = True
                    yield event
            return
        except OllamaError:
            raise
        except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
            if started:
                raise OllamaError(
                    f"Ollama {operation} stream failed after partial output: {exc}"
                ) from exc
            last_error = exc
            logger.warning(
                "Ollama %s stream attempt %s/%s failed: %s",
                operation,
                attempt,
                attempts,
                exc,
            )
            if attempt == attempts:
                break
            _sleep_before_retry(backoff_seconds, attempt)
    raise OllamaError(
        f"Ollama {operation} failed after {attempts} attempts: {last_error}. "
        "Check that Ollama is running and the model is pulled."
    ) from last_error


QUERY_EMBED_PREFIX = (
    "Instruct: Given a user question, retrieve relevant document passages that answer the question.\n"
    "Query: "
)


def format_query_for_embedding(query: str) -> str:
    """Prefix a search query once. Document text must not pass through this function."""
    text = query.strip()
    if text.startswith(QUERY_EMBED_PREFIX):
        return text
    return f"{QUERY_EMBED_PREFIX}{text}"


class OllamaEmbedder:
    """Batched client for Ollama's `/api/embed` endpoint."""

    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        self._settings = settings
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=_timeout(settings))

    @property
    def model(self) -> str:
        return self._settings.embedding_model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        vectors = self._embed([format_query_for_embedding(text)])
        return vectors[0]

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        batch_size = self._settings.embed_batch_size
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            vectors.extend(self._embed_batch(batch))
        return vectors

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        payload = {
            "model": self._settings.embedding_model,
            "input": texts,
            "truncate": True,
        }
        if self._settings.embedding_num_gpu is not None:
            payload["options"] = {"num_gpu": self._settings.embedding_num_gpu}
        data = post_ollama_json(
            self._client,
            f"{self._settings.ollama_url}/api/embed",
            payload,
            retries=self._settings.ollama_max_retries,
            backoff_seconds=self._settings.ollama_retry_backoff_seconds,
            operation="embedding",
        )
        returned_model = str(data.get("model") or "")
        if returned_model and not _same_model(returned_model, self._settings.embedding_model):
            logger.warning(
                "Ollama embedded with model %s, expected %s",
                returned_model,
                self._settings.embedding_model,
            )
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise OllamaError(
                "Ollama embedding response did not contain one vector per input text"
            )
        parsed: list[list[float]] = []
        width: int | None = None
        for embedding in embeddings:
            if not isinstance(embedding, list) or not embedding:
                raise OllamaError("Ollama returned an empty embedding vector")
            vector = [float(value) for value in embedding]
            if width is None:
                width = len(vector)
            elif len(vector) != width:
                raise OllamaError("Ollama returned embedding vectors with different dimensions")
            parsed.append(vector)
        return parsed


def _timeout(settings: Settings) -> httpx.Timeout:
    return httpx.Timeout(
        connect=10.0,
        read=settings.ollama_timeout_seconds,
        write=60.0,
        pool=10.0,
    )


def _sleep_before_retry(backoff_seconds: float, attempt: int) -> None:
    delay = backoff_seconds * (2 ** (attempt - 1))
    if delay > 0:
        time.sleep(delay)


def _response_error(response: httpx.Response) -> str:
    return _error_text(response.text) or response.text[:500]


def _error_text(raw: str) -> str:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return ""
    if isinstance(payload, dict) and payload.get("error"):
        return str(payload["error"])
    return ""


def _same_model(returned: str, expected: str) -> bool:
    returned_name = returned.split(":", 1)[0]
    expected_name = expected.split(":", 1)[0]
    return returned == expected or returned.startswith(expected) or returned_name == expected_name
