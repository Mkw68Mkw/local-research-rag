"""FastAPI application: direct RAG routes and an OpenAI-compatible chat API."""

from __future__ import annotations

import json
import logging
import secrets
import time
from contextlib import asynccontextmanager
from typing import Annotated, Any, Iterator
from uuid import uuid4

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings, configure_logging, load_settings
from app.embeddings import Embedder, OllamaEmbedder, OllamaError
from app.generation import (
    Generator,
    RagAnswer,
    answer_from_hits,
    build_generator,
    format_sources_block,
)
from app.ingestion import count_tokens
from app.retrieval import log_retrieval_debug, retrieval_query_from_user_turns, retrieve
from app.vectorstore import IncompatibleCollectionError, VectorStore

logger = logging.getLogger(__name__)

DISTANCE_NOTE = (
    "similarity is 1 minus Chroma cosine distance, clamped to the range 0 to 1. "
    "It is not a calibrated confidence score."
)

_default_app: FastAPI | None = None


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=50)


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=50)


class HitModel(BaseModel):
    chunk_id: str
    text: str
    filename: str
    source_path: str
    page: int
    page_end: int
    distance: float
    similarity: float = Field(description=DISTANCE_NOTE)
    document_title: str = ""


class QueryResponse(BaseModel):
    answer: str
    hits: list[HitModel]
    note: str = DISTANCE_NOTE


class RetrieveResponse(BaseModel):
    hits: list[HitModel]
    note: str = DISTANCE_NOTE


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str
    content: Any = None


class ChatCompletionRequest(BaseModel):
    """Subset of the OpenAI chat completions request. Extra fields are ignored."""

    model_config = ConfigDict(extra="ignore")

    model: str = "zhaw-rag"
    messages: list[ChatMessage]
    stream: bool = False
    temperature: float | None = None


def create_app(
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    generator: Generator | None = None,
    store: VectorStore | None = None,
) -> FastAPI:
    """Build the API. Tests can inject fakes; the server uses local Ollama and Chroma."""
    settings = settings or load_settings()
    embedder = embedder or OllamaEmbedder(settings)
    generator = generator or build_generator(settings)
    store = store or VectorStore.open(settings)
    generation_model = (
        settings.openai_model if settings.generation_provider == "openai" else settings.chat_model
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging(settings.log_level)
        logger.info(
            "RAG API ready public_model=%s provider=%s model=%s embedding_model=%s",
            settings.rag_model_name,
            settings.generation_provider,
            generation_model,
            settings.embedding_model,
        )
        yield
        _close(embedder)
        _close(generator)

    app = FastAPI(
        title="Local Research RAG",
        version="0.1.0",
        description=(
            "Indexes local research PDFs and answers through a grounded RAG pipeline. "
            "The OpenAI-compatible routes are intended for Open WebUI."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = settings
    app.state.embedder = embedder
    app.state.generator = generator
    app.state.store = store

    def resolve_top_k(requested: int | None) -> int:
        return requested if requested is not None else settings.top_k

    def run_rag(
        question: str,
        *,
        retrieval_text: str | None = None,
        history: list[dict[str, str]] | None = None,
        retrieval_history: list[str] | None = None,
        top_k: int | None = None,
        stream: bool = False,
    ) -> RagAnswer:
        cleaned = question.strip()
        if not cleaned:
            raise HTTPException(status_code=400, detail="Question is empty")
        try:
            hits = retrieve(
                (retrieval_text or cleaned).strip(),
                store,
                embedder,
                resolve_top_k(top_k),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        logger.info("Retrieved %s chunk(s) for a %s-character question", len(hits), len(cleaned))
        if settings.debug_retrieval:
            log_retrieval_debug(
                original_query=cleaned,
                retrieval_query=(retrieval_text or cleaned).strip(),
                retrieval_history=list(retrieval_history or []),
                configured_top_k=settings.top_k,
                hits=hits,
                source_context=format_sources_block(hits) if hits else "",
            )
        return answer_from_hits(cleaned, hits, generator, history, stream=stream)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "ollama_reachable": ollama_reachable(settings.ollama_url),
            "chat_model": settings.chat_model,
            "embedding_model": settings.embedding_model,
            "rag_model": settings.rag_model_name,
            "indexed_chunks": store.count(),
        }

    @app.post("/rag/query", response_model=QueryResponse)
    def rag_query(body: QueryRequest, _: Annotated[None, Depends(verify_api_key)]) -> QueryResponse:
        result = run_rag(body.question, top_k=body.top_k, stream=False)
        return QueryResponse(answer=result.text, hits=[_hit_model(hit) for hit in result.hits])

    @app.post("/rag/retrieve", response_model=RetrieveResponse)
    def rag_retrieve(
        body: RetrieveRequest,
        _: Annotated[None, Depends(verify_api_key)],
    ) -> RetrieveResponse:
        try:
            hits = retrieve(body.query.strip(), store, embedder, resolve_top_k(body.top_k))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return RetrieveResponse(hits=[_hit_model(hit) for hit in hits])

    @app.get("/v1/models")
    def list_models(_: Annotated[None, Depends(verify_api_key)]) -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": settings.rag_model_name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "local",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(
        body: ChatCompletionRequest,
        _: Annotated[None, Depends(verify_api_key)],
    ):
        user_turns = _user_turns(body.messages)
        if not user_turns:
            raise HTTPException(status_code=400, detail="No user message to answer")
        question = user_turns[-1]
        try:
            retrieval_text = retrieval_query_from_user_turns(user_turns)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        history = _prior_history(body.messages, settings.history_messages)
        retrieval_history = user_turns[-2:-1] if retrieval_text != question and len(user_turns) >= 2 else []
        if body.model and body.model != settings.rag_model_name:
            logger.info(
                "Chat request asked for model %s; answering with the RAG pipeline as %s",
                body.model,
                settings.rag_model_name,
            )
        result = run_rag(
            question,
            retrieval_text=retrieval_text,
            history=history,
            retrieval_history=retrieval_history,
            stream=body.stream,
        )
        response_model = body.model or settings.rag_model_name
        prompt_tokens = count_tokens(question) + sum(count_tokens(hit.text) for hit in result.hits)
        completion_tokens = count_tokens(result.text)
        if body.stream:
            return StreamingResponse(
                iter_sse(response_model, result.text, prompt_tokens, completion_tokens),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return _completion(response_model, result.text, prompt_tokens, completion_tokens)

    @app.exception_handler(OllamaError)
    async def handle_ollama_error(_request, exc: OllamaError) -> JSONResponse:
        logger.error("Ollama request failed: %s", exc)
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @app.exception_handler(IncompatibleCollectionError)
    async def handle_collection_error(_request, exc: IncompatibleCollectionError) -> JSONResponse:
        logger.error("Vector collection is incompatible: %s", exc)
        return JSONResponse(status_code=500, content={"detail": str(exc)})

    return app


def verify_api_key(request: Request) -> None:
    """Require the configured bearer token. An empty API_KEY disables the check."""
    expected = request.app.state.settings.api_key
    if not expected:
        return
    authorization = request.headers.get("authorization", "")
    scheme, _, provided = authorization.partition(" ")
    if scheme.lower() != "bearer" or not provided or not secrets.compare_digest(provided.strip(), expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )


def ollama_reachable(base_url: str, timeout: float = 2.0) -> bool:
    """Return whether Ollama answers `/api/tags`. Failures stay in the health payload."""
    try:
        response = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
    except httpx.HTTPError:
        return False
    return response.status_code == 200


def message_text(content: Any) -> str:
    """Read plain text from an OpenAI string or multipart content payload."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if text:
                    parts.append(str(text))
        return "\n".join(parts)
    return str(content)


def _user_turns(messages: list[ChatMessage]) -> list[str]:
    turns: list[str] = []
    for message in messages:
        if message.role != "user":
            continue
        text = message_text(message.content).strip()
        if text:
            turns.append(text)
    return turns


def _prior_history(messages: list[ChatMessage], limit: int) -> list[dict[str, str]]:
    last_user_index = None
    for index, message in enumerate(messages):
        if message.role == "user" and message_text(message.content).strip():
            last_user_index = index
    if last_user_index is None:
        return []
    history: list[dict[str, str]] = []
    for message in messages[:last_user_index]:
        if message.role not in {"user", "assistant"}:
            continue
        text = message_text(message.content).strip()
        if text:
            history.append({"role": message.role, "content": text})
    if limit < 1:
        return []
    return history[-limit:]


def _hit_model(hit) -> HitModel:
    return HitModel(
        chunk_id=hit.chunk_id,
        text=hit.text,
        filename=hit.filename,
        source_path=hit.source_path,
        page=hit.page,
        page_end=hit.page_end,
        distance=hit.distance,
        similarity=hit.similarity,
        document_title=hit.document_title,
    )


def _completion(model: str, content: str, prompt_tokens: int, completion_tokens: int) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def iter_sse(model: str, content: str, prompt_tokens: int, completion_tokens: int) -> Iterator[str]:
    """Emit OpenAI chat completion chunks for an already grounded answer."""
    completion_id = f"chatcmpl-{uuid4().hex}"
    created = int(time.time())

    def event(payload: dict[str, Any]) -> str:
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    def chunk(delta: dict[str, Any], finish_reason: str | None, usage: dict[str, int] | None = None) -> dict:
        payload: dict[str, Any] = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        if usage is not None:
            payload["usage"] = usage
        return payload

    yield event(chunk({"role": "assistant"}, None))
    for start in range(0, len(content), 48):
        yield event(chunk({"content": content[start : start + 48]}, None))
    yield event(
        chunk(
            {},
            "stop",
            {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        )
    )
    yield "data: [DONE]\n\n"


def _close(resource: object) -> None:
    close = getattr(resource, "close", None)
    if callable(close):
        close()


def __getattr__(name: str):
    """Create the default app on first use so imports and tests stay side-effect free."""
    if name == "app":
        global _default_app
        if _default_app is None:
            _default_app = create_app()
        return _default_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    import uvicorn

    configured = load_settings()
    uvicorn.run(
        "app.main:app",
        host=configured.host,
        port=configured.port,
        reload=False,
    )
