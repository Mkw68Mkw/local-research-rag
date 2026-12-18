"""Temporary diagnostic for IT-support context noise after title enrichment.

Retrieves once, then scores ten answers for four views of those chunks.
Does not rewrite the index or write conversation data.
"""

from __future__ import annotations

import re
import sys
import time
from dataclasses import replace
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import load_settings
from app.embeddings import OllamaEmbedder, post_ollama_json
from app.generation import build_chat_messages
from app.retrieval import RetrievedChunk, retrieve
from app.vectorstore import VectorStore

QUESTION = "Wie viele Stunden pro Tag ist der IT-Support der Test AG erreichbar?"
RUNS = 10

_NINE_HOURS = re.compile(r"\b(?:9|neun)\s*Stunden\b", re.IGNORECASE)
_EIGHT_HOURS = re.compile(r"\b(?:8|acht)\s*Stunden\b", re.IGNORECASE)
_WORKING_TIME = re.compile(
    r"\b(?:Arbeitszeit|Arbeitsstunden|arbeiten|arbeitet|working time|working hours)\b",
    re.IGNORECASE,
)
_NEGATION = re.compile(r"\b(?:nicht|keine|kein)\b", re.IGNORECASE)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    settings = load_settings()
    embedder = OllamaEmbedder(settings)
    timeout = httpx.Timeout(
        connect=10.0,
        read=settings.ollama_timeout_seconds,
        write=60.0,
        pool=10.0,
    )
    client = httpx.Client(timeout=timeout)
    print("Retrieving sources...", flush=True)
    try:
        store = VectorStore.open(settings)
        hits = retrieve(QUESTION, store, embedder, settings.top_k)
    finally:
        embedder.close()

    if not hits:
        print("No chunks retrieved.", flush=True)
        client.close()
        return 1

    working = [hit for hit in hits if _is_working_hours(hit)]
    support = [hit for hit in hits if _is_it_support(hit)]
    if len(working) != 1 or len(support) != 1:
        print(
            f"Expected one working-hours chunk and one IT-support chunk, "
            f"found {len(working)} and {len(support)}.",
            flush=True,
        )
        _print_hits(hits)
        client.close()
        return 1

    support_hit = support[0]
    variants = [
        ("all_retrieved", hits),
        ("without_working_hours", [hit for hit in hits if hit is not working[0]]),
        ("it_support_with_title", [support_hit]),
        ("it_support_without_title", [replace(support_hit, document_title="")]),
    ]

    print(
        f"model={settings.chat_model} temperature={settings.temperature} "
        f"num_ctx={settings.num_ctx} think=false",
        flush=True,
    )
    print(f"question={QUESTION}", flush=True)
    print(f"retrieved={len(hits)} top_k={settings.top_k}", flush=True)
    _print_hits(hits)

    totals: list[tuple[str, int, int, float]] = []
    for name, variant in variants:
        print(f"===== {name} chunks={len(variant)} runs={RUNS} =====", flush=True)
        _print_hits(variant)
        numerical_ok = 0
        semantic_ok = 0
        elapsed = 0.0
        for run in range(1, RUNS + 1):
            print(f"Requesting {name} run {run}/{RUNS}...", flush=True)
            started = time.perf_counter()
            content = _generate(client, settings, variant)
            duration = time.perf_counter() - started
            elapsed += duration
            numbers = _numerically_correct(content)
            meaning = _semantically_correct(content)
            numerical_ok += int(numbers)
            semantic_ok += int(meaning)
            print(
                f"--- {name} run {run} numerical={'ok' if numbers else 'fail'} "
                f"semantic={'ok' if meaning else 'fail'} seconds={duration:.2f} ---"
            )
            print("CONTENT:")
            print(content)
            print(flush=True)
        totals.append((name, numerical_ok, semantic_ok, elapsed / RUNS))

    print("===== summary =====", flush=True)
    for name, numerical_ok, semantic_ok, mean_seconds in totals:
        print(
            f"{name}: numerical {numerical_ok}/{RUNS}, semantic {semantic_ok}/{RUNS}, "
            f"mean_seconds={mean_seconds:.2f}",
            flush=True,
        )
    client.close()
    return 0


def _is_working_hours(hit: RetrievedChunk) -> bool:
    return "40 Stunden" in hit.text or hit.text.startswith("Arbeitszeit")


def _is_it_support(hit: RetrievedChunk) -> bool:
    return "08:00 bis 17:00" in hit.text


def _print_hits(hits: list[RetrievedChunk]) -> None:
    for index, hit in enumerate(hits, start=1):
        print(f"----- chunk {index} -----", flush=True)
        print(f"chunk_id={hit.chunk_id}", flush=True)
        print(f"filename={hit.filename}", flush=True)
        print(f"source_path={hit.source_path}", flush=True)
        print(f"document_title={hit.document_title}", flush=True)
        print(f"page={hit.page} page_end={hit.page_end}", flush=True)
        print(f"distance={hit.distance:.6f} similarity={hit.similarity:.6f}", flush=True)
        print("content:", flush=True)
        print(hit.text, flush=True)
        print(flush=True)


def _generate(client: httpx.Client, settings, hits: list[RetrievedChunk]) -> str:
    messages = build_chat_messages(QUESTION, hits, history=None)
    data = post_ollama_json(
        client,
        f"{settings.ollama_url}/api/chat",
        {
            "model": settings.chat_model,
            "messages": messages,
            "think": False,
            "stream": False,
            "options": {
                "temperature": settings.temperature,
                "num_ctx": settings.num_ctx,
            },
        },
        retries=settings.ollama_max_retries,
        backoff_seconds=settings.ollama_retry_backoff_seconds,
        operation="chat",
    )
    message = data.get("message") if isinstance(data.get("message"), dict) else {}
    return str(message.get("content") or "")


def _affirmed(text: str, pattern: re.Pattern[str]) -> bool:
    return any(not _negated(text, match) for match in pattern.finditer(text))


def _negated(text: str, match: re.Match[str]) -> bool:
    window = text[max(0, match.start() - 40) : match.start()]
    return _NEGATION.search(window) is not None


def _numerically_correct(text: str) -> bool:
    """True when 9 hours is stated and 8 hours is not stated as a fact."""
    return _affirmed(text, _NINE_HOURS) and not _affirmed(text, _EIGHT_HOURS)


def _semantically_correct(text: str) -> bool:
    """True when availability is not described as working time."""
    return not _affirmed(text, _WORKING_TIME)


if __name__ == "__main__":
    raise SystemExit(main())
