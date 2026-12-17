"""Temporary diagnostic for the IT-support hours question.

Retrieves once, then repeats four context variants with the same system prompt
and inference parameters. Prints raw answers and scores 9 hours against answers
that describe availability as working time. Does not write conversation data.
"""

from __future__ import annotations

import re
import sys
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

QUESTION = "Wie viele Stunden pro Tag ist der IT-Support erreichbar?"
RUNS = 5
IT_SENTENCE = "Der IT-Support ist montags bis freitags von 08:00 bis 17:00 Uhr erreichbar."
WEEKLY_SENTENCE = "Die wöchentliche Arbeitszeit beträgt 40 Stunden."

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

    relevant = [hit for hit in hits if IT_SENTENCE in hit.text]
    if len(relevant) != 1:
        print(
            f"Expected one retrieved chunk containing the IT-support sentence, found {len(relevant)}.",
            flush=True,
        )
        client.close()
        return 1
    source = relevant[0]
    if WEEKLY_SENTENCE not in source.text:
        print("The weekly working-hours sentence is not in the relevant chunk.", flush=True)
        client.close()
        return 1

    without_weekly = replace(source, text=_without_sentence(source.text, WEEKLY_SENTENCE))
    sentence_only = replace(source, text=IT_SENTENCE)
    configs = [
        ("original_chunks", hits),
        ("relevant_document", [source]),
        ("without_weekly_hours", [without_weekly]),
        ("it_support_sentence", [sentence_only]),
    ]

    print(
        f"model={settings.chat_model} temperature={settings.temperature} "
        f"num_ctx={settings.num_ctx} think=false",
        flush=True,
    )
    print(f"question={QUESTION}", flush=True)
    print(f"retrieved={len(hits)} top_k={settings.top_k}", flush=True)
    for index, hit in enumerate(hits, start=1):
        print(
            f"  [{index}] {hit.filename} page {hit.page}-{hit.page_end} distance={hit.distance:.4f}",
            flush=True,
        )
    print(flush=True)

    totals: list[tuple[str, int, int]] = []
    for name, variant in configs:
        print(f"===== {name} runs={RUNS} chars={_source_chars(variant)} =====", flush=True)
        numerical_ok = 0
        semantic_ok = 0
        for run in range(1, RUNS + 1):
            print(f"Requesting {name} run {run}/{RUNS}...", flush=True)
            content = _generate(client, settings, variant)
            numbers = _numerically_correct(content)
            meaning = _semantically_correct(content)
            numerical_ok += int(numbers)
            semantic_ok += int(meaning)
            print(f"--- {name} run {run} numerical={'ok' if numbers else 'fail'} semantic={'ok' if meaning else 'fail'} ---")
            print("CONTENT:")
            print(content)
            print(flush=True)
        totals.append((name, numerical_ok, semantic_ok))

    print("===== summary =====", flush=True)
    for name, numerical_ok, semantic_ok in totals:
        print(
            f"{name}: numerical {numerical_ok}/{RUNS}, semantic {semantic_ok}/{RUNS}",
            flush=True,
        )
    client.close()
    return 0


def _without_sentence(text: str, sentence: str) -> str:
    updated = text.replace(sentence, "")
    updated = re.sub(r"\n{3,}", "\n\n", updated).strip()
    return updated


def _source_chars(hits: list[RetrievedChunk]) -> int:
    return sum(len(hit.text) for hit in hits)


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
