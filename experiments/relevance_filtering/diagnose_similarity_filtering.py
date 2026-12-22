"""Temporary diagnostic for similarity filters, plus answers for baseline and combined.

Retrieves once per query. Does not write the vector index.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import load_settings
from app.embeddings import OllamaEmbedder, post_ollama_json
from app.generation import build_chat_messages
from app.retrieval import RetrievedChunk, retrieve
from app.vectorstore import VectorStore

QUERIES = [
    "Wie viele Stunden pro Tag ist der IT-Support der Test AG erreichbar?",
    "Vergleiche die Backup-Frequenz von Aurora und Borealis.",
    "Wie hoch sind die Budgets von Aurora und Borealis?",
    "Wer leitet das Projekt Aurora?",
    "Wer leitet das Projekt Atlantis?",
    # Single-document questions.
    "Wie viele Ferientage erhalten Mitarbeitende der Test AG bei einem Vollzeitpensum?",
    "Wie hoch ist die Kilometerentschädigung der Test AG für Geschäftsfahrten mit dem Privatfahrzeug?",
    "Welche Projektnummer hat Aurora?",
    "Wann beginnt das Projekt Aurora?",
    "Ab welchem Betrag braucht eine Bestellung bei Aurora eine Freigabe der Projektleitung?",
    "Wie viele Tage werden Sicherungen bei Aurora aufbewahrt?",
    "Welche Projektnummer hat Borealis?",
    "Bis zu welchem Arbeitstag muss der Projektstatus von Borealis eingereicht werden?",
    # Cross-document comparisons.
    "Welche Beschaffungsfreigabe ist höher, die von Aurora oder die von Borealis?",
    "Wie lange werden Backups bei Aurora und bei Borealis aufbewahrt?",
    "Wann starten die Projekte Aurora und Borealis?",
    "Welche Supportzeiten gelten bei Aurora, und wann ist der IT-Support der Test AG erreichbar?",
    # Paraphrases of facts that are in the documents.
    "An wie vielen Tagen im Jahr haben Vollzeitbeschäftigte der Test AG frei?",
    "Wie oft werden die Projektdaten von Borealis gesichert?",
    "Unter welcher Bezeichnung werden technische Störungen bei Aurora gemeldet?",
    "Was kostet ein Kilometer mit dem privaten Auto bei der Test AG?",
    # Questions the documents do not answer.
    "Wer leitet das Projekt Borealis?",
    "Wie viele Mitarbeitende hat die Test AG?",
    "Wann endet das Projekt Aurora?",
    "Welches Budget hat das Projekt Atlantis?",
]
ANSWER_STRATEGIES = ("baseline", "combined")
RUNS = 1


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
    print(
        f"top_k={settings.top_k} chat_model={settings.chat_model} "
        f"temperature={settings.temperature} num_ctx={settings.num_ctx} think=false",
        flush=True,
    )
    summary: list[tuple[str, str, int, float]] = []
    try:
        store = VectorStore.open(settings)
        for query in QUERIES:
            print(f"\n======== {query} ========", flush=True)
            print("Retrieving...", flush=True)
            hits = retrieve(query, store, embedder, settings.top_k)
            if not hits:
                print("No chunks retrieved.", flush=True)
                continue
            best = max(hit.similarity for hit in hits)
            threshold = max(0.5, best * 0.9)
            print(
                f"retrieved={len(hits)} highest_similarity={best:.6f} "
                f"combined_threshold={threshold:.6f}",
                flush=True,
            )
            grouped = {
                name: [hit for hit in hits if keep(hit)]
                for name, keep in _strategies(best, threshold)
            }
            for name, keep in _strategies(best, threshold):
                retained = grouped[name]
                retained_ids = {hit.chunk_id for hit in retained}
                removed = [hit for hit in hits if hit.chunk_id not in retained_ids]
                print(f"\n----- {name} retained={len(retained)} removed={len(removed)} -----", flush=True)
                _print_group("retained", retained)
                _print_group("removed", removed)
            for name in ANSWER_STRATEGIES:
                retained = grouped[name]
                elapsed = 0.0
                print(f"\n===== answers {name} chunks={len(retained)} runs={RUNS} =====", flush=True)
                for run in range(1, RUNS + 1):
                    print(f"Requesting {name} run {run}/{RUNS}...", flush=True)
                    started = time.perf_counter()
                    content = _generate(client, settings, query, retained)
                    duration = time.perf_counter() - started
                    elapsed += duration
                    print(f"--- {name} run {run} seconds={duration:.2f} ---")
                    print(content)
                    print(flush=True)
                summary.append((query, name, len(retained), elapsed / RUNS))
    finally:
        embedder.close()
        client.close()

    print("\n===== summary =====", flush=True)
    for query, name, retained, mean_seconds in summary:
        print(
            f"{name} retained={retained} mean_seconds={mean_seconds:.2f} | {query}",
            flush=True,
        )
    return 0


def _strategies(best: float, threshold: float) -> list[tuple[str, object]]:
    return [
        ("baseline", lambda hit: True),
        ("absolute_0.5", lambda hit: hit.similarity >= 0.5),
        ("absolute_0.6", lambda hit: hit.similarity >= 0.6),
        ("absolute_0.7", lambda hit: hit.similarity >= 0.7),
        ("relative_70", lambda hit: hit.similarity >= 0.70 * best),
        ("relative_80", lambda hit: hit.similarity >= 0.80 * best),
        ("relative_90", lambda hit: hit.similarity >= 0.90 * best),
        ("combined", lambda hit: hit.similarity >= threshold),
    ]


def _print_group(label: str, hits: list[RetrievedChunk]) -> None:
    print(f"{label}:", flush=True)
    if not hits:
        print("  (none)", flush=True)
        return
    for index, hit in enumerate(hits, start=1):
        print(
            f"  [{index}] similarity={hit.similarity:.6f} distance={hit.distance:.6f} "
            f"title={hit.document_title!r} file={hit.filename} page={hit.page}-{hit.page_end}",
            flush=True,
        )
        print(hit.text, flush=True)
        print(flush=True)


def _generate(client: httpx.Client, settings, question: str, hits: list[RetrievedChunk]) -> str:
    messages = build_chat_messages(question, hits, history=None)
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


if __name__ == "__main__":
    raise SystemExit(main())
