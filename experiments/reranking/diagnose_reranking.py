"""Temporary diagnostic for vector retrieval versus llama.cpp reranking.

Retrieves up to 20 candidates per question, reranks them, and prints both
orders. Does not filter by score, call the chat model, or write the index.
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import load_settings
from app.embeddings import OllamaEmbedder
from app.ingestion import embedding_input
from app.retrieval import RetrievedChunk, retrieve
from app.vectorstore import VectorStore

# Same evaluation questions as experiments/relevance_filtering/diagnose_similarity_filtering.py.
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
CANDIDATE_K = 20
COMPARE_K = 5


class RerankError(Exception):
    """Raised when the reranker cannot return one score per candidate."""


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    settings = load_settings()
    reranker_url = os.getenv("RERANKER_URL", "http://127.0.0.1:8082").strip().rstrip("/")
    if not reranker_url:
        print("RERANKER_URL is empty.", flush=True)
        return 1

    embedder = OllamaEmbedder(settings)
    timeout = httpx.Timeout(connect=10.0, read=120.0, write=60.0, pool=10.0)
    client = httpx.Client(timeout=timeout)
    print(
        f"candidate_k={CANDIDATE_K} compare_k={COMPARE_K} "
        f"reranker_url={reranker_url} embedding_model={settings.embedding_model}",
        flush=True,
    )

    summary: list[tuple[str, int, float, float, bool, bool]] = []
    try:
        store = VectorStore.open(settings)
        _check_reranker(client, reranker_url)
        for query in QUERIES:
            print(f"\n======== {query} ========", flush=True)
            print("Retrieving...", flush=True)
            started = time.perf_counter()
            hits = retrieve(query, store, embedder, CANDIDATE_K)
            retrieval_seconds = time.perf_counter() - started
            print(
                f"retrieved={len(hits)} retrieval_seconds={retrieval_seconds:.3f}",
                flush=True,
            )
            if not hits:
                print("No chunks retrieved.", flush=True)
                summary.append((query, 0, retrieval_seconds, 0.0, False, False))
                continue

            print("Reranking...", flush=True)
            started = time.perf_counter()
            scores = rerank(client, reranker_url, query, hits)
            rerank_seconds = time.perf_counter() - started
            print(f"rerank_seconds={rerank_seconds:.3f}", flush=True)

            order = _rerank_order(scores)
            rerank_rank = {index: rank for rank, index in enumerate(order, start=1)}
            _print_candidates(hits, scores, rerank_rank)

            baseline = hits[:COMPARE_K]
            reranked = [hits[index] for index in order[:COMPARE_K]]
            set_changed = {hit.chunk_id for hit in baseline} != {hit.chunk_id for hit in reranked}
            order_changed = [hit.chunk_id for hit in baseline] != [hit.chunk_id for hit in reranked]
            print(f"\n----- vector top-{COMPARE_K} -----", flush=True)
            _print_short(baseline)
            print(f"\n----- reranked top-{COMPARE_K} -----", flush=True)
            _print_short(reranked, scores_by_id=_scores_by_id(hits, scores))
            print(
                f"top{COMPARE_K}_set_changed={_yes_no(set_changed)} "
                f"top{COMPARE_K}_order_changed={_yes_no(order_changed)}",
                flush=True,
            )
            summary.append(
                (query, len(hits), retrieval_seconds, rerank_seconds, set_changed, order_changed)
            )
    except RerankError as exc:
        print(f"Reranker error: {exc}", flush=True)
        return 1
    finally:
        embedder.close()
        client.close()

    _print_summary(summary)
    return 0


def rerank(
    client: httpx.Client,
    reranker_url: str,
    query: str,
    hits: list[RetrievedChunk],
) -> list[float]:
    """Return one relevance score per hit, in the original hit order."""
    documents = [embedding_input(hit.document_title, hit.text) for hit in hits]
    url = f"{reranker_url}/v1/rerank"
    try:
        response = client.post(url, json={"query": query, "documents": documents})
    except httpx.HTTPError as exc:
        raise RerankError(f"request to {url} failed: {exc}") from exc
    if response.status_code != 200:
        body = response.text.strip().replace("\n", " ")
        raise RerankError(f"{url} returned HTTP {response.status_code}: {body[:500]}")
    try:
        payload = response.json()
    except ValueError as exc:
        raise RerankError(f"{url} returned invalid JSON") from exc
    return _scores_from_payload(payload, len(hits))


def _check_reranker(client: httpx.Client, reranker_url: str) -> None:
    url = f"{reranker_url}/health"
    try:
        response = client.get(url)
    except httpx.HTTPError as exc:
        raise RerankError(f"health check {url} failed: {exc}") from exc
    if response.status_code != 200:
        raise RerankError(f"health check {url} returned HTTP {response.status_code}")


def _scores_from_payload(payload: object, expected: int) -> list[float]:
    rows = _result_rows(payload)
    if len(rows) != expected:
        raise RerankError(f"expected {expected} rerank results, got {len(rows)}")

    scores = [math.nan] * expected
    seen: set[int] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise RerankError("rerank result is not an object")
        index = row.get("index")
        if not isinstance(index, int) or isinstance(index, bool) or index < 0 or index >= expected:
            raise RerankError(f"rerank result has invalid index: {index!r}")
        if index in seen:
            raise RerankError(f"rerank result repeats index {index}")
        seen.add(index)
        raw = row.get("relevance_score", row.get("score"))
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
            raise RerankError(f"rerank result {index} has invalid score: {raw!r}")
        scores[index] = float(raw)
    if len(seen) != expected:
        raise RerankError("rerank response is missing one or more candidate indexes")
    return scores


def _result_rows(payload: object) -> list[object]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        return payload["results"]
    raise RerankError("rerank response has neither a results list nor a result array")


def _rerank_order(scores: list[float]) -> list[int]:
    # Equal scores keep the original vector order.
    return sorted(range(len(scores)), key=lambda index: (-scores[index], index))


def _scores_by_id(hits: list[RetrievedChunk], scores: list[float]) -> dict[str, float]:
    return {hit.chunk_id: scores[index] for index, hit in enumerate(hits)}


def _print_candidates(
    hits: list[RetrievedChunk],
    scores: list[float],
    rerank_rank: dict[int, int],
) -> None:
    print("\n----- candidates -----", flush=True)
    for index, hit in enumerate(hits):
        print(
            f"[vector {index + 1} | rerank {rerank_rank[index]}] "
            f"similarity={hit.similarity:.6f} relevance={scores[index]:.6f} "
            f"title={hit.document_title!r} file={hit.filename} page={hit.page}-{hit.page_end}",
            flush=True,
        )
        print(hit.text, flush=True)
        print(flush=True)


def _print_short(hits: list[RetrievedChunk], scores_by_id: dict[str, float] | None = None) -> None:
    for rank, hit in enumerate(hits, start=1):
        score = ""
        if scores_by_id is not None:
            score = f" relevance={scores_by_id[hit.chunk_id]:.6f}"
        print(
            f"  [{rank}] similarity={hit.similarity:.6f}{score} "
            f"title={hit.document_title!r} file={hit.filename}",
            flush=True,
        )


def _print_summary(summary: list[tuple[str, int, float, float, bool, bool]]) -> None:
    print("\n===== summary =====", flush=True)
    if not summary:
        print("queries=0", flush=True)
        return
    retrieval = [row[2] for row in summary]
    reranked = [row[3] for row in summary if row[1] > 0]
    set_changed = sum(1 for row in summary if row[4])
    order_changed = sum(1 for row in summary if row[5])
    print(
        f"queries={len(summary)} "
        f"mean_retrieval_seconds={_mean(retrieval):.3f} "
        f"mean_rerank_seconds={_mean(reranked):.3f} "
        f"top{COMPARE_K}_set_changed={set_changed}/{len(summary)} "
        f"top{COMPARE_K}_order_changed={order_changed}/{len(summary)}",
        flush=True,
    )
    for query, retrieved, retrieval_seconds, rerank_seconds, set_changed_flag, order_changed_flag in summary:
        print(
            f"retrieved={retrieved} retrieval_seconds={retrieval_seconds:.3f} "
            f"rerank_seconds={rerank_seconds:.3f} "
            f"set_changed={_yes_no(set_changed_flag)} "
            f"order_changed={_yes_no(order_changed_flag)} | {query}",
            flush=True,
        )


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


if __name__ == "__main__":
    raise SystemExit(main())
