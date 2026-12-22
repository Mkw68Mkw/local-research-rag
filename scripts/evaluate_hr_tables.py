"""Evaluate vacation-table questions against the current HR index.

Runs the production retrieval and generation path. Does not write the index,
change prompts, or treat answer quality as a retrieval metric.

Question 5 continues the conversation from question 4. Question 6 is run once
alone and once after questions 4 and 5. Every other question is isolated.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings, load_settings
from app.embeddings import OllamaEmbedder, OllamaError
from app.generation import answer_from_hits, build_generator, cited_source_numbers, format_sources_block
from app.main import ChatMessage, _prior_history
from app.retrieval import RetrievedChunk, retrieval_query_from_user_turns, retrieve
from app.vectorstore import SCHEMA_VERSION, IncompatibleCollectionError, VectorStore

OUTPUT_ROOT = ROOT / "evaluations" / "hr_tables"
SOURCE = "Kap. 7.3 Ferien, S. 25–26"

THREE_PERSON_QUESTION = (
    "Drei Mitarbeitende der ZHAW haben folgende Ausgangslage:\n"
    "\n"
    "- Person A ist 20 Jahre alt, wird am 31. Dezember dieses Jahres 21 und arbeitet zu 100 %.\n"
    "- Person B ist 49 Jahre alt, wird am 31. Dezember dieses Jahres 50 und arbeitet zu 80 %.\n"
    "- Person C ist 59 Jahre alt, wird am 31. Dezember dieses Jahres 60 und arbeitet zu 60 %.\n"
    "\n"
    "Alle drei sind keine Lernenden.\n"
    "\n"
    "Gehe davon aus, dass die Ferienstunden proportional zum Beschäftigungsgrad berechnet werden.\n"
    "\n"
    "Wie viele Ferienstunden stehen jeder Person im aktuellen Kalenderjahr zu? "
    "Berechne anschliessend die Differenz zwischen dem höchsten und dem niedrigsten "
    "individuellen Ferienanspruch in Stunden. Begründe, weshalb das genaue Geburtsdatum "
    "innerhalb des Kalenderjahres keine Rolle spielt."
)


@dataclass(frozen=True)
class TableCase:
    case_id: str
    question: str
    expected_answer: str
    expected_source: str
    prior_case_ids: tuple[str, ...]
    # A retrieved chunk is relevant when it contains any of these table phrases.
    relevant_markers: tuple[str, ...]
    # Evidence is complete when one retrieved chunk contains every marker of a group.
    evidence_groups: tuple[tuple[str, ...], ...]
    # Computed figures that are not printed in the handbook. Presence is a signal only.
    automatic_figures: tuple[tuple[str, ...], ...] = ()


CASES: tuple[TableCase, ...] = (
    TableCase(
        "T01",
        "Wie viele Ferientage hat ein 35-jähriger Mitarbeiter bei 100 %?",
        "25 Tage (210.0 Stunden). Mit 35 Jahren gilt die Zeile ab dem Kalenderjahr, "
        "in dem das 21. Altersjahr vollendet wird, und noch nicht die Zeile ab 50.",
        SOURCE,
        (),
        ("21. Altersjahr", "210.0"),
        (("21. Altersjahr", "210.0"),),
    ),
    TableCase(
        "T02",
        "Ich bin 19 Jahre alt und werde dieses Jahr 20. Wie viele Ferienstunden stehen mir bei 100 % zu?",
        "226.8 Stunden (27 Tage). Massgebend ist das Kalenderjahr, in dem das 20. Altersjahr "
        "vollendet wird, nicht das Datum des Geburtstags.",
        SOURCE,
        (),
        ("20. Altersjahr", "226.8"),
        (("20. Altersjahr", "226.8"),),
    ),
    TableCase(
        "T03",
        "Ich bin 49 Jahre alt und werde erst am 31. Dezember dieses Jahres 50. "
        "Wie viele Ferientage habe ich dieses Jahr bei 100 %?",
        "27 Tage (226.8 Stunden). Der höhere Anspruch gilt ab Beginn des Kalenderjahres, "
        "in dem das 50. Altersjahr vollendet wird, auch wenn der Geburtstag auf den 31. Dezember fällt.",
        SOURCE,
        (),
        ("50. Altersjahr", "226.8"),
        (("50. Altersjahr", "226.8"),),
    ),
    TableCase(
        "T04",
        "Ich bin 22 Jahre alt, aber noch Lernender. Wie viele Ferientage stehen mir bei 100 % zu?",
        "27 Tage (226.8 Stunden). Lernende stehen in derselben Tabellenzeile wie Personen "
        "bis und mit dem Kalenderjahr des 20. Altersjahres.",
        SOURCE,
        (),
        ("den Lernenden",),
        (("den Lernenden", "226.8"),),
    ),
    TableCase(
        "T05",
        "Wo steht, dass ich als Lernender auch über 20 noch 27 Tage erhalte?",
        "In der Ferientabelle von Kapitel 7.3, Seiten 25–26, Zeile "
        "«Bis und mit dem Kalenderjahr, in dem das 20. Altersjahr vollendet wird sowie den Lernenden».",
        SOURCE,
        ("T04",),
        ("den Lernenden",),
        (("den Lernenden",),),
    ),
    TableCase(
        "T06",
        "Erkläre die Tabelle in Kapitel 7.3.",
        "Die Tabelle gilt bei 100 %: bis und mit dem Kalenderjahr des 20. Altersjahres sowie "
        "für Lernende 27 Tage / 226.8 Stunden; ab dem Kalenderjahr des 21. Altersjahres "
        "25 Tage / 210.0 Stunden; ab dem Kalenderjahr des 50. Altersjahres 27 Tage / 226.8 Stunden; "
        "ab dem Kalenderjahr des 60. Altersjahres 32 Tage / 268.8 Stunden.",
        SOURCE,
        (),
        ("20. Altersjahr", "21. Altersjahr", "50. Altersjahr", "60. Altersjahr", "den Lernenden"),
        (
            ("20. Altersjahr",),
            ("21. Altersjahr",),
            ("50. Altersjahr",),
            ("60. Altersjahr",),
        ),
    ),
    TableCase(
        "T06-follow-up",
        "Erkläre die Tabelle in Kapitel 7.3.",
        "Die Tabelle gilt bei 100 %: bis und mit dem Kalenderjahr des 20. Altersjahres sowie "
        "für Lernende 27 Tage / 226.8 Stunden; ab dem Kalenderjahr des 21. Altersjahres "
        "25 Tage / 210.0 Stunden; ab dem Kalenderjahr des 50. Altersjahres 27 Tage / 226.8 Stunden; "
        "ab dem Kalenderjahr des 60. Altersjahres 32 Tage / 268.8 Stunden. "
        "Dieser Lauf ist die Fortsetzung nach T04 und T05.",
        SOURCE,
        ("T04", "T05"),
        ("20. Altersjahr", "21. Altersjahr", "50. Altersjahr", "60. Altersjahr", "den Lernenden"),
        (
            ("20. Altersjahr",),
            ("21. Altersjahr",),
            ("50. Altersjahr",),
            ("60. Altersjahr",),
        ),
    ),
    TableCase(
        "T07",
        "Ich werde dieses Jahr 60 und arbeite zu 80 %. Wie viele Ferienstunden stehen mir zu? "
        "Gehe von einer proportionalen Berechnung aus.",
        "Bei 100 % nennt die Tabelle ab dem Kalenderjahr des 60. Altersjahres 268.8 Stunden "
        "(32 Tage). Die proportionale Annahme für 80 % ergibt 215.04 Stunden (25.6 Tage). "
        "Das Handbuch selbst weist die Tabelle nur für 100 % aus.",
        SOURCE,
        (),
        ("60. Altersjahr", "268.8"),
        (("60. Altersjahr", "268.8"),),
        (("215.04", "215,04"),),
    ),
    TableCase(
        "T08",
        "Wie viele zusätzliche Ferienstunden erhalte ich bei 100 %, wenn ich dieses Jahr 60 statt 50 werde?",
        "42 Stunden (268.8 minus 226.8), entsprechend 5 zusätzlichen Tagen (32 minus 27).",
        SOURCE,
        (),
        ("50. Altersjahr", "60. Altersjahr", "226.8", "268.8"),
        (("50. Altersjahr", "226.8"), ("60. Altersjahr", "268.8")),
    ),
    TableCase(
        "T09",
        "Ich werde am 31. Dezember 21. Habe ich bis zu meinem Geburtstag noch Anspruch auf "
        "27 Ferientage, wenn ich kein Lernender bin?",
        "Nein. Ab Beginn des Kalenderjahres, in dem das 21. Altersjahr vollendet wird, "
        "gelten 25 Tage (210.0 Stunden) bei 100 %, nicht 27 Tage bis zum Geburtstag.",
        SOURCE,
        (),
        ("21. Altersjahr", "210.0"),
        (("21. Altersjahr", "210.0"),),
    ),
    TableCase(
        "T10",
        THREE_PERSON_QUESTION,
        "Person A: 210.0 Stunden. Ab Beginn des Kalenderjahres, in dem das 21. Altersjahr "
        "vollendet wird, gelten 210.0 Stunden bei 100 %. "
        "Person B: 181.44 Stunden. Ab Beginn des Kalenderjahres des 50. Altersjahres gelten "
        "226.8 Stunden bei 100 %; proportional bei 80 % sind das 181.44 Stunden. "
        "Person C: 161.28 Stunden. Ab Beginn des Kalenderjahres des 60. Altersjahres gelten "
        "268.8 Stunden bei 100 %; proportional bei 60 % sind das 161.28 Stunden. "
        "Differenz zwischen dem höchsten und dem niedrigsten Anspruch: 48.72 Stunden (210.0 minus 161.28). "
        "Die Schwellen gelten ab Beginn des Kalenderjahres, in dem das jeweilige Altersjahr "
        "vollendet wird; der 31. Dezember ändert den Anspruch nicht.",
        SOURCE,
        (),
        ("21. Altersjahr", "50. Altersjahr", "60. Altersjahr", "210.0", "226.8", "268.8"),
        (
            ("21. Altersjahr", "210.0"),
            ("50. Altersjahr", "226.8"),
            ("60. Altersjahr", "268.8"),
        ),
        (("181.44", "181,44"), ("161.28", "161,28"), ("48.72", "48,72")),
    ),
)
CASES_BY_ID = {case.case_id: case for case in CASES}


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    args = _parse_args()
    output_dir = Path(args.output_dir) if args.output_dir else _default_output_dir()
    json_path = output_dir / "evaluation.json"
    markdown_path = output_dir / "evaluation.md"
    if json_path.exists() or markdown_path.exists():
        print(f"error: refusing to overwrite existing evaluation: {output_dir}", flush=True)
        return 1

    settings = load_settings()
    embedder = OllamaEmbedder(settings)
    generator = build_generator(settings)
    started_at = datetime.now(timezone.utc)
    run_started = time.perf_counter()
    results: list[dict] = []
    answers: dict[str, str] = {}

    try:
        store = VectorStore.open(settings)
        indexed_chunks = store.count()
        config = _run_config(settings, store, indexed_chunks, started_at, output_dir)
        _print_header(config, len(CASES))
        if indexed_chunks == 0:
            print("error: the Chroma collection is empty.", flush=True)
            return 1

        for index, case in enumerate(CASES, start=1):
            print(f"\n[{index}/{len(CASES)}] {case.case_id} retrieving...", flush=True)
            record = _evaluate_case(case, answers, store, embedder, generator, settings)
            results.append(record)
            answers[case.case_id] = record.get("generated_answer") or ""
            _print_progress(index, len(CASES), record)
            _write_outputs(json_path, markdown_path, config, results, time.perf_counter() - run_started)
    except (OllamaError, IncompatibleCollectionError, ValueError) as exc:
        print(f"error: {exc}", flush=True)
        return 1
    finally:
        embedder.close()
        generator.close()

    elapsed = time.perf_counter() - run_started
    _write_outputs(json_path, markdown_path, config, results, elapsed)
    summary = _summary(results, elapsed, settings.top_k)
    failed = summary["failed"]
    print("\n===== summary =====", flush=True)
    print(
        f"completed={summary['completed']}/{summary['questions']} failed={failed} "
        f"hit_at_1={summary['retrieval']['hit_at_1']} "
        f"hit_at_k={summary['retrieval']['hit_at_k']} mrr={summary['retrieval']['mrr']}",
        flush=True,
    )
    print(f"json={json_path}", flush=True)
    print(f"markdown={markdown_path}", flush=True)
    return 1 if failed else 0


def conversation_for(case: TableCase, answers: dict[str, str], history_limit: int) -> tuple[list[dict[str, str]], str, list[str]]:
    """Return generation history, the retrieval query, and user turns used for retrieval."""
    messages: list[ChatMessage] = []
    for prior_id in case.prior_case_ids:
        prior = CASES_BY_ID[prior_id]
        messages.append(ChatMessage(role="user", content=prior.question))
        messages.append(ChatMessage(role="assistant", content=answers.get(prior_id, "")))
    messages.append(ChatMessage(role="user", content=case.question))
    user_turns = [message.content.strip() for message in messages if message.role == "user" and message.content.strip()]
    retrieval_query = retrieval_query_from_user_turns(user_turns)
    question = user_turns[-1]
    retrieval_history = user_turns[-2:-1] if retrieval_query != question and len(user_turns) >= 2 else []
    history = _prior_history(messages, history_limit)
    return history, retrieval_query, retrieval_history


def judge_retrieval(case: TableCase, chunks: list[dict]) -> dict:
    """Separate source retrieval from answer correctness."""
    first_rank = None
    relevant_ids: list[str] = []
    for chunk in chunks:
        if _contains_any(chunk["content"], case.relevant_markers):
            relevant_ids.append(chunk["chunk_id"])
            if first_rank is None:
                first_rank = chunk["rank"]
    evidence_complete = all(
        any(_contains_all(chunk["content"], group) for chunk in chunks) for group in case.evidence_groups
    )
    return {
        "expected_source_retrieved": first_rank is not None,
        "first_relevant_rank": first_rank,
        "relevant_chunk_ids": relevant_ids,
        "evidence_complete": evidence_complete,
    }


def retrieval_metrics(records: list[dict], top_k: int) -> dict:
    judged = [record for record in records if not record.get("error")]
    if not judged:
        return {
            "judged": 0,
            "hit_at_1": None,
            "hit_at_k": None,
            "mrr": None,
            "evidence_complete": 0,
            "k": top_k,
        }
    reciprocal = []
    hit_at_1 = 0
    hit_at_k = 0
    for record in judged:
        rank = record.get("first_relevant_rank")
        reciprocal.append(0.0 if not rank else 1.0 / rank)
        if rank is not None and rank <= 1:
            hit_at_1 += 1
        if rank is not None and rank <= top_k:
            hit_at_k += 1
    count = len(judged)
    return {
        "judged": count,
        "k": top_k,
        "hit_at_1": round(hit_at_1 / count, 4),
        "hit_at_k": round(hit_at_k / count, 4),
        "mrr": round(sum(reciprocal) / count, 4),
        "evidence_complete": sum(1 for record in judged if record.get("evidence_complete")),
    }


def _evaluate_case(case, answers, store, embedder, generator, settings: Settings) -> dict:
    history, retrieval_query, retrieval_history = conversation_for(case, answers, settings.history_messages)
    record = {
        "case_id": case.case_id,
        "question": case.question,
        "expected_answer": case.expected_answer,
        "expected_source": case.expected_source,
        "conversation": "follow_up" if case.prior_case_ids else "independent",
        "prior_case_ids": list(case.prior_case_ids),
        "conversation_history": history,
        "retrieval_history": retrieval_history,
        "retrieval_query": retrieval_query,
        "retrieved_chunks": [],
        "source_context": "",
        "generated_answer": "",
        "citations": [],
        "retrieval_seconds": None,
        "generation_seconds": None,
        "total_seconds": None,
        "expected_source_retrieved": False,
        "first_relevant_rank": None,
        "relevant_chunk_ids": [],
        "evidence_complete": False,
        "answer_evaluation": "manual",
        "automatic_answer_signals": _answer_signals("", case.automatic_figures),
        "error": None,
    }
    total_started = time.perf_counter()
    try:
        retrieval_started = time.perf_counter()
        hits = retrieve(retrieval_query, store, embedder, settings.top_k)
        record["retrieval_seconds"] = round(time.perf_counter() - retrieval_started, 4)
        record["retrieved_chunks"] = [_chunk_record(rank, hit) for rank, hit in enumerate(hits, start=1)]
        record["source_context"] = format_sources_block(hits) if hits else ""
        record.update(judge_retrieval(case, record["retrieved_chunks"]))

        generation_started = time.perf_counter()
        answer = answer_from_hits(case.question, hits, generator, history=history or None, stream=False)
        record["generation_seconds"] = round(time.perf_counter() - generation_started, 4)
        record["generated_answer"] = answer.text
        record["citations"] = _citation_records(answer.text, hits)
        record["automatic_answer_signals"] = _answer_signals(answer.text, case.automatic_figures)
    except Exception as exc:
        record["error"] = str(exc)
    record["total_seconds"] = round(time.perf_counter() - total_started, 4)
    return record


def _chunk_record(rank: int, hit: RetrievedChunk) -> dict:
    return {
        "rank": rank,
        "chunk_id": hit.chunk_id,
        "chroma_cosine_distance": hit.distance,
        "similarity_1_minus_distance": hit.similarity,
        "filename": hit.filename,
        "document_title": hit.document_title,
        "page": hit.page,
        "page_end": hit.page_end,
        "content": hit.text,
    }


def _citation_records(answer: str, hits: list[RetrievedChunk]) -> list[dict]:
    records = []
    for number in cited_source_numbers(answer, len(hits)):
        hit = hits[number - 1]
        records.append(
            {
                "number": number,
                "chunk_id": hit.chunk_id,
                "filename": hit.filename,
                "document_title": hit.document_title,
                "page": hit.page,
                "page_end": hit.page_end,
            }
        )
    return records


def _answer_signals(answer: str, groups: tuple[tuple[str, ...], ...]) -> dict:
    if not groups:
        return {"status": "manual", "matched_groups": []}
    matched = []
    for group in groups:
        found = [figure for figure in group if figure in answer]
        matched.append({"expected_any_of": list(group), "matched": found, "present": bool(found)})
    return {
        "status": "figure_presence",
        "passed": all(item["present"] for item in matched),
        "matched_groups": matched,
        "note": "Presence of a computed figure is not an answer-correctness grade.",
    }


def _contains_any(text: str, markers: tuple[str, ...]) -> bool:
    normalized = _normalize(text)
    return any(_normalize(marker) in normalized for marker in markers)


def _contains_all(text: str, markers: tuple[str, ...]) -> bool:
    normalized = _normalize(text)
    return all(_normalize(marker) in normalized for marker in markers)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _run_config(settings: Settings, store: VectorStore, indexed_chunks: int, started_at: datetime, output_dir: Path) -> dict:
    metadata = dict(getattr(store._collection, "metadata", None) or {})
    generation_model = settings.openai_model if settings.generation_provider == "openai" else settings.chat_model
    return {
        "started_at": started_at.isoformat(),
        "output_dir": str(output_dir),
        "schema_version": str(metadata.get("schema_version") or ""),
        "code_schema_version": SCHEMA_VERSION,
        "collection_name": settings.collection_name,
        "indexed_chunks": indexed_chunks,
        "embedding_model": settings.embedding_model,
        "vector_space": str(metadata.get("vector_space") or ""),
        "generation_provider": settings.generation_provider,
        "generation_model": generation_model,
        "top_k": settings.top_k,
        "temperature": settings.temperature,
        "num_ctx": settings.num_ctx,
        "history_messages": settings.history_messages,
        "reranking": False,
        "retrieval": "vector",
        "distance": "Chroma cosine distance; lower is closer",
        "similarity": "1 minus Chroma cosine distance, clamped to 0..1",
        "chunk_size_tokens": settings.chunk_size_tokens,
        "chunk_overlap_tokens": settings.chunk_overlap_tokens,
    }


def _summary(results: list[dict], elapsed: float, top_k: int) -> dict:
    completed = [record for record in results if not record.get("error")]
    return {
        "questions": len(results),
        "completed": len(completed),
        "failed": len(results) - len(completed),
        "total_seconds": round(elapsed, 4),
        "mean_retrieval_seconds": _mean(completed, "retrieval_seconds"),
        "mean_generation_seconds": _mean(completed, "generation_seconds"),
        "retrieval": retrieval_metrics(results, top_k),
        "answer_evaluation": "manual",
        "automatic_answer_signals_passed": sum(
            1
            for record in completed
            if record.get("automatic_answer_signals", {}).get("status") == "figure_presence"
            and record["automatic_answer_signals"].get("passed")
        ),
    }


def _mean(records: list[dict], key: str) -> float | None:
    values = [record[key] for record in records if record.get(key) is not None]
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def _write_outputs(json_path: Path, markdown_path: Path, config: dict, results: list[dict], elapsed: float) -> None:
    payload = {
        "configuration": config,
        "summary": _summary(results, elapsed, config["top_k"]),
        "cases": results,
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(_render_markdown(payload), encoding="utf-8")


def _render_markdown(payload: dict) -> str:
    config = payload["configuration"]
    summary = payload["summary"]
    retrieval = summary["retrieval"]
    lines = [
        "# HR table evaluation",
        "",
        f"- started_at: {config['started_at']}",
        f"- schema_version: {config['schema_version']}",
        f"- collection_name: {config['collection_name']}",
        f"- indexed_chunks: {config['indexed_chunks']}",
        f"- embedding_model: {config['embedding_model']}",
        f"- generation_provider: {config['generation_provider']}",
        f"- generation_model: {config['generation_model']}",
        f"- top_k: {config['top_k']}",
        f"- temperature: {config['temperature']}",
        f"- num_ctx: {config['num_ctx']}",
        f"- history_messages: {config['history_messages']}",
        f"- reranking: {config['reranking']}",
        f"- distance: {config['distance']}",
        f"- similarity: {config['similarity']}",
        "",
        "## Retrieval metrics",
        "",
        "Retrieval correctness is separate from answer correctness. Answers stay manual.",
        f"Hit@K uses the production top-{config['top_k']} list.",
        "",
        f"- judged: {retrieval['judged']}",
        f"- Hit@1: {retrieval['hit_at_1']}",
        f"- Hit@{config['top_k']}: {retrieval['hit_at_k']}",
        f"- MRR: {retrieval['mrr']}",
        f"- evidence_complete: {retrieval['evidence_complete']}/{retrieval['judged']}",
        f"- completed: {summary['completed']}/{summary['questions']}",
        f"- failed: {summary['failed']}",
        f"- total_seconds: {summary['total_seconds']}",
        "",
    ]
    for record in payload["cases"]:
        lines.extend(_render_case(record))
    return "\n".join(lines)


def _render_case(record: dict) -> list[str]:
    lines = [
        f"## {record['case_id']}",
        "",
        f"- conversation: {record['conversation']}",
        f"- prior_case_ids: {', '.join(record['prior_case_ids']) or '(none)'}",
        f"- retrieval_seconds: {record['retrieval_seconds']}",
        f"- generation_seconds: {record['generation_seconds']}",
        f"- total_seconds: {record['total_seconds']}",
        f"- expected_source_retrieved: {record['expected_source_retrieved']}",
        f"- first_relevant_rank: {record['first_relevant_rank']}",
        f"- evidence_complete: {record['evidence_complete']}",
        f"- answer_evaluation: {record['answer_evaluation']}",
        "",
        "### Question",
        "",
        record["question"],
        "",
        "### Expected answer",
        "",
        record["expected_answer"],
        "",
        f"Expected source: {record['expected_source']}",
        "",
        "### Conversation history passed to generation",
        "",
    ]
    if record.get("error"):
        lines.extend([f"error: {record['error']}", ""])
        return lines
    if not record["conversation_history"]:
        lines.append("(none)")
    for item in record["conversation_history"]:
        lines.extend([f"**{item['role']}**", "", item["content"], ""])
    lines.extend(
        [
            "### Effective retrieval query",
            "",
            record["retrieval_query"],
            "",
            "Retrieval history: " + (" | ".join(record["retrieval_history"]) if record["retrieval_history"] else "(none)"),
            "",
            "### Retrieved chunks",
            "",
        ]
    )
    if not record["retrieved_chunks"]:
        lines.append("(none)")
    for chunk in record["retrieved_chunks"]:
        lines.extend(
            [
                (
                    f"#### rank {chunk['rank']} | {chunk['document_title']} | "
                    f"pages {chunk['page']}-{chunk['page_end']}"
                ),
                "",
                f"- chunk_id: {chunk['chunk_id']}",
                f"- chroma_cosine_distance: {chunk['chroma_cosine_distance']}",
                f"- similarity_1_minus_distance: {chunk['similarity_1_minus_distance']}",
                f"- filename: {chunk['filename']}",
                "",
                _fence(chunk["content"]),
                "",
            ]
        )
    lines.extend(
        [
            "### Numbered source context passed to the model",
            "",
            _fence(record["source_context"] or "(none; model not called)"),
            "",
            "### Generated answer",
            "",
            record["generated_answer"],
            "",
            "### Citations",
            "",
        ]
    )
    if not record["citations"]:
        lines.append("(none)")
    for citation in record["citations"]:
        lines.append(
            f"- [{citation['number']}] {citation['filename']} "
            f"pages {citation['page']}-{citation['page_end']} chunk_id={citation['chunk_id']}"
        )
    signals = record["automatic_answer_signals"]
    lines.extend(["", "### Automatic answer signals", "", f"`{json.dumps(signals, ensure_ascii=False)}`", ""])
    return lines


def _fence(text: str) -> str:
    tick = "`"
    while tick in text:
        tick += "`"
    return f"{tick}\n{text}\n{tick}"


def _default_output_dir() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return OUTPUT_ROOT / stamp


def _print_header(config: dict, question_count: int) -> None:
    print(
        "HR table evaluation "
        f"questions={question_count} retrieval={config['retrieval']} "
        f"top_k={config['top_k']} reranking={config['reranking']} "
        f"indexed_chunks={config['indexed_chunks']} schema_version={config['schema_version']}",
        flush=True,
    )
    print(
        f"collection_name={config['collection_name']} "
        f"embedding_model={config['embedding_model']} "
        f"generation_provider={config['generation_provider']} "
        f"generation_model={config['generation_model']} "
        f"temperature={config['temperature']} num_ctx={config['num_ctx']}",
        flush=True,
    )


def _print_progress(index: int, total: int, record: dict) -> None:
    prefix = f"[{index}/{total}] {record['case_id']}"
    if record.get("error"):
        print(f"{prefix} error={record['error']}", flush=True)
        return
    print(
        f"{prefix} retrieved={len(record['retrieved_chunks'])} "
        f"source_retrieved={record['expected_source_retrieved']} "
        f"first_relevant_rank={record['first_relevant_rank']} "
        f"retrieval_seconds={record['retrieval_seconds']:.2f} "
        f"generation_seconds={record['generation_seconds']:.2f}",
        flush=True,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate HR vacation-table questions on the current index.")
    parser.add_argument("--output-dir", default="", help="Directory for evaluation.json and evaluation.md.")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
