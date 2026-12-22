"""Evaluate the current RAG MVP against the HR golden testset.

Runs each question independently through vector retrieval and grounded
generation. Does not write the index, change prompts, or grade answers.

The stored hr_baseline_evaluation.json is the historical run with 102 indexed
chunks. A rerun against the current index and heading pipeline will not
reproduce those results. The script refuses to overwrite that historical file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import load_settings
from app.embeddings import OllamaEmbedder, OllamaError
from app.generation import (
    answer_from_hits,
    build_generator,
    cited_source_numbers,
    format_sources_block,
)
from app.retrieval import RetrievedChunk, log_retrieval_debug, retrieve
from app.vectorstore import IncompatibleCollectionError, VectorStore

DEFAULT_DATASET = ROOT / "tests" / "datasets" / "hr_golden_testset.md"
DEFAULT_JSON = ROOT / "evaluations" / "hr_baseline" / "hr_baseline_evaluation.json"
DEFAULT_TXT = ROOT / "evaluations" / "hr_baseline" / "hr_baseline_evaluation.txt"
EXPECTED_QUESTIONS = 30
EXPECTED_CHUNKS = 102


@dataclass(frozen=True)
class GoldenQuestion:
    question_id: str
    question: str
    expected_answer: str
    source: str


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    args = _parse_args()
    dataset_path = Path(args.dataset)
    json_path = Path(args.json_out)
    txt_path = Path(args.txt_out)
    if json_path.resolve() == DEFAULT_JSON.resolve() and json_path.exists():
        print(f"error: refusing to overwrite historical baseline: {json_path}", flush=True)
        return 1

    try:
        questions = parse_golden_testset(dataset_path)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", flush=True)
        return 1

    settings = load_settings()
    embedder = OllamaEmbedder(settings)
    generator = build_generator(settings)
    started_at = datetime.now(timezone.utc)
    run_started = time.perf_counter()
    results: list[dict] = []

    try:
        store = VectorStore.open(settings)
        indexed_chunks = store.count()
        config = _run_config(settings, dataset_path, indexed_chunks, started_at)
        _print_header(config, len(questions))
        if indexed_chunks == 0:
            print("error: the Chroma collection is empty.", flush=True)
            return 1
        if indexed_chunks != EXPECTED_CHUNKS:
            print(
                f"warning: indexed_chunks={indexed_chunks}, expected {EXPECTED_CHUNKS} "
                "for the HR handbook baseline.",
                flush=True,
            )

        for index, item in enumerate(questions, start=1):
            print(
                f"\n[{index}/{len(questions)}] {item.question_id} retrieving...",
                flush=True,
            )
            record = _evaluate_question(
                item,
                store,
                embedder,
                generator,
                settings.top_k,
                debug_retrieval=settings.debug_retrieval,
            )
            results.append(record)
            _print_progress(index, len(questions), record)
            _write_outputs(json_path, txt_path, config, results, time.perf_counter() - run_started)
    except (OllamaError, IncompatibleCollectionError, ValueError) as exc:
        print(f"error: {exc}", flush=True)
        return 1
    finally:
        embedder.close()
        generator.close()

    elapsed = time.perf_counter() - run_started
    _write_outputs(json_path, txt_path, config, results, elapsed)
    failed = sum(1 for record in results if record.get("error"))
    print("\n===== summary =====", flush=True)
    print(f"completed={len(results) - failed}/{len(questions)} failed={failed}", flush=True)
    print(f"total_seconds={elapsed:.2f}", flush=True)
    print(f"json={json_path}", flush=True)
    print(f"txt={txt_path}", flush=True)
    return 1 if failed else 0


def parse_golden_testset(path: Path) -> list[GoldenQuestion]:
    """Read question rows from the Markdown table in the golden testset."""
    if not path.is_file():
        raise ValueError(f"Golden testset not found: {path}")

    questions: list[GoldenQuestion] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) < 4:
            raise ValueError(f"{path}:{line_number}: expected 4 Markdown table columns")
        question_id, question, expected_answer, source = cells[:4]
        if question_id == "ID" or _is_separator_row(question_id):
            continue
        if not question_id or not question:
            raise ValueError(f"{path}:{line_number}: question id and question are required")
        questions.append(
            GoldenQuestion(
                question_id=question_id,
                question=question,
                expected_answer=expected_answer,
                source=source,
            )
        )

    if len(questions) != EXPECTED_QUESTIONS:
        raise ValueError(
            f"{path} contains {len(questions)} questions, expected {EXPECTED_QUESTIONS}"
        )
    return questions


def _evaluate_question(
    item: GoldenQuestion,
    store: VectorStore,
    embedder: OllamaEmbedder,
    generator,
    top_k: int,
    *,
    debug_retrieval: bool = False,
) -> dict:
    record = {
        "question_id": item.question_id,
        "question": item.question,
        "expected_answer": item.expected_answer,
        "expected_source": item.source,
        "retrieved_chunks": [],
        "generated_answer": "",
        "citations": [],
        "retrieval_seconds": None,
        "generation_seconds": None,
        "total_seconds": None,
        "error": None,
    }
    total_started = time.perf_counter()
    try:
        retrieval_started = time.perf_counter()
        hits = retrieve(item.question, store, embedder, top_k)
        if debug_retrieval:
            log_retrieval_debug(
                original_query=item.question,
                retrieval_query=item.question,
                retrieval_history=[],
                configured_top_k=top_k,
                hits=hits,
                source_context=format_sources_block(hits) if hits else "",
            )
        record["retrieval_seconds"] = round(time.perf_counter() - retrieval_started, 4)
        record["retrieved_chunks"] = [_chunk_record(rank, hit) for rank, hit in enumerate(hits, start=1)]

        generation_started = time.perf_counter()
        answer = answer_from_hits(item.question, hits, generator, history=None, stream=False)
        record["generation_seconds"] = round(time.perf_counter() - generation_started, 4)
        record["generated_answer"] = answer.text
        record["citations"] = _citation_records(answer.text, hits)
    except Exception as exc:
        record["error"] = str(exc)
    record["total_seconds"] = round(time.perf_counter() - total_started, 4)
    return record


def _chunk_record(rank: int, hit: RetrievedChunk) -> dict:
    return {
        "rank": rank,
        "chunk_id": hit.chunk_id,
        "similarity": round(hit.similarity, 6),
        "distance": round(hit.distance, 6),
        "filename": hit.filename,
        "document_title": hit.document_title,
        "page": hit.page,
        "page_end": hit.page_end,
        "content": hit.text,
    }


def _citation_records(answer: str, hits: list[RetrievedChunk]) -> list[dict]:
    records: list[dict] = []
    for number in cited_source_numbers(answer, len(hits)):
        hit = hits[number - 1]
        records.append(
            {
                "number": number,
                "chunk_id": hit.chunk_id,
                "filename": hit.filename,
                "page": hit.page,
                "page_end": hit.page_end,
            }
        )
    return records


def _run_config(settings, dataset_path: Path, indexed_chunks: int, started_at: datetime) -> dict:
    generation_model = (
        settings.openai_model if settings.generation_provider == "openai" else settings.chat_model
    )
    return {
        "started_at": started_at.isoformat(),
        "dataset": str(dataset_path),
        "retrieval": "vector",
        "top_k": settings.top_k,
        "history": False,
        "indexed_chunks": indexed_chunks,
        "collection_name": settings.collection_name,
        "embedding_model": settings.embedding_model,
        "generation_provider": settings.generation_provider,
        "generation_model": generation_model,
        "temperature": settings.temperature,
        "num_ctx": settings.num_ctx,
        "chunk_size_tokens": settings.chunk_size_tokens,
        "chunk_overlap_tokens": settings.chunk_overlap_tokens,
    }


def _print_header(config: dict, question_count: int) -> None:
    print(
        "HR baseline evaluation "
        f"questions={question_count} retrieval={config['retrieval']} "
        f"top_k={config['top_k']} history={config['history']} "
        f"indexed_chunks={config['indexed_chunks']}",
        flush=True,
    )
    print(
        f"embedding_model={config['embedding_model']} "
        f"generation_provider={config['generation_provider']} "
        f"generation_model={config['generation_model']} "
        f"temperature={config['temperature']} num_ctx={config['num_ctx']}",
        flush=True,
    )


def _print_progress(index: int, total: int, record: dict) -> None:
    prefix = f"[{index}/{total}] {record['question_id']}"
    if record.get("error"):
        print(f"{prefix} error={record['error']}", flush=True)
        return
    print(
        f"{prefix} retrieved={len(record['retrieved_chunks'])} "
        f"retrieval_seconds={record['retrieval_seconds']:.2f} "
        f"generation_seconds={record['generation_seconds']:.2f} "
        f"total_seconds={record['total_seconds']:.2f}",
        flush=True,
    )
    print(record["generated_answer"], flush=True)


def _write_outputs(
    json_path: Path,
    txt_path: Path,
    config: dict,
    results: list[dict],
    elapsed: float,
) -> None:
    payload = {
        "configuration": config,
        "summary": _summary(results, elapsed),
        "questions": results,
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    txt_path.write_text(_render_txt(payload), encoding="utf-8")


def _summary(results: list[dict], elapsed: float) -> dict:
    completed = [record for record in results if not record.get("error")]
    return {
        "questions": len(results),
        "completed": len(completed),
        "failed": len(results) - len(completed),
        "total_seconds": round(elapsed, 4),
        "mean_retrieval_seconds": _mean(completed, "retrieval_seconds"),
        "mean_generation_seconds": _mean(completed, "generation_seconds"),
        "mean_total_seconds": _mean(completed, "total_seconds"),
    }


def _mean(records: list[dict], key: str) -> float | None:
    values = [record[key] for record in records if record.get(key) is not None]
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def _render_txt(payload: dict) -> str:
    config = payload["configuration"]
    summary = payload["summary"]
    lines = [
        "HR baseline evaluation",
        f"started_at={config['started_at']}",
        f"dataset={config['dataset']}",
        (
            f"retrieval={config['retrieval']} top_k={config['top_k']} "
            f"history={config['history']} indexed_chunks={config['indexed_chunks']}"
        ),
        (
            f"embedding_model={config['embedding_model']} "
            f"generation_provider={config['generation_provider']} "
            f"generation_model={config['generation_model']} "
            f"temperature={config['temperature']} num_ctx={config['num_ctx']}"
        ),
        (
            f"chunk_size_tokens={config['chunk_size_tokens']} "
            f"chunk_overlap_tokens={config['chunk_overlap_tokens']} "
            f"collection_name={config['collection_name']}"
        ),
        "",
    ]
    for record in payload["questions"]:
        lines.extend(_render_question(record))
    lines.extend(
        [
            "===== summary =====",
            f"completed={summary['completed']}/{summary['questions']} failed={summary['failed']}",
            f"total_seconds={summary['total_seconds']}",
            f"mean_retrieval_seconds={summary['mean_retrieval_seconds']}",
            f"mean_generation_seconds={summary['mean_generation_seconds']}",
            f"mean_total_seconds={summary['mean_total_seconds']}",
            "",
        ]
    )
    return "\n".join(lines)


def _render_question(record: dict) -> list[str]:
    lines = [
        f"======== {record['question_id']} ========",
        f"question: {record['question']}",
        f"expected_answer: {record['expected_answer']}",
        f"expected_source: {record['expected_source']}",
        f"retrieval_seconds: {record['retrieval_seconds']}",
        f"generation_seconds: {record['generation_seconds']}",
        f"total_seconds: {record['total_seconds']}",
        "",
        "----- retrieved chunks -----",
    ]
    if record.get("error"):
        lines.extend([f"error: {record['error']}", ""])
        return lines
    if not record["retrieved_chunks"]:
        lines.append("(none)")
    for chunk in record["retrieved_chunks"]:
        lines.extend(
            [
                (
                    f"[{chunk['rank']}] similarity={chunk['similarity']:.6f} "
                    f"distance={chunk['distance']:.6f} file={chunk['filename']} "
                    f"page={chunk['page']}-{chunk['page_end']} "
                    f"title={chunk['document_title']!r}"
                ),
                f"chunk_id={chunk['chunk_id']}",
                chunk["content"],
                "",
            ]
        )
    lines.extend(["----- generated answer -----", record["generated_answer"], ""])
    lines.append("----- citations -----")
    if not record["citations"]:
        lines.append("(none)")
    for citation in record["citations"]:
        lines.append(
            f"[{citation['number']}] {citation['filename']} "
            f"page={citation['page']}-{citation['page_end']} "
            f"chunk_id={citation['chunk_id']}"
        )
    lines.append("")
    return lines


def _is_separator_row(value: str) -> bool:
    return bool(value) and set(value) <= {"-", ":"}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the HR RAG baseline on the golden testset.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    parser.add_argument("--txt-out", default=str(DEFAULT_TXT))
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
