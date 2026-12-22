"""Checks for the HR table evaluation that do not call a model."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_hr_tables.py"
spec = importlib.util.spec_from_file_location("evaluate_hr_tables", MODULE_PATH)
tables = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules["evaluate_hr_tables"] = tables
spec.loader.exec_module(tables)


def test_table_cases_keep_the_manual_baseline() -> None:
    rows = ("226.8", "210.0", "226.8", "268.8", "20. Altersjahr", "21. Altersjahr", "50. Altersjahr", "60. Altersjahr")
    for case_id in ("T06", "T06-follow-up"):
        answer = tables.CASES_BY_ID[case_id].expected_answer
        for row in rows:
            assert row in answer
    case = tables.CASES_BY_ID["T10"]
    assert case.question == (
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
    for figure in ("210.0", "181.44", "161.28", "48.72"):
        assert figure in case.expected_answer
    assert case.evidence_groups == (
        ("21. Altersjahr", "210.0"),
        ("50. Altersjahr", "226.8"),
        ("60. Altersjahr", "268.8"),
    )
    assert case.automatic_figures == (("181.44", "181,44"), ("161.28", "161,28"), ("48.72", "48,72"))


def test_follow_up_uses_the_production_retrieval_rule() -> None:
    answers = {"T04": "27 Tage.", "T05": "In Kapitel 7.3."}
    history, query, retrieval_history = tables.conversation_for(tables.CASES_BY_ID["T05"], answers, 6)
    assert [item["role"] for item in history] == ["user", "assistant"]
    assert history[0]["content"].startswith("Ich bin 22")
    assert query == tables.CASES_BY_ID["T05"].question
    assert retrieval_history == []

    history, query, retrieval_history = tables.conversation_for(
        tables.CASES_BY_ID["T06-follow-up"],
        answers,
        6,
    )
    assert [item["content"] for item in history] == [
        tables.CASES_BY_ID["T04"].question,
        "27 Tage.",
        tables.CASES_BY_ID["T05"].question,
        "In Kapitel 7.3.",
    ]
    assert query == f"{tables.CASES_BY_ID['T05'].question}\n{tables.CASES_BY_ID['T06-follow-up'].question}"
    assert retrieval_history == [tables.CASES_BY_ID["T05"].question]

    isolated, isolated_query, isolated_history = tables.conversation_for(tables.CASES_BY_ID["T06"], answers, 6)
    assert isolated == []
    assert isolated_history == []
    assert isolated_query == tables.CASES_BY_ID["T06"].question


def test_retrieval_metrics_ignore_answer_text() -> None:
    case = tables.CASES_BY_ID["T01"]
    chunks = [
        {"rank": 1, "chunk_id": "other", "content": "Probezeit drei Monate"},
        {"rank": 2, "chunk_id": "table", "content": "21. Altersjahr\nvollendet wird 25 210.0"},
    ]
    judgement = tables.judge_retrieval(case, chunks)
    assert judgement["expected_source_retrieved"] is True
    assert judgement["first_relevant_rank"] == 2
    assert judgement["evidence_complete"] is True
    assert tables.judge_retrieval(case, chunks[:1])["evidence_complete"] is False

    metrics = tables.retrieval_metrics(
        [
            {"error": None, "first_relevant_rank": 2, "evidence_complete": True},
            {"error": None, "first_relevant_rank": None, "evidence_complete": False},
            {"error": "failed", "first_relevant_rank": 1, "evidence_complete": True},
        ],
        top_k=5,
    )
    assert metrics["judged"] == 2
    assert metrics["hit_at_1"] == 0.0
    assert metrics["hit_at_k"] == 0.5
    assert metrics["mrr"] == 0.25


def test_output_keeps_full_context_and_omits_credentials(tmp_path: Path) -> None:
    record = {
        "case_id": "T01",
        "question": "Frage",
        "expected_answer": "25 Tage",
        "expected_source": "Kap. 7.3",
        "conversation": "independent",
        "prior_case_ids": [],
        "conversation_history": [],
        "retrieval_history": [],
        "retrieval_query": "Frage",
        "retrieved_chunks": [
            {
                "rank": 1,
                "chunk_id": "chunk-1",
                "chroma_cosine_distance": 0.25,
                "similarity_1_minus_distance": 0.75,
                "filename": "handbook.pdf",
                "document_title": "Handbuch Human Resources",
                "page": 25,
                "page_end": 26,
                "content": "21. Altersjahr vollendet wird\n25\n210.0",
            }
        ],
        "source_context": "<sources>\n[1] full table\n</sources>",
        "generated_answer": "25 Tage [1]",
        "citations": [
            {
                "number": 1,
                "chunk_id": "chunk-1",
                "filename": "handbook.pdf",
                "document_title": "Handbuch Human Resources",
                "page": 25,
                "page_end": 26,
            }
        ],
        "retrieval_seconds": 0.1,
        "generation_seconds": 0.2,
        "total_seconds": 0.3,
        "expected_source_retrieved": True,
        "first_relevant_rank": 1,
        "relevant_chunk_ids": ["chunk-1"],
        "evidence_complete": True,
        "answer_evaluation": "manual",
        "automatic_answer_signals": {"status": "manual", "matched_groups": []},
        "error": None,
    }
    config = {
        "started_at": "2026-12-22T00:00:00+00:00",
        "schema_version": "4",
        "collection_name": "research_pdfs",
        "indexed_chunks": 160,
        "embedding_model": "qwen3-embedding:0.6b",
        "generation_provider": "ollama",
        "generation_model": "qwen3:8b",
        "top_k": 5,
        "temperature": 0.2,
        "num_ctx": 8192,
        "history_messages": 6,
        "reranking": False,
        "distance": "Chroma cosine distance; lower is closer",
        "similarity": "1 minus Chroma cosine distance, clamped to 0..1",
    }
    json_path = tmp_path / "evaluation.json"
    markdown_path = tmp_path / "evaluation.md"
    tables._write_outputs(json_path, markdown_path, config, [record], 0.3)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert "api_key" not in json.dumps(payload)
    assert payload["cases"][0]["source_context"].startswith("<sources>")
    assert "210.0" in payload["cases"][0]["retrieved_chunks"][0]["content"]
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "Hit@5" in markdown
    assert "chroma_cosine_distance" in markdown
    assert "Handbuch Human Resources" in markdown
    assert payload["summary"]["answer_evaluation"] == "manual"
