"""Checks that the Markdown table swap preserves the stored source contexts."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "evaluate_table_representation.py"
spec = importlib.util.spec_from_file_location("evaluate_table_representation", MODULE_PATH)
representation = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules["evaluate_table_representation"] = representation
spec.loader.exec_module(representation)


def test_markdown_table_keeps_the_original_cell_wording() -> None:
    table = representation.markdown_table()
    assert table.startswith("| Alter | Tage | Stunden |\n| --- | --- | --- |\n")
    for cell in (
        "Bis und mit dem Kalenderjahr, in dem das 20. Altersjahr vollendet wird sowie den Lernenden",
        "Vom Beginn des Kalenderjahres an, in dem das 21. Altersjahr vollendet wird",
        "Vom Beginn des Kalenderjahres an, in dem das 50. Altersjahr vollendet wird",
        "Vom Beginn des Kalenderjahres an, in dem das 60. Altersjahr vollendet wird",
        "27",
        "226.8",
        "25",
        "210.0",
        "32",
        "268.8",
    ):
        assert cell in table
    assert "Lernende" not in table.split("Lernenden", 1)[1]


def test_selected_baseline_contexts_change_only_the_vacation_table() -> None:
    cases = representation.load_selected_cases(representation.DEFAULT_BASELINE)
    assert [case["case_id"] for case in cases] == list(representation.SELECTED_CASES)
    for case in cases:
        hits = representation.hits_from_case(case)
        markdown_hits = representation.replace_vacation_table(hits)
        original = representation.format_sources_block(hits)
        modified = representation.format_sources_block(markdown_hits)
        assert original == case["source_context"]
        assert original.count(representation.PLAIN_TABLE) == 1
        assert representation.PLAIN_TABLE not in modified
        assert representation.markdown_table() in modified
        prefix, suffix = original.split(representation.PLAIN_TABLE, 1)
        assert modified == prefix + representation.markdown_table() + suffix
        assert [hit.chunk_id for hit in markdown_hits] == [hit.chunk_id for hit in hits]


def test_repeats_alternate_and_keep_t04_contexts() -> None:
    schedule = representation.repetition_schedule(10)
    assert len(schedule) == 20
    assert schedule[:4] == [("original", 1), ("markdown", 1), ("original", 2), ("markdown", 2)]
    assert [item[0] for item in schedule].count("original") == 10
    assert [item[0] for item in schedule].count("markdown") == 10

    baseline = representation.load_selected_cases(representation.DEFAULT_BASELINE)
    pinned = representation._pin_repeat_contexts(next(case for case in baseline if case["case_id"] == "T04"))
    stored = representation.load_t04_experiment()
    assert pinned["source_context"] == stored["original_source_context"]
    assert pinned["markdown_source_context"] == stored["markdown_source_context"]
    assert pinned["ground_truth"] == representation.T04_GROUND_TRUTH
    assert pinned["conversation_history"] == []

    hits = representation.hits_from_case(pinned)
    messages = representation.build_chat_messages(pinned["question"], hits, [])
    assert messages[0]["role"] == "system"
    assert pinned["source_context"] in messages[-1]["content"]
    again = representation.build_chat_messages(pinned["question"], hits, [])
    assert messages == again

    repetitions = [
        {"variant": "original", "repetition": 1, "messages": messages, "generated_answer": "27 Tage"},
        {"variant": "markdown", "repetition": 1, "messages": [{"role": "user", "content": "other"}], "generated_answer": "25 Tage"},
        {"variant": "original", "repetition": 2, "messages": messages, "generated_answer": "27 Tage"},
        {"variant": "markdown", "repetition": 2, "messages": [{"role": "user", "content": "other"}], "generated_answer": "25 Tage"},
    ]
    assert representation.messages_match(repetitions, "original") is True
    assert representation.messages_match(repetitions, "markdown") is True
    assert representation.answer_frequencies(repetitions, "original") == [
        {"answer": "27 Tage", "count": 2, "repetitions": [1, 2]}
    ]
    assert representation.repetition_schedule(2, ("markdown",)) == [("markdown", 1), ("markdown", 2)]


def test_system_prompt_variants_change_only_the_system_message() -> None:
    baseline = representation.load_selected_cases(representation.DEFAULT_BASELINE)
    cases = representation.with_stored_markdown_contexts(
        [representation._pin_repeat_contexts(case) for case in baseline]
    )
    for case in cases:
        hits = representation.replace_vacation_table(representation.hits_from_case(case))
        assert representation.format_sources_block(hits) == case["markdown_source_context"]

    case = next(case for case in cases if case["case_id"] == "T04")
    hits = representation.replace_vacation_table(representation.hits_from_case(case))
    messages = representation.build_chat_messages(case["question"], hits, case["conversation_history"])
    production = representation.with_system_prompt(messages, "production")
    minimal = representation.with_system_prompt(messages, "minimal")
    none = representation.with_system_prompt(messages, "none")
    assert production == messages
    assert production[0]["content"] == representation.SYSTEM_PROMPT
    assert minimal[0] == {"role": "system", "content": representation.MINIMAL_SYSTEM_PROMPT}
    assert all(item["role"] != "system" for item in none)
    assert production[1:] == minimal[1:] == none
    assert case["markdown_source_context"] in none[-1]["content"]
    assert representation.with_system_prompt(messages, "markdown") is messages

    repetitions = [
        {"variant": variant, "repetition": 1, "messages": variant_messages}
        for variant, variant_messages in (("production", production), ("minimal", minimal), ("none", none))
    ]
    assert representation.non_system_messages_match(repetitions) is True
    repetitions[2]["messages"] = [{"role": "user", "content": "other"}]
    assert representation.non_system_messages_match(repetitions) is False


def test_thinking_override_is_checked_on_the_request_payload() -> None:
    production = {"model": "qwen3:8b", "think": False, "options": {"temperature": 0.0, "num_ctx": 8192}}
    enabled = representation.apply_thinking_override(production, True)
    assert enabled["think"] is True
    assert production["think"] is False
    assert enabled["model"] == "qwen3:8b"
    assert enabled["options"] == {"temperature": 0.0, "num_ctx": 8192}
    assert representation.apply_thinking_override(production, None)["think"] is False
    assert representation.apply_thinking_override(production, False)["think"] is False


def test_model_override_stays_on_the_evaluation_request() -> None:
    production = {"model": "qwen3:8b", "think": False, "options": {"temperature": 0.0, "num_ctx": 8192}}
    overridden = representation.apply_model_override(production, "qwen3:14b")
    assert overridden["model"] == "qwen3:14b"
    assert production["model"] == "qwen3:8b"
    assert overridden["think"] is False
    assert overridden["options"] == production["options"]
    assert representation.apply_model_override(production, None)["model"] == "qwen3:8b"
    assert representation.model_case_order(
        ["qwen3:8b", "qwen3:14b"],
        ["T01", "T04"],
    ) == [
        ("qwen3:8b", "T01"),
        ("qwen3:8b", "T04"),
        ("qwen3:14b", "T01"),
        ("qwen3:14b", "T04"),
    ]
