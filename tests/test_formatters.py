import json

from src.providers.base import SummaryResult, TimestampEntry
from src.summarizer.formatters import JsonFormatter, MarkdownFormatter


def sample_result():
    return SummaryResult(
        executive_summary="Executive text.",
        timestamps=(
            TimestampEntry("00:05", "Start"),
            TimestampEntry("01:10", "Middle"),
        ),
        conclusions=("One", "Two", "Three"),
    )


def test_markdown_has_required_sections_and_bullets():
    output = MarkdownFormatter().format(sample_result())

    assert "## Executive Summary" in output
    assert "## Timestamps" in output
    assert "## Key Conclusions" in output
    assert "- [00:05] Start" in output
    assert "- [01:10] Middle" in output
    assert "1. One" in output
    assert "2. Two" in output
    assert "3. Three" in output


def test_markdown_without_timestamps_uses_placeholder():
    result = SummaryResult("Executive text.", (), ("One", "Two", "Three"))
    output = MarkdownFormatter().format(result)
    assert "- No timestamps available." in output


def test_json_matches_contract_schema():
    data = json.loads(JsonFormatter().format(sample_result()))

    assert set(data) == {"executive_summary", "timestamps", "conclusions"}
    assert data["executive_summary"] == "Executive text."
    assert data["timestamps"][0] == {"time": "00:05", "description": "Start"}
    assert data["conclusions"] == ["One", "Two", "Three"]
    assert len(data["conclusions"]) == 3
