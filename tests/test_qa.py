import json

import pytest

from src.providers.base import ProviderConfig
from src.providers.qa import (
    Citation,
    EvidenceChunk,
    JobEvidence,
    QuestionAnswerer,
    parse_answer_payload,
    retrieve_excerpts,
)
from src.summarizer.errors import ProviderError


def sample_transcript_evidence():
    return JobEvidence(
        grounding="transcript",
        chunks=(
            EvidenceChunk("00:00", "Welcome to the architecture review of the billing service."),
            EvidenceChunk("01:15", "PostgreSQL handles all transactional invoices and ledger entries."),
            EvidenceChunk("03:40", "Redis caches session tokens with a 15 minute TTL."),
            EvidenceChunk("05:10", "Deployments run via GitHub Actions every Tuesday."),
        ),
    )


def test_retrieve_excerpts_ranks_by_keyword_overlap():
    evidence = sample_transcript_evidence()

    hits = retrieve_excerpts("How does Redis handle session tokens?", evidence.chunks, top_k=2)

    assert len(hits) >= 1
    assert hits[0].time == "03:40"
    assert "Redis" in hits[0].text


def test_retrieve_excerpts_returns_empty_when_no_keywords_match():
    evidence = sample_transcript_evidence()

    hits = retrieve_excerpts("What Kubernetes ingress controller is used?", evidence.chunks)

    assert hits == []


def test_question_answerer_returns_grounded_answer_with_citations():
    evidence = sample_transcript_evidence()
    captured = {}

    def fake_llm(prompt: str) -> str:
        captured["prompt"] = prompt
        return json.dumps(
            {
                "answer": "Redis caches session tokens with a 15 minute TTL.",
                "citations": [
                    {"time": "3:40", "quote": "Redis caches session tokens with a 15 minute TTL."}
                ],
                "found": True,
            }
        )

    qa = QuestionAnswerer(ProviderConfig(gemini_api_key="key"), llm=fake_llm)
    result = qa.answer("What is the Redis TTL for session tokens?", evidence)

    assert result.found is True
    assert result.grounding == "transcript"
    assert "15 minute" in result.answer
    assert result.citations == (
        Citation(time="03:40", quote="Redis caches session tokens with a 15 minute TTL."),
    )
    assert "[03:40]" in captured["prompt"]
    assert "only" in captured["prompt"].lower()


def test_question_answerer_returns_not_found_without_calling_llm_when_no_overlap():
    evidence = sample_transcript_evidence()
    called = []

    def fake_llm(prompt: str) -> str:
        called.append(prompt)
        return "{}"

    qa = QuestionAnswerer(ProviderConfig(gemini_api_key="key"), llm=fake_llm)
    result = qa.answer("What is the Mars rover battery voltage?", evidence)

    assert result.found is False
    assert result.citations == ()
    assert result.grounding == "transcript"
    assert "not" in result.answer.lower()
    assert called == []


def test_question_answerer_respects_model_not_found_and_summary_grounding():
    evidence = JobEvidence(
        grounding="summary",
        chunks=(
            EvidenceChunk("00:00", "Segment discusses database indexing strategies."),
        ),
    )

    def fake_llm(_prompt: str) -> str:
        return json.dumps(
            {
                "answer": "The video summary does not mention the exact PostgreSQL version.",
                "citations": [],
                "found": False,
            }
        )

    qa = QuestionAnswerer(ProviderConfig(gemini_api_key="key"), llm=fake_llm)
    result = qa.answer("Which database version is used for indexing?", evidence)

    assert result.found is False
    assert result.grounding == "summary"
    assert result.citations == ()
    assert "does not" in result.answer.lower()


def test_parse_answer_payload_rejects_invalid_json():
    with pytest.raises(ProviderError):
        parse_answer_payload("not json", grounding="transcript")


def test_retrieve_excerpts_ignores_spanish_function_words_off_topic():
    chunks = (
        EvidenceChunk("00:00", "hablamos del presupuesto anual de marketing"),
    )

    hits = retrieve_excerpts("cual es la receta del pan de masa madre", chunks)
    assert hits == []

    qa = QuestionAnswerer(ProviderConfig(gemini_api_key="key"), llm=lambda _: "{}")
    result = qa.answer(
        "cual es la receta del pan de masa madre",
        JobEvidence(grounding="transcript", chunks=chunks),
    )
    assert result.found is False
    assert result.citations == ()


def test_retrieve_excerpts_ignores_ubiquitous_tokens_present_in_all_chunks():
    chunks = (
        EvidenceChunk("00:00", "Este bloque explica arquitectura de microservicios."),
        EvidenceChunk("01:00", "Este bloque revisa pruebas unitarias en Python."),
        EvidenceChunk("02:00", "Este bloque muestra despliegue continuo con Docker."),
    )

    hits = retrieve_excerpts("Que bloque cocina pasta italiana?", chunks)

    assert hits == []
