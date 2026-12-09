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
        return json.dumps({"keywords": []})

    qa = QuestionAnswerer(ProviderConfig(gemini_api_key="key"), llm=fake_llm)
    result = qa.answer("What is the Mars rover battery voltage?", evidence)

    assert result.found is False
    assert result.citations == ()
    assert result.grounding == "transcript"
    assert "not" in result.answer.lower()
    # Exactly one expansion call, and the answer LLM is never called.
    assert len(called) == 1
    assert "keywords" in called[0].lower()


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


def test_cross_language_expansion_finds_english_excerpt_for_spanish_question():
    evidence = JobEvidence(
        grounding="transcript",
        chunks=(
            EvidenceChunk("00:00", "Welcome to the quarterly business update."),
            EvidenceChunk(
                "00:08",
                "The marketing budget for next year is one hundred thousand dollars.",
            ),
            EvidenceChunk("00:15", "The product launch date is March fifteenth."),
        ),
    )
    prompts = []

    def fake_llm(prompt: str) -> str:
        prompts.append(prompt)
        if len(prompts) == 1:
            return json.dumps({"keywords": ["marketing", "budget", "dollars"]})
        return json.dumps(
            {
                "answer": "El presupuesto de marketing para el proximo ano es de 100,000 dolares.",
                "citations": [
                    {
                        "time": "00:08",
                        "quote": "The marketing budget for next year is one hundred thousand dollars.",
                    }
                ],
                "found": True,
            }
        )

    qa = QuestionAnswerer(ProviderConfig(gemini_api_key="key"), llm=fake_llm)
    result = qa.answer("Cual es el presupuesto anual?", evidence)

    assert len(prompts) == 2
    assert result.found is True
    assert result.grounding == "transcript"
    assert result.citations[0].time == "00:08"
    assert "100,000" in result.answer


def test_cross_language_expansion_caps_sample_at_2000_chars():
    long_chunks = tuple(
        EvidenceChunk(f"00:{i:02d}", f"Segment {i} " + ("word " * 100))
        for i in range(10)
    )
    evidence = JobEvidence(grounding="transcript", chunks=long_chunks)
    prompts = []

    def fake_llm(prompt: str) -> str:
        prompts.append(prompt)
        return json.dumps({"keywords": []})

    qa = QuestionAnswerer(ProviderConfig(gemini_api_key="key"), llm=fake_llm)
    result = qa.answer("Pregunta totalmente distinta en espanol", evidence)

    assert result.found is False
    assert len(prompts) == 1
    # Prompt includes instructions + <= 2000 chars of sample + question
    sample_section = prompts[0].split("Transcript sample:\n", 1)[1].split("\n\nQuestion:\n", 1)[0]
    assert len(sample_section) <= 2000


@pytest.mark.parametrize(
    "bad_behavior",
    [
        lambda _p: "not valid json",
        lambda _p: json.dumps({"keywords": []}),
        lambda _p: (_ for _ in ()).throw(ProviderError("rate limit")),
        lambda _p: (_ for _ in ()).throw(RuntimeError("network error")),
    ],
)
def test_cross_language_expansion_failures_return_not_found(bad_behavior):
    evidence = sample_transcript_evidence()
    qa = QuestionAnswerer(ProviderConfig(gemini_api_key="key"), llm=bad_behavior)

    result = qa.answer("Cual es la receta del pan de masa madre?", evidence)

    assert result.found is False
    assert result.citations == ()
    assert result.grounding == "transcript"


def test_full_transcript_answers_in_single_call_without_retrieval():
    full_text = (
        "[00:00] Welcome to the quarterly business update.\n"
        "[00:08] The marketing budget for next year is one hundred thousand dollars.\n"
        "[00:15] The product launch date is March fifteenth."
    )
    evidence = JobEvidence(
        grounding="transcript",
        chunks=(
            EvidenceChunk("00:00", "Welcome to the quarterly business update."),
            EvidenceChunk(
                "00:08",
                "The marketing budget for next year is one hundred thousand dollars.",
            ),
            EvidenceChunk("00:15", "The product launch date is March fifteenth."),
        ),
        full_transcript=full_text,
    )
    prompts = []

    def fake_llm(prompt: str) -> str:
        prompts.append(prompt)
        return json.dumps(
            {
                "answer": "El presupuesto de marketing es de 100,000 dolares.",
                "citations": [
                    {
                        "time": "00:08",
                        "quote": "The marketing budget for next year is one hundred thousand dollars.",
                    }
                ],
                "found": True,
            }
        )

    qa = QuestionAnswerer(ProviderConfig(gemini_api_key="key"), llm=fake_llm)
    result = qa.answer("Cual es el presupuesto?", evidence)

    # Single call: no keyword retrieval and no expansion call
    assert len(prompts) == 1
    assert full_text in prompts[0]
    assert "same language" in prompts[0].lower()
    assert "MM:SS" in prompts[0]
    assert result.found is True
    assert result.grounding == "transcript"
    assert result.citations == (
        Citation(
            time="00:08",
            quote="The marketing budget for next year is one hundred thousand dollars.",
        ),
    )


def test_full_transcript_off_topic_returns_not_found_in_single_call():
    evidence = JobEvidence(
        grounding="transcript",
        chunks=(EvidenceChunk("00:00", "We discuss annual marketing budgets."),),
        full_transcript="[00:00] We discuss annual marketing budgets.",
    )
    prompts = []

    def fake_llm(prompt: str) -> str:
        prompts.append(prompt)
        return json.dumps(
            {
                "answer": "El video no contiene informacion sobre recetas de pan.",
                "citations": [],
                "found": False,
            }
        )

    qa = QuestionAnswerer(ProviderConfig(gemini_api_key="key"), llm=fake_llm)
    result = qa.answer("Cual es la receta del pan de masa madre?", evidence)

    assert len(prompts) == 1
    assert result.found is False
    assert result.citations == ()
    assert result.grounding == "transcript"


def test_full_transcript_over_budget_falls_back_to_retrieval():
    chunks = (
        EvidenceChunk("00:00", "Intro section about general company news."),
        EvidenceChunk("01:00", "Redis caches tokens with a 15 minute TTL."),
    )
    evidence = JobEvidence(
        grounding="transcript",
        chunks=chunks,
        full_transcript="[00:00] " + ("x" * 500),
    )
    prompts = []

    def fake_llm(prompt: str) -> str:
        prompts.append(prompt)
        return json.dumps(
            {
                "answer": "Redis caches tokens with a 15 minute TTL.",
                "citations": [{"time": "01:00", "quote": "Redis caches tokens with a 15 minute TTL."}],
                "found": True,
            }
        )

    config = ProviderConfig(gemini_api_key="key", qa_full_context_chars=100)
    qa = QuestionAnswerer(config, llm=fake_llm)
    result = qa.answer("What is the Redis TTL?", evidence)

    assert len(prompts) == 1
    assert "[01:00]" in prompts[0]
    assert ("x" * 100) not in prompts[0]
    assert result.found is True


def test_qa_prompt_defines_strict_and_reasoned_modes_with_inference_label():
    from src.providers.qa import QA_INSTRUCTIONS

    lower = QA_INSTRUCTIONS.lower()
    # Strict factual mode
    assert "strict" in lower
    assert "fact" in lower and "date" in lower
    # Reasoned mode for opinion / comparison / ranking / recommendation
    assert "comparison" in lower
    assert "opinion" in lower
    assert "ranking" in lower
    assert "recommendation" in lower
    # Explicit inference labels in English and Spanish
    assert "Inference:" in QA_INSTRUCTIONS
    assert "Inferencia:" in QA_INSTRUCTIONS
    assert "citations" in lower


def test_parse_answer_payload_preserves_inference_answer_found_and_citations():
    answer_text = (
        "El video indica que el Grupo A tuvo fallas de datos y el Grupo B tuvo "
        "errores criticos de seguridad.\n\n"
        "Inferencia: El Grupo B tuvo el problema mas grave porque expuso credenciales."
    )
    raw = json.dumps(
        {
            "answer": answer_text,
            "citations": [
                {"time": "2:10", "quote": "Grupo A had missing validation."},
                {"time": "4:05", "quote": "Grupo B committed API keys."},
            ],
            "found": True,
        }
    )

    result = parse_answer_payload(raw, grounding="transcript")

    assert result.found is True
    assert result.grounding == "transcript"
    assert "Inferencia:" in result.answer
    assert result.answer == answer_text
    assert result.citations == (
        Citation(time="02:10", quote="Grupo A had missing validation."),
        Citation(time="04:05", quote="Grupo B committed API keys."),
    )


def test_parse_answer_payload_not_found_without_citations_stays_false():
    raw = json.dumps(
        {
            "answer": "El video no contiene informacion sobre ese tema.",
            "citations": [],
            "found": False,
        }
    )

    result = parse_answer_payload(raw, grounding="transcript")

    assert result.found is False
    assert result.citations == ()
    assert "no contiene" in result.answer.lower()
