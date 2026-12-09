"""Grounded question answering over timestamped video evidence."""

import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Literal, Sequence

from src.summarizer.errors import ProviderError

from .base import ProviderConfig, normalize_time

GroundingKind = Literal["transcript", "summary"]

_TOKEN_RE = re.compile(r"[a-zA-Z0-9\u00C0-\u024F]{2,}")
_STOPWORDS = frozenset(
    {
        # English function words (1-2+ chars)
        "a",
        "am",
        "an",
        "as",
        "at",
        "be",
        "by",
        "do",
        "go",
        "he",
        "if",
        "in",
        "is",
        "it",
        "me",
        "my",
        "no",
        "of",
        "on",
        "or",
        "so",
        "to",
        "up",
        "us",
        "we",
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "how",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "does",
        "did",
        "can",
        "could",
        "about",
        "into",
        "onto",
        "your",
        "their",
        "there",
        # Spanish function words (1-2+ chars)
        "e",
        "o",
        "u",
        "y",
        "al",
        "de",
        "el",
        "en",
        "es",
        "ha",
        "la",
        "le",
        "lo",
        "mi",
        "ni",
        "os",
        "se",
        "si",
        "sí",
        "su",
        "te",
        "tu",
        "tú",
        "un",
        "va",
        "ya",
        "que",
        "qué",
        "los",
        "las",
        "del",
        "por",
        "para",
        "con",
        "una",
        "uno",
        "como",
        "cómo",
        "cual",
        "cuál",
        "cuando",
        "cuándo",
        "donde",
        "dónde",
        "sobre",
        "este",
        "esta",
        "está",
        "más",
        "son",
        "fue",
    }
)

QA_INSTRUCTIONS = """You answer a user's question about a video using ONLY the provided timestamped transcript or excerpts.
Return only a JSON object with this exact shape:
{
  "answer": "concise grounded answer",
  "citations": [{"time": "MM:SS", "quote": "short verbatim quote from the transcript"}],
  "found": true
}
Classify the user's question and apply exactly ONE of these two modes:
1. Strict mode (when the question asks for a fact, figure, date, name, or direct quote):
   - Answer ONLY with what the transcript explicitly states. Never infer, extrapolate, or add an Inference/Inferencia section.
2. Reasoned mode (when the question explicitly asks for an opinion, comparison, ranking, or recommendation):
   - Answer in two clearly separated parts inside the same "answer" string:
     (a) First, state what the video explicitly says, supported by verbatim quotes in "citations".
     (b) Second, add a new paragraph prefixed with "Inference:" (if the question is in English) or "Inferencia:" (if the question is in Spanish, or the matching word in the question's language) that reasons strictly from the cited evidence.
   - NEVER place any inference inside "citations" and NEVER present an inference as a verbatim quote.
General rules:
- Write "answer" strictly in the same language as the user's question (never mix languages).
- "citations" must contain ONLY short verbatim quotes from the transcript with their MM:SS timestamps.
- Set "found": true when the transcript contains the evidence supporting the answer or inference.
- Set "found": false and "citations": [] ONLY when the transcript has nothing relevant to answer the question, and state clearly in "answer" (in the same language as the question) that the video does not contain that information. Never invent content.
- Return raw JSON only, no markdown fences, no extra keys."""

EXPANSION_INSTRUCTIONS = """Given a user's question and a short sample of a video transcript, produce search keywords in the SAME language as the transcript sample (including direct translations and synonyms of the question's key concepts) so lexical search can find relevant excerpts.
Return only a JSON object with this exact shape:
{
  "keywords": ["keyword1", "keyword2"]
}
Rules:
- Only include concrete search terms related to the user's question, translated into the transcript's language.
- If the question is clearly unrelated to the transcript sample or has no meaningful search terms, return {"keywords": []}.
- Return raw JSON only, no markdown fences, no extra keys."""

_MAX_EXPANSION_SAMPLE_CHARS = 2000


@dataclass(frozen=True)
class EvidenceChunk:
    time: str
    text: str


@dataclass(frozen=True)
class JobEvidence:
    grounding: GroundingKind
    chunks: tuple[EvidenceChunk, ...]
    full_transcript: str = ""


@dataclass(frozen=True)
class Citation:
    time: str
    quote: str


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    citations: tuple[Citation, ...]
    grounding: GroundingKind
    found: bool


def _tokenize(text: str) -> set[str]:
    return {
        token
        for match in _TOKEN_RE.finditer(text or "")
        if (token := match.group(0).lower()) not in _STOPWORDS
    }


def retrieve_excerpts(
    question: str,
    chunks: Sequence[EvidenceChunk],
    top_k: int = 5,
) -> list[EvidenceChunk]:
    """Select up to top_k timestamped chunks ranked by discriminative keyword overlap."""
    query_tokens = _tokenize(question)
    if not query_tokens or not chunks or top_k <= 0:
        return []

    chunk_token_sets = [_tokenize(chunk.text) for chunk in chunks]
    ubiquitous: set[str] = set()
    if len(chunks) >= 2:
        doc_freq: Counter[str] = Counter()
        for tokens in chunk_token_sets:
            doc_freq.update(tokens)
        half = len(chunks) / 2
        ubiquitous = {tok for tok, count in doc_freq.items() if count > half}

    discriminative_query = query_tokens - ubiquitous
    if not discriminative_query:
        return []

    scored: list[tuple[int, float, int, EvidenceChunk]] = []
    for index, (chunk, chunk_tokens) in enumerate(zip(chunks, chunk_token_sets)):
        overlap = len(discriminative_query & chunk_tokens)
        if overlap <= 0:
            continue
        ratio = overlap / len(discriminative_query)
        scored.append((overlap, ratio, -index, chunk))

    scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return [item[3] for item in scored[:top_k]]


def parse_answer_payload(text: str, grounding: GroundingKind) -> AnswerResult:
    """Parse and validate the JSON returned by the Q&A model."""
    try:
        data = json.loads(text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ProviderError(f"Q&A provider returned invalid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ProviderError("Q&A provider JSON must be an object")

    found_raw = data.get("found")
    if not isinstance(found_raw, bool):
        raise ProviderError("Q&A provider response must include boolean 'found'")

    answer_raw = data.get("answer")
    if not isinstance(answer_raw, str) or not answer_raw.strip():
        if found_raw:
            raise ProviderError("Q&A provider response is missing 'answer'")
        answer_text = "The video evidence does not contain information to answer this question."
    else:
        answer_text = answer_raw.strip()

    if not found_raw:
        return AnswerResult(
            answer=answer_text,
            citations=(),
            grounding=grounding,
            found=False,
        )

    raw_citations = data.get("citations") or []
    if not isinstance(raw_citations, list):
        raise ProviderError("Q&A provider response 'citations' must be a list")

    citations: list[Citation] = []
    for item in raw_citations:
        if not isinstance(item, dict) or "time" not in item or "quote" not in item:
            raise ProviderError("Each citation requires 'time' and 'quote'")
        quote = str(item["quote"]).strip()
        if quote:
            citations.append(
                Citation(time=normalize_time(item["time"]), quote=quote)
            )

    return AnswerResult(
        answer=answer_text,
        citations=tuple(citations),
        grounding=grounding,
        found=True,
    )


class QuestionAnswerer:
    """Answer questions grounded strictly in a job's timestamped evidence."""

    def __init__(self, config: ProviderConfig, llm=None, top_k: int = 5):
        self._config = config
        self._llm = llm
        self._top_k = top_k

    def answer(self, question: str, evidence: JobEvidence) -> AnswerResult:
        clean_question = (question or "").strip()
        if not clean_question:
            raise ValueError("Question must not be empty.")

        llm = self._llm or self._default_llm
        full_text = (evidence.full_transcript or "").strip()
        if full_text and len(full_text) <= self._config.qa_full_context_chars:
            prompt = self._build_full_context_prompt(clean_question, full_text)
            try:
                raw = llm(prompt)
            except ProviderError:
                raise
            except Exception as exc:
                raise ProviderError(f"Q&A LLM request failed: {exc}") from exc
            return parse_answer_payload(raw, grounding=evidence.grounding)

        excerpts = retrieve_excerpts(clean_question, evidence.chunks, top_k=self._top_k)

        if not excerpts and evidence.chunks:
            keywords = self._expand_keywords(llm, clean_question, evidence.chunks)
            if keywords:
                excerpts = retrieve_excerpts(
                    " ".join(keywords), evidence.chunks, top_k=self._top_k
                )

        if not excerpts:
            return AnswerResult(
                answer="The video evidence does not contain information to answer this question.",
                citations=(),
                grounding=evidence.grounding,
                found=False,
            )

        prompt = self._build_prompt(clean_question, excerpts)
        try:
            raw = llm(prompt)
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"Q&A LLM request failed: {exc}") from exc

        return parse_answer_payload(raw, grounding=evidence.grounding)

    @staticmethod
    def _build_full_context_prompt(question: str, full_transcript: str) -> str:
        return (
            f"{QA_INSTRUCTIONS}\n\n"
            f"Transcript:\n{full_transcript}\n\n"
            f"Question:\n{question}\n"
        )

    def _expand_keywords(
        self, llm, question: str, chunks: Sequence[EvidenceChunk]
    ) -> list[str]:
        sample = self._build_sample(chunks, max_chars=_MAX_EXPANSION_SAMPLE_CHARS)
        if not sample:
            return []
        prompt = (
            f"{EXPANSION_INSTRUCTIONS}\n\n"
            f"Transcript sample:\n{sample}\n\n"
            f"Question:\n{question}\n"
        )
        try:
            raw = llm(prompt)
        except Exception:
            return []
        return self._parse_keywords(raw)

    @staticmethod
    def _build_sample(
        chunks: Sequence[EvidenceChunk], max_chars: int = _MAX_EXPANSION_SAMPLE_CHARS
    ) -> str:
        parts: list[str] = []
        total = 0
        for chunk in chunks:
            line = f"[{chunk.time}] {chunk.text}".strip()
            if not line:
                continue
            sep = 1 if parts else 0
            remaining = max_chars - total - sep
            if remaining <= 0:
                break
            if len(line) > remaining:
                parts.append(line[:remaining])
                break
            parts.append(line)
            total += sep + len(line)
        return "\n".join(parts)

    @staticmethod
    def _parse_keywords(raw: str) -> list[str]:
        try:
            data = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            return []
        if not isinstance(data, dict):
            return []
        raw_keywords = data.get("keywords")
        if not isinstance(raw_keywords, list):
            return []
        return [
            str(item).strip()
            for item in raw_keywords
            if isinstance(item, str) and item.strip()
        ]

    @staticmethod
    def _build_prompt(question: str, excerpts: Sequence[EvidenceChunk]) -> str:
        rendered = "\n".join(f"[{chunk.time}] {chunk.text}" for chunk in excerpts)
        return f"{QA_INSTRUCTIONS}\n\nExcerpts:\n{rendered}\n\nQuestion:\n{question}\n"

    def _default_llm(self, prompt: str) -> str:
        if self._config.text_llm == "deepseek":
            if not self._config.deepseek_api_key:
                raise ProviderError(
                    "DEEPSEEK_API_KEY is not set. Add it to .env to use DeepSeek."
                )
            return self._call_deepseek(prompt)
        if not self._config.gemini_api_key:
            raise ProviderError(
                "GEMINI_API_KEY or GOOGLE_API_KEY is not set. Add one to .env."
            )
        return self._call_gemini(prompt)

    def _call_gemini(self, prompt: str) -> str:
        try:
            from google import genai
        except ImportError as exc:
            raise ProviderError(
                "google-genai is not installed. Run: pip install -r requirements.txt"
            ) from exc

        client = genai.Client(api_key=self._config.gemini_api_key)
        response = client.models.generate_content(
            model=self._config.gemini_model,
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
        return response.text or ""

    def _call_deepseek(self, prompt: str) -> str:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ProviderError(
                "openai is not installed. Run: pip install -r requirements.txt"
            ) from exc

        client = OpenAI(
            api_key=self._config.deepseek_api_key,
            base_url="https://api.deepseek.com",
        )
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "You return only valid JSON."},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        return response.choices[0].message.content or ""
