"""Transcript mode: faster-whisper transcription plus a text LLM."""

import json

from src.ingestor.base import MediaAsset
from src.summarizer.errors import NoAudioStreamError, ProviderError

from .base import (
    ProviderConfig,
    SummarizerProvider,
    SummaryResult,
    format_mmss,
    parse_summary_payload,
)
from .chunking import chunk_segments
from .qa import EvidenceChunk, JobEvidence

SUMMARY_INSTRUCTIONS = """You summarize a video from its transcript.
Return only a JSON object with this exact shape:
{
  "executive_summary": "one paragraph",
  "timestamps": [{"time": "MM:SS", "description": "what happens"}],
  "conclusions": ["first", "second", "third"]
}
Rules: exactly 3 conclusions; timestamps use MM:SS; no markdown fences; no extra keys."""

CHUNK_INSTRUCTIONS = """You summarize one CHUNK of a longer video transcript.
Return only a JSON object with this exact shape:
{
  "chunk_summary": "one paragraph for this chunk",
  "timestamps": [{"time": "MM:SS", "description": "what happens"}],
  "key_points": ["point 1", "point 2"]
}
Rules: timestamps use MM:SS; no markdown fences; no extra keys."""

REDUCE_INSTRUCTIONS = """You combine partial summaries into a FINAL video summary.
Return only a JSON object with this exact shape:
{
  "executive_summary": "one paragraph",
  "timestamps": [{"time": "MM:SS", "description": "what happens"}],
  "conclusions": ["first", "second", "third"]
}
Rules: exactly 3 conclusions; timestamps use MM:SS; no markdown fences; no extra keys."""


class TranscriptProvider(SummarizerProvider):
    """Transcribe audio, then ask a text LLM for a structured summary."""

    def __init__(self, config: ProviderConfig, transcriber=None, llm=None, progress=None):
        self._config = config
        self._transcriber = transcriber
        self._llm = llm
        self.progress = progress

    def summarize(self, asset: MediaAsset) -> SummaryResult:
        self.last_evidence = None
        if not asset.has_audio:
            raise NoAudioStreamError(
                f"No audio stream detected in {asset.path.name}; transcript mode requires audio."
            )

        transcriber = self._transcriber or self._default_transcriber
        try:
            segments = list(transcriber(str(asset.path)) or [])
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"Transcription failed: {exc}") from exc

        if not segments:
            raise ProviderError("No speech was detected in the audio track.")

        chunks = chunk_segments(
            segments, max_chars=self._config.transcript_chunk_chars
        )
        if not chunks:
            raise ProviderError("No speech was detected in the audio track.")

        evidence_chunks = self._build_evidence_chunks(segments)
        llm = self._llm or self._default_llm

        if len(chunks) == 1:
            self._report("Summarizing transcript")
            payload = self._call_llm(llm, self._build_prompt(chunks[0]))
            result = parse_summary_payload(payload)
            self.last_evidence = JobEvidence(
                grounding="transcript", chunks=evidence_chunks
            )
            return result

        partials = []
        for index, chunk in enumerate(chunks, start=1):
            self._report(f"Summarizing chunk {index}/{len(chunks)}")
            raw = self._call_llm(
                llm, self._build_chunk_prompt(chunk, index, len(chunks))
            )
            partials.append(self._parse_chunk(raw, index))

        self._report("Combining partial summaries")
        raw = self._call_llm(llm, self._build_reduce_prompt(partials))
        result = parse_summary_payload(raw)
        self.last_evidence = JobEvidence(
            grounding="transcript", chunks=evidence_chunks
        )
        return result

    def _build_evidence_chunks(self, segments) -> tuple[EvidenceChunk, ...]:
        items: list[EvidenceChunk] = []
        for segment in segments:
            start = self._segment_value(segment, "start", 0.0) or 0.0
            text = str(self._segment_value(segment, "text", "")).strip()
            if text:
                items.append(EvidenceChunk(time=format_mmss(start), text=text))
        return tuple(items)

    @staticmethod
    def _call_llm(llm, prompt: str) -> str:
        try:
            return llm(prompt)
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"Text LLM request failed: {exc}") from exc

    @staticmethod
    def _segment_value(segment, key, default=None):
        if isinstance(segment, dict):
            return segment.get(key, default)
        return getattr(segment, key, default)

    def _build_prompt(self, transcript: str) -> str:
        return f"{SUMMARY_INSTRUCTIONS}\n\nTranscript:\n{transcript}\n"

    def _build_chunk_prompt(self, chunk: str, index: int, total: int) -> str:
        return (
            f"{CHUNK_INSTRUCTIONS}\n\n"
            f"Transcript chunk {index}/{total}:\n{chunk}\n"
        )

    def _build_reduce_prompt(self, partials) -> str:
        return (
            f"{REDUCE_INSTRUCTIONS}\n\n"
            f"Partial summaries:\n{json.dumps(partials, ensure_ascii=False)}\n"
        )

    def _parse_chunk(self, raw: str, index: int) -> dict:
        try:
            data = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ProviderError(
                f"Chunk {index} returned invalid JSON: {exc}"
            ) from exc
        if not isinstance(data, dict):
            raise ProviderError(f"Chunk {index} JSON must be an object")

        summary = data.get("chunk_summary") or data.get("executive_summary")
        if not isinstance(summary, str) or not summary.strip():
            raise ProviderError(f"Chunk {index} is missing chunk_summary")

        key_points = data.get("key_points") or data.get("conclusions") or []
        if not isinstance(key_points, list):
            raise ProviderError(f"Chunk {index} key_points must be a list")

        timestamps = data.get("timestamps") or []
        if not isinstance(timestamps, list):
            raise ProviderError(f"Chunk {index} timestamps must be a list")

        return {
            "chunk_summary": summary.strip(),
            "key_points": [str(point).strip() for point in key_points],
            "timestamps": timestamps,
        }

    def _default_transcriber(self, path: str):
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ProviderError(
                "faster-whisper is not installed. Run: pip install -r requirements.txt"
            ) from exc

        model = WhisperModel(
            self._config.whisper_model, device="auto", compute_type="int8"
        )
        transcribe_kwargs = {"vad_filter": True}
        if self._config.whisper_language:
            transcribe_kwargs["language"] = self._config.whisper_language
        segments, info = model.transcribe(path, **transcribe_kwargs)
        if not self._config.whisper_language and info is not None:
            detected = getattr(info, "language", None)
            probability = getattr(info, "language_probability", None)
            if detected:
                if isinstance(probability, (int, float)):
                    pct = int(round(probability * 100))
                    self._report(f"Transcribing (language: {detected}, {pct}%)")
                else:
                    self._report(f"Transcribing (language: {detected})")
        return [{"start": segment.start, "text": segment.text} for segment in segments]

    def _default_llm(self, prompt: str) -> str:
        if self._config.text_llm == "deepseek":
            return self._call_deepseek(prompt)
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
            temperature=0.2,
        )
        return response.choices[0].message.content or ""
