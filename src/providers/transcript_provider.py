"""Transcript mode: faster-whisper transcription plus a text LLM."""

from src.ingestor.base import MediaAsset
from src.summarizer.errors import NoAudioStreamError, ProviderError

from .base import (
    ProviderConfig,
    SummarizerProvider,
    SummaryResult,
    format_mmss,
    parse_summary_payload,
)

SUMMARY_INSTRUCTIONS = """You summarize a video from its transcript.
Return only a JSON object with this exact shape:
{
  "executive_summary": "one paragraph",
  "timestamps": [{"time": "MM:SS", "description": "what happens"}],
  "conclusions": ["first", "second", "third"]
}
Rules: exactly 3 conclusions; timestamps use MM:SS; no markdown fences; no extra keys."""


class TranscriptProvider(SummarizerProvider):
    """Transcribe audio, then ask a text LLM for a structured summary."""

    def __init__(self, config: ProviderConfig, transcriber=None, llm=None):
        self._config = config
        self._transcriber = transcriber
        self._llm = llm

    def summarize(self, asset: MediaAsset) -> SummaryResult:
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

        prompt = self._build_prompt(self._render_transcript(segments))
        llm = self._llm or self._default_llm
        try:
            payload = llm(prompt)
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"Text LLM request failed: {exc}") from exc

        return parse_summary_payload(payload)

    @staticmethod
    def _segment_value(segment, key, default=None):
        if isinstance(segment, dict):
            return segment.get(key, default)
        return getattr(segment, key, default)

    def _render_transcript(self, segments) -> str:
        lines = []
        for segment in segments:
            start = self._segment_value(segment, "start", 0.0) or 0.0
            text = str(self._segment_value(segment, "text", "")).strip()
            if text:
                lines.append(f"[{format_mmss(start)}] {text}")
        return "\n".join(lines)

    def _build_prompt(self, transcript: str) -> str:
        return f"{SUMMARY_INSTRUCTIONS}\n\nTranscript:\n{transcript}\n"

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
        segments, _info = model.transcribe(path, vad_filter=True)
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
