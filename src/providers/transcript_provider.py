"""Transcript mode: Gemini or faster-whisper transcription plus a text LLM."""

import json
import shutil
import tempfile
import time
from pathlib import Path

from src.ingestor.base import MediaAsset
from src.summarizer.errors import NoAudioStreamError, ProviderError

from .base import (
    ProviderConfig,
    SummarizerProvider,
    SummaryResult,
    _time_to_seconds,
    format_mmss,
    parse_summary_payload,
)
from .cache import TranscriptCache, compute_content_key
from .chunking import chunk_segments
from .qa import EvidenceChunk, JobEvidence
from .retry import DEFAULT_RETRY_DELAYS, call_with_retry
from .segmentation import extract_audio, split_audio

GEMINI_TRANSCRIBE_PROMPT = """Transcribe all spoken audio verbatim in its original language, grouped into natural sentences or ~15-30 second segments.
Return only a JSON object with this exact shape:
{
  "segments": [{"time": "00:00", "text": "spoken words"}]
}
Rules:
- "time" is the segment start timestamp in MM:SS format relative to the start of this audio clip (from 00:00 up to the clip's end).
- Preserve numbers, names, dates, and technical terms accurately in the original spoken language.
- Return raw JSON only, no markdown fences, no extra keys."""

GEMINI_TRANSCRIBE_SCHEMA = {
    "type": "object",
    "properties": {
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "time": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["time", "text"],
            },
        }
    },
    "required": ["segments"],
}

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

    def __init__(
        self,
        config: ProviderConfig,
        transcriber=None,
        llm=None,
        progress=None,
        gemini_client=None,
        audio_extractor=None,
        audio_splitter=None,
        retry_delays=None,
        sleep=None,
    ):
        self._config = config
        self._transcriber = transcriber
        self._llm = llm
        self.progress = progress
        self._gemini_client = gemini_client
        self._audio_extractor = audio_extractor
        self._audio_splitter = audio_splitter
        self._retry_delays = (
            DEFAULT_RETRY_DELAYS if retry_delays is None else tuple(retry_delays)
        )
        self._sleep = sleep or time.sleep

    def summarize(self, asset: MediaAsset) -> SummaryResult:
        self.last_evidence = None
        if not asset.has_audio:
            raise NoAudioStreamError(
                f"No audio stream detected in {asset.path.name}; transcript mode requires audio."
            )

        cache = TranscriptCache(self._config.cache_dir) if self._config.cache_dir else None
        cache_key = None
        segments = None
        if cache is not None:
            try:
                cache_key = compute_content_key(asset.path)
                segments = cache.load(cache_key)
            except OSError:
                cache_key = None
                segments = None

        if segments is not None:
            self._report("Using cached transcript")
        else:
            try:
                if self._transcriber is not None:
                    segments = list(self._transcriber(str(asset.path)) or [])
                else:
                    segments = list(
                        self._default_transcriber(
                            str(asset.path), cache=cache, cache_key=cache_key
                        )
                        or []
                    )
            except ProviderError:
                raise
            except Exception as exc:
                raise ProviderError(f"Transcription failed: {exc}") from exc

            if not segments:
                raise ProviderError("No speech was detected in the audio track.")

            if cache is not None and cache_key is not None:
                normalized_for_cache = [
                    {
                        "start": max(
                            0.0, float(self._segment_value(seg, "start", 0.0) or 0.0)
                        ),
                        "text": str(self._segment_value(seg, "text", "")).strip(),
                    }
                    for seg in segments
                    if str(self._segment_value(seg, "text", "")).strip()
                ]
                if normalized_for_cache:
                    saved = cache.save(cache_key, normalized_for_cache)
                    if saved is not None:
                        cache.clear_parts(
                            cache_key, self._config.transcribe_chunk_seconds
                        )

        chunks = chunk_segments(
            segments, max_chars=self._config.transcript_chunk_chars
        )
        if not chunks:
            raise ProviderError("No speech was detected in the audio track.")

        evidence_chunks = self._build_evidence_chunks(segments)
        full_transcript = "\n".join(
            f"[{chunk.time}] {chunk.text}" for chunk in evidence_chunks
        )
        llm = self._llm or self._default_llm

        if len(chunks) == 1:
            self._report("Summarizing transcript")
            payload = self._call_llm(llm, self._build_prompt(chunks[0]))
            result = parse_summary_payload(payload)
            self.last_evidence = JobEvidence(
                grounding="transcript",
                chunks=evidence_chunks,
                full_transcript=full_transcript,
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
            grounding="transcript",
            chunks=evidence_chunks,
            full_transcript=full_transcript,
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

    def _default_transcriber(
        self, path: str, cache: TranscriptCache | None = None, cache_key: str | None = None
    ):
        if self._config.transcriber == "whisper":
            return self._whisper_transcriber(path)
        if self._config.transcriber == "gemini":
            return self._gemini_transcriber(path, cache=cache, cache_key=cache_key)
        raise ProviderError(
            f"Unsupported TRANSCRIBER: {self._config.transcriber}. Use 'gemini' or 'whisper'."
        )

    def _gemini_transcriber(
        self, path: str, cache: TranscriptCache | None = None, cache_key: str | None = None
    ):
        if not self._config.gemini_api_key:
            raise ProviderError(
                "GEMINI_API_KEY or GOOGLE_API_KEY is not set. Add one to .env."
            )
        workdir = Path(tempfile.mkdtemp(prefix="video-audio-"))
        try:
            extractor = self._audio_extractor or extract_audio
            audio_path = extractor(path, workdir / "audio.mp3")
            chunk_seconds = self._config.transcribe_chunk_seconds

            if self._audio_splitter is not None:
                audio_chunks = list(
                    self._audio_splitter(
                        audio_path, chunk_seconds, workdir / "chunks"
                    )
                )
            elif self._audio_extractor is not None:
                audio_chunks = [audio_path]
            else:
                audio_chunks = split_audio(
                    audio_path, chunk_seconds, workdir / "chunks"
                )

            if not audio_chunks:
                raise ProviderError("No audio chunks were produced for transcription.")

            client = self._gemini_client or self._build_gemini_client()

            if len(audio_chunks) == 1:
                self._report("Transcribing with Gemini")
                return self._transcribe_gemini_chunk(
                    client, audio_chunks[0], offset_seconds=0.0
                )

            all_segments: list[dict] = []
            total = len(audio_chunks)
            for index, chunk_path in enumerate(audio_chunks):
                part = index + 1
                if cache is not None and cache_key is not None:
                    cached_part = cache.load_part(cache_key, index, chunk_seconds)
                    if cached_part is not None:
                        self._report(f"Using cached part {part}/{total}")
                        all_segments.extend(cached_part)
                        continue

                self._report(f"Transcribing part {part}/{total} with Gemini")
                offset = float(index * chunk_seconds)
                part_segments = self._transcribe_gemini_chunk(
                    client,
                    chunk_path,
                    offset_seconds=offset,
                    part_label=f"part {part}/{total}",
                )
                if cache is not None and cache_key is not None and part_segments:
                    cache.save_part(cache_key, index, chunk_seconds, part_segments)
                all_segments.extend(part_segments)
            return all_segments
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"Gemini transcription failed: {exc}") from exc
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    def _transcribe_gemini_chunk(
        self,
        client,
        chunk_path: Path,
        offset_seconds: float,
        part_label: str | None = None,
    ) -> list[dict]:
        uploaded = None
        try:
            uploaded = client.files.upload(file=str(chunk_path))
            self._wait_until_active(client, uploaded)

            def _generate():
                return client.models.generate_content(
                    model=self._config.gemini_model,
                    contents=[GEMINI_TRANSCRIBE_PROMPT, uploaded],
                    config={
                        "response_mime_type": "application/json",
                        "response_schema": GEMINI_TRANSCRIBE_SCHEMA,
                    },
                )

            def _on_retry(attempt: int, total_retries: int, delay: float, _exc: Exception):
                label = f" {part_label}" if part_label else ""
                self._report(
                    f"Transcribing{label} with Gemini (retrying {attempt}/{total_retries} in {int(delay)}s)"
                )

            response = call_with_retry(
                _generate,
                delays=self._retry_delays,
                sleep=self._sleep,
                on_retry=_on_retry,
            )
            segments = self._parse_gemini_segments(response.text or "")
            if offset_seconds:
                return [
                    {"start": seg["start"] + offset_seconds, "text": seg["text"]}
                    for seg in segments
                ]
            return segments
        except ProviderError:
            raise
        except Exception as exc:
            prefix = f"Gemini transcription {part_label} failed" if part_label else "Gemini transcription failed"
            raise ProviderError(f"{prefix}: {exc}") from exc
        finally:
            if uploaded is not None:
                try:
                    client.files.delete(name=uploaded.name)
                except Exception:
                    pass

    def _build_gemini_client(self):
        try:
            from google import genai
        except ImportError as exc:
            raise ProviderError(
                "google-genai is not installed. Run: pip install -r requirements.txt"
            ) from exc
        return genai.Client(api_key=self._config.gemini_api_key)

    @staticmethod
    def _wait_until_active(client, uploaded, attempts: int = 30, delay: float = 2.0):
        state = getattr(uploaded, "state", None)
        name = getattr(state, "name", state)
        if name == "FAILED":
            raise ProviderError("Uploaded audio processing failed.")
        if name != "PROCESSING":
            return
        import time

        for _ in range(attempts):
            time.sleep(delay)
            uploaded = client.files.get(name=uploaded.name)
            state = getattr(uploaded, "state", None)
            name = getattr(state, "name", state)
            if name == "FAILED":
                raise ProviderError("Uploaded audio processing failed.")
            if name != "PROCESSING":
                return
        raise ProviderError("Uploaded audio did not finish processing in time.")

    @staticmethod
    def _parse_gemini_segments(raw: str) -> list[dict]:
        try:
            data = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ProviderError(
                f"Gemini transcription returned invalid JSON: {exc}"
            ) from exc

        items = data.get("segments") if isinstance(data, dict) else data
        if not isinstance(items, list):
            raise ProviderError("Gemini transcription response is missing segments.")

        segments: list[dict] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            raw_time = item.get("start") if "start" in item else item.get("time", 0.0)
            parsed = _time_to_seconds(raw_time)
            if parsed is None:
                try:
                    parsed = float(raw_time)
                except (TypeError, ValueError):
                    parsed = 0.0
            start = max(0.0, float(parsed))
            segments.append({"start": start, "text": text})
        return segments

    def _whisper_transcriber(self, path: str):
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
        response = call_with_retry(
            lambda: client.models.generate_content(
                model=self._config.gemini_model,
                contents=prompt,
                config={"response_mime_type": "application/json"},
            ),
            delays=self._retry_delays,
            sleep=self._sleep,
            on_retry=lambda a, t, d, _e: self._report(
                f"Summarizing (retrying {a}/{t} in {int(d)}s)"
            ),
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
