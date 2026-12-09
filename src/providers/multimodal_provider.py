"""Multimodal mode: google-genai Files API upload plus structured output."""

import json
import re
import shutil
import tempfile
from pathlib import Path

from src.ingestor.base import MediaAsset
from src.summarizer.errors import ProviderError

from .base import (
    ProviderConfig,
    SummarizerProvider,
    SummaryResult,
    format_mmss,
    parse_summary_payload,
    shift_time,
)
from .qa import EvidenceChunk, JobEvidence
from .segmentation import split_video

_INLINE_TS_RE = re.compile(r"\[(\d{1,3}:\d{2}(?::\d{2})?)\]")

PROMPT = """Analyze the attached video and return only a JSON object with this exact shape:
{
  "executive_summary": "one paragraph",
  "timestamps": [{"time": "MM:SS", "description": "what happens"}],
  "conclusions": ["first", "second", "third"],
  "transcript": "[00:00] verbatim spoken text with MM:SS timestamps"
}
Rules: exactly 3 conclusions; timestamps use MM:SS; include spoken transcript with MM:SS timestamps; no markdown fences; no extra keys."""

SEGMENT_PROMPT = """Analyze this SEGMENT of a longer video and return only a JSON object with this exact shape:
{
  "chunk_summary": "one paragraph for this segment",
  "timestamps": [{"time": "MM:SS", "description": "what happens"}],
  "key_points": ["point 1", "point 2"],
  "transcript": "[00:00] verbatim spoken text of this segment with MM:SS timestamps"
}
Rules: timestamps use MM:SS; include spoken transcript with MM:SS timestamps; no markdown fences; no extra keys."""

REDUCE_PROMPT = """Combine these segment summaries into a FINAL video summary.
Return only a JSON object with this exact shape:
{
  "executive_summary": "one paragraph",
  "timestamps": [{"time": "MM:SS", "description": "what happens"}],
  "conclusions": ["first", "second", "third"]
}
Rules: exactly 3 conclusions; timestamps use MM:SS; no markdown fences; no extra keys."""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "executive_summary": {"type": "string"},
        "timestamps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "time": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["time", "description"],
            },
        },
        "conclusions": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 3,
            "maxItems": 3,
        },
        "transcript": {"type": "string"},
    },
    "required": ["executive_summary", "timestamps", "conclusions"],
}

SEGMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "chunk_summary": {"type": "string"},
        "timestamps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "time": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["time", "description"],
            },
        },
        "key_points": {"type": "array", "items": {"type": "string"}},
        "transcript": {"type": "string"},
    },
    "required": ["chunk_summary", "timestamps", "key_points", "transcript"],
}


class MultimodalProvider(SummarizerProvider):
    """Send the media file directly to Gemini and parse structured output."""

    def __init__(self, config: ProviderConfig, client=None, segmenter=None, progress=None):
        self._config = config
        self._client = client
        self._segmenter = segmenter
        self.progress = progress

    def summarize(self, asset: MediaAsset) -> SummaryResult:
        self.last_evidence = None
        client = self._client or self._build_client()
        duration = asset.duration_sec or 0.0
        if duration > self._config.multimodal_segment_seconds:
            return self._summarize_segmented(client, asset)

        self._report("Uploading media")
        uploaded = None
        try:
            uploaded = client.files.upload(file=str(asset.path))
            self._wait_until_active(client, uploaded)
            response = client.models.generate_content(
                model=self._config.gemini_model,
                contents=[PROMPT, uploaded],
                config={
                    "response_mime_type": "application/json",
                    "response_schema": RESPONSE_SCHEMA,
                },
            )
            raw_text = response.text or ""
            result = parse_summary_payload(raw_text)
            single_transcript = self._extract_optional_transcript(raw_text)
            self.last_evidence = self._build_summary_evidence(
                result, single_transcript=single_transcript
            )
            return result
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"Multimodal request failed: {exc}") from exc
        finally:
            if uploaded is not None:
                try:
                    client.files.delete(name=uploaded.name)
                except Exception:
                    pass

    def _summarize_segmented(self, client, asset: MediaAsset) -> SummaryResult:
        workdir = Path(tempfile.mkdtemp(prefix="video-segments-"))
        try:
            segmenter = self._segmenter or split_video
            segments = segmenter(
                asset.path,
                self._config.multimodal_segment_seconds,
                workdir,
            )
            if not segments:
                raise ProviderError("The video could not be split into segments.")

            partials = []
            for index, segment_path in enumerate(segments):
                offset = index * self._config.multimodal_segment_seconds
                self._report(
                    f"Summarizing segment {index + 1}/{len(segments)}"
                )
                partials.append(
                    self._summarize_segment(
                        client, segment_path, offset, index + 1
                    )
                )

            self._report("Combining partial summaries")
            result = self._reduce(client, partials)
            self.last_evidence = self._build_summary_evidence(result, partials)
            return result
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    @staticmethod
    def _extract_optional_transcript(raw: str) -> str:
        try:
            data = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            return ""
        if not isinstance(data, dict):
            return ""
        value = data.get("transcript")
        return value.strip() if isinstance(value, str) else ""

    @staticmethod
    def _shift_transcript(text: str, offset_seconds: float) -> str:
        cleaned = (text or "").strip()
        if not cleaned:
            return ""
        if _INLINE_TS_RE.search(cleaned):
            return _INLINE_TS_RE.sub(
                lambda m: f"[{shift_time(m.group(1), offset_seconds)}]",
                cleaned,
            )
        return f"[{format_mmss(offset_seconds)}] {cleaned}"

    @staticmethod
    def _build_summary_evidence(
        result: SummaryResult,
        partials: list[dict] | None = None,
        single_transcript: str = "",
    ) -> JobEvidence:
        chunks: list[EvidenceChunk] = []
        transcript_parts: list[str] = []
        for partial in partials or []:
            partial_timestamps = partial.get("timestamps") or []
            base_time = (
                partial_timestamps[0]["time"]
                if partial_timestamps and isinstance(partial_timestamps[0], dict)
                else "00:00"
            )
            summary_text = partial.get("chunk_summary", "").strip()
            if summary_text:
                chunks.append(EvidenceChunk(time=base_time, text=summary_text))
            for point in partial.get("key_points") or []:
                if point:
                    chunks.append(EvidenceChunk(time=base_time, text=str(point).strip()))
            for ts in partial_timestamps:
                if isinstance(ts, dict) and ts.get("description"):
                    chunks.append(
                        EvidenceChunk(
                            time=str(ts.get("time", base_time)),
                            text=str(ts["description"]).strip(),
                        )
                    )
            seg_transcript = (partial.get("transcript") or "").strip()
            if seg_transcript:
                transcript_parts.append(seg_transcript)
                chunks.append(EvidenceChunk(time=base_time, text=seg_transcript))

        if not transcript_parts and single_transcript.strip():
            transcript_parts.append(single_transcript.strip())
            chunks.append(EvidenceChunk(time="00:00", text=single_transcript.strip()))

        first_time = result.timestamps[0].time if result.timestamps else "00:00"
        chunks.append(EvidenceChunk(time=first_time, text=result.executive_summary))
        for entry in result.timestamps:
            chunks.append(EvidenceChunk(time=entry.time, text=entry.description))
        for conclusion in result.conclusions:
            chunks.append(EvidenceChunk(time=first_time, text=conclusion))

        return JobEvidence(
            grounding="summary",
            chunks=tuple(chunks),
            full_transcript="\n".join(transcript_parts),
        )

    def _summarize_segment(self, client, path, offset_seconds, index):
        uploaded = None
        try:
            uploaded = client.files.upload(file=str(path))
            self._wait_until_active(client, uploaded)
            response = client.models.generate_content(
                model=self._config.gemini_model,
                contents=[SEGMENT_PROMPT, uploaded],
                config={
                    "response_mime_type": "application/json",
                    "response_schema": SEGMENT_SCHEMA,
                },
            )
            return self._parse_partial(response.text or "", offset_seconds, index)
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(
                f"Multimodal segment {index} failed: {exc}"
            ) from exc
        finally:
            if uploaded is not None:
                try:
                    client.files.delete(name=uploaded.name)
                except Exception:
                    pass

    def _reduce(self, client, partials):
        reduce_input = [
            {
                "chunk_summary": p.get("chunk_summary", ""),
                "key_points": p.get("key_points", []),
                "timestamps": p.get("timestamps", []),
            }
            for p in partials
        ]
        prompt = (
            f"{REDUCE_PROMPT}\n\n"
            f"Partial summaries:\n{json.dumps(reduce_input, ensure_ascii=False)}\n"
        )
        try:
            response = client.models.generate_content(
                model=self._config.gemini_model,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": RESPONSE_SCHEMA,
                },
            )
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"Multimodal reduce step failed: {exc}") from exc
        return parse_summary_payload(response.text or "")

    def _parse_partial(self, raw: str, offset_seconds, index: int) -> dict:
        try:
            data = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ProviderError(
                f"Segment {index} returned invalid JSON: {exc}"
            ) from exc
        if not isinstance(data, dict):
            raise ProviderError(f"Segment {index} JSON must be an object")

        summary = data.get("chunk_summary") or data.get("executive_summary")
        if not isinstance(summary, str) or not summary.strip():
            raise ProviderError(f"Segment {index} is missing chunk_summary")

        key_points = data.get("key_points") or data.get("conclusions") or []
        if not isinstance(key_points, list):
            raise ProviderError(f"Segment {index} key_points must be a list")

        timestamps = data.get("timestamps") or []
        if not isinstance(timestamps, list):
            raise ProviderError(f"Segment {index} timestamps must be a list")

        adjusted = []
        for item in timestamps:
            if not isinstance(item, dict) or "time" not in item:
                continue
            adjusted.append(
                {
                    "time": shift_time(item["time"], offset_seconds),
                    "description": str(item.get("description", "")).strip(),
                }
            )

        raw_transcript = data.get("transcript")
        shifted_transcript = (
            self._shift_transcript(raw_transcript, offset_seconds)
            if isinstance(raw_transcript, str)
            else ""
        )

        return {
            "chunk_summary": summary.strip(),
            "key_points": [str(point).strip() for point in key_points],
            "timestamps": adjusted,
            "transcript": shifted_transcript,
        }

    def _build_client(self):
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
            raise ProviderError("Uploaded media processing failed.")
        if name != "PROCESSING":
            return
        import time

        for _ in range(attempts):
            time.sleep(delay)
            uploaded = client.files.get(name=uploaded.name)
            state = getattr(uploaded, "state", None)
            name = getattr(state, "name", state)
            if name == "FAILED":
                raise ProviderError("Uploaded media processing failed.")
            if name != "PROCESSING":
                return
        raise ProviderError("Uploaded media did not finish processing in time.")
