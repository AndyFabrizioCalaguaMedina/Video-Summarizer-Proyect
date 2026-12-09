"""Provider contracts, configuration and response parsing."""

import json
import os
import re
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from pathlib import Path

from src.ingestor.base import MediaAsset
from src.summarizer.errors import ProviderError

_MMSS_RE = re.compile(r"^(\d{1,3}):([0-5]\d)$")


def format_mmss(seconds: float) -> str:
    """Format a duration in seconds as MM:SS (minutes may exceed 59)."""
    total = max(0, int(round(float(seconds))))
    minutes, secs = divmod(total, 60)
    return f"{minutes:02d}:{secs:02d}"


def _time_to_seconds(value) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip()
    match = _MMSS_RE.match(text)
    if match:
        return int(match.group(1)) * 60 + int(match.group(2))
    parts = text.split(":")
    if len(parts) == 3 and all(part.isdigit() for part in parts):
        hours, minutes, seconds = (int(part) for part in parts)
        return hours * 3600 + minutes * 60 + seconds
    return None


def normalize_time(value) -> str:
    """Normalize provider timestamps to MM:SS when possible."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return format_mmss(value)
    text = str(value).strip()
    match = _MMSS_RE.match(text)
    if match:
        return f"{int(match.group(1)):02d}:{match.group(2)}"
    parts = text.split(":")
    if len(parts) == 3 and all(part.isdigit() for part in parts):
        hours, minutes, seconds = (int(part) for part in parts)
        return f"{hours * 60 + minutes:02d}:{seconds:02d}"
    return text


def shift_time(value, offset_seconds: float) -> str:
    """Shift a timestamp by an offset, keeping the MM:SS format."""
    seconds = _time_to_seconds(value)
    if seconds is None:
        return str(value).strip()
    return format_mmss(seconds + float(offset_seconds))


def _int_env(values, name: str, default: int) -> int:
    raw = values.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _normalize_whisper_language(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip().lower()
    if not cleaned or cleaned == "auto":
        return None
    return cleaned


def default_cache_dir() -> str:
    """Return the default transcript cache directory inside the system temp dir."""
    return str(Path(tempfile.gettempdir()) / "video-summarizer-cache")


@dataclass(frozen=True)
class TimestampEntry:
    time: str
    description: str


@dataclass(frozen=True)
class SummaryResult:
    executive_summary: str
    timestamps: tuple[TimestampEntry, ...]
    conclusions: tuple[str, str, str]

    def __post_init__(self):
        if not str(self.executive_summary).strip():
            raise ValueError("executive_summary must not be empty")
        if len(self.conclusions) != 3:
            raise ValueError("conclusions must contain exactly 3 items")
        if any(not str(item).strip() for item in self.conclusions):
            raise ValueError("conclusions must not contain empty items")


@dataclass(frozen=True)
class ProviderConfig:
    gemini_api_key: str | None = None
    deepseek_api_key: str | None = None
    text_llm: str = "gemini"
    transcriber: str = "gemini"
    gemini_model: str = "gemini-3.5-flash-lite"
    whisper_model: str = "base"
    whisper_language: str | None = None
    ffprobe_path: str = "ffprobe"
    transcript_chunk_chars: int = 12000
    multimodal_segment_seconds: int = 1800
    transcribe_chunk_seconds: int = 600
    qa_full_context_chars: int = 400000
    cache_dir: str = field(default_factory=lambda: default_cache_dir())

    @classmethod
    def from_env(cls, env=None) -> "ProviderConfig":
        values = os.environ if env is None else env
        gemini_key = values.get("GEMINI_API_KEY") or values.get("GOOGLE_API_KEY") or None
        deepseek_key = values.get("DEEPSEEK_API_KEY") or None
        raw_cache_dir = (values.get("VIDEO_CACHE_DIR") or "").strip()
        return cls(
            gemini_api_key=gemini_key,
            deepseek_api_key=deepseek_key,
            text_llm=(values.get("TEXT_LLM_PROVIDER") or "gemini").strip().lower(),
            transcriber=(values.get("TRANSCRIBER") or "gemini").strip().lower(),
            gemini_model=(values.get("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip(),
            whisper_model=(values.get("WHISPER_MODEL") or "base").strip(),
            whisper_language=_normalize_whisper_language(values.get("WHISPER_LANGUAGE")),
            ffprobe_path=(values.get("FFPROBE_PATH") or "ffprobe").strip(),
            transcript_chunk_chars=_int_env(values, "TRANSCRIPT_CHUNK_CHARS", 12000),
            multimodal_segment_seconds=_int_env(
                values, "MULTIMODAL_SEGMENT_SECONDS", 1800
            ),
            transcribe_chunk_seconds=_int_env(values, "TRANSCRIBE_CHUNK_SECONDS", 600),
            qa_full_context_chars=_int_env(values, "QA_FULL_CONTEXT_CHARS", 400000),
            cache_dir=raw_cache_dir or default_cache_dir(),
        )

    def with_overrides(self, **overrides) -> "ProviderConfig":
        clean = {key: value for key, value in overrides.items() if value is not None}
        if "whisper_language" in clean:
            clean["whisper_language"] = _normalize_whisper_language(
                clean["whisper_language"]
            )
        if "transcriber" in clean:
            clean["transcriber"] = str(clean["transcriber"]).strip().lower()
        return replace(self, **clean)


class SummarizerProvider(ABC):
    """Strategy contract for summarization backends."""

    progress = None
    last_evidence = None

    def set_progress(self, callback) -> None:
        self.progress = callback

    def _report(self, message: str) -> None:
        if self.progress is not None:
            try:
                self.progress(message)
            except Exception:
                pass

    @abstractmethod
    def summarize(self, asset: MediaAsset) -> SummaryResult:
        raise NotImplementedError


def parse_summary_payload(text: str) -> SummaryResult:
    """Parse and validate the JSON object returned by a provider."""
    try:
        data = json.loads(text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ProviderError(f"Provider returned invalid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ProviderError("Provider JSON must be an object")

    summary = data.get("executive_summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ProviderError("Provider response is missing executive_summary")

    conclusions = data.get("conclusions")
    if not isinstance(conclusions, list) or len(conclusions) != 3:
        raise ProviderError("Provider response must contain exactly 3 conclusions")

    raw_timestamps = data.get("timestamps") or []
    if not isinstance(raw_timestamps, list):
        raise ProviderError("Provider response timestamps must be a list")

    timestamps: list[TimestampEntry] = []
    for item in raw_timestamps:
        if not isinstance(item, dict) or "time" not in item or "description" not in item:
            raise ProviderError("Each timestamp requires time and description")
        timestamps.append(
            TimestampEntry(
                time=normalize_time(item["time"]),
                description=str(item["description"]).strip(),
            )
        )

    try:
        return SummaryResult(
            executive_summary=summary.strip(),
            timestamps=tuple(timestamps),
            conclusions=tuple(str(item).strip() for item in conclusions),
        )
    except ValueError as exc:
        raise ProviderError(str(exc)) from exc
