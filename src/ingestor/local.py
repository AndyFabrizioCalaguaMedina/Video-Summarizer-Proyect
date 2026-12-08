"""Local video ingestion backed by ffprobe."""

import json
import subprocess
from pathlib import Path

from src.summarizer.errors import IngestionError, InvalidPathError

from .base import MediaAsset, MediaIngestor

VIDEO_EXTENSIONS = frozenset(
    {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".flv", ".wmv", ".mpeg", ".mpg"}
)


def run_ffprobe(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True, text=True, check=False)


def _parse_duration(data: dict) -> float | None:
    raw = (data.get("format") or {}).get("duration")
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


def probe_media(
    resolved: Path,
    source: str,
    ffprobe_path: str = "ffprobe",
    runner=None,
) -> tuple[float | None, bool]:
    """Run ffprobe on a media file and return (duration_sec, has_audio)."""
    exec_runner = runner or run_ffprobe
    command = [
        ffprobe_path,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(resolved),
    ]
    try:
        completed = exec_runner(command)
    except FileNotFoundError as exc:
        raise IngestionError(
            "ffprobe was not found. Install ffmpeg or set FFPROBE_PATH."
        ) from exc
    except OSError as exc:
        raise IngestionError(f"Could not run ffprobe: {exc}") from exc

    if getattr(completed, "returncode", 1) != 0:
        raise InvalidPathError(f"Unable to read media file: {source}")

    try:
        data = json.loads(getattr(completed, "stdout", "") or "{}")
    except json.JSONDecodeError as exc:
        raise InvalidPathError(f"Unable to read media metadata: {source}") from exc

    streams = data.get("streams") or []
    has_audio = any(
        isinstance(stream, dict) and stream.get("codec_type") == "audio"
        for stream in streams
    )
    return _parse_duration(data), has_audio


class LocalFileIngestor(MediaIngestor):
    """Validate a local video path and inspect it with ffprobe."""

    def __init__(self, ffprobe_path: str = "ffprobe", runner=None):
        self._ffprobe_path = ffprobe_path
        self._runner = runner or run_ffprobe

    def ingest(self, source: str) -> MediaAsset:
        path = Path(source).expanduser()
        try:
            resolved = path.resolve(strict=True)
        except (FileNotFoundError, OSError) as exc:
            raise InvalidPathError(f"File not found: {source}") from exc

        if not resolved.is_file():
            raise InvalidPathError(f"Not a file: {source}")

        suffix = resolved.suffix.lower()
        if suffix not in VIDEO_EXTENSIONS:
            shown = suffix or "<none>"
            raise InvalidPathError(f"Unsupported video extension: {shown} ({source})")

        duration_sec, has_audio = probe_media(
            resolved,
            source,
            ffprobe_path=self._ffprobe_path,
            runner=self._runner,
        )
        return MediaAsset(
            path=resolved,
            source_type="local",
            duration_sec=duration_sec,
            has_audio=has_audio,
            original_source=source,
        )
