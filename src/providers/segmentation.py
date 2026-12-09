"""Split long videos into time segments with ffmpeg."""

import subprocess
from pathlib import Path

from src.summarizer.errors import ProviderError


def run_ffmpeg(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True, text=True, check=False)


def split_video(
    path,
    segment_seconds: int,
    workdir,
    ffmpeg_path: str = "ffmpeg",
    runner=None,
) -> list[Path]:
    """Split a video into ``segment_seconds`` chunks using stream copy."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    pattern = workdir / "segment_%03d.mp4"
    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-c",
        "copy",
        "-map",
        "0",
        "-f",
        "segment",
        "-segment_time",
        str(segment_seconds),
        "-reset_timestamps",
        "1",
        str(pattern),
    ]
    exec_runner = runner or run_ffmpeg
    try:
        completed = exec_runner(command)
    except FileNotFoundError as exc:
        raise ProviderError(
            "ffmpeg was not found. Install ffmpeg or add it to PATH."
        ) from exc
    except OSError as exc:
        raise ProviderError(f"Could not run ffmpeg: {exc}") from exc

    if getattr(completed, "returncode", 1) != 0:
        detail = (getattr(completed, "stderr", "") or "").strip()
        raise ProviderError(f"ffmpeg failed to segment the video: {detail}")

    segments = sorted(workdir.glob("segment_*.mp4"))
    if not segments:
        raise ProviderError("ffmpeg produced no video segments.")
    return segments


def extract_audio(
    path,
    output_path,
    ffmpeg_path: str = "ffmpeg",
    runner=None,
) -> Path:
    """Extract the audio track to a small mono MP3 file using ffmpeg."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "32k",
        str(output_path),
    ]
    exec_runner = runner or run_ffmpeg
    try:
        completed = exec_runner(command)
    except FileNotFoundError as exc:
        raise ProviderError(
            "ffmpeg was not found. Install ffmpeg or add it to PATH."
        ) from exc
    except OSError as exc:
        raise ProviderError(f"Could not run ffmpeg: {exc}") from exc

    if getattr(completed, "returncode", 1) != 0:
        detail = (getattr(completed, "stderr", "") or "").strip()
        raise ProviderError(f"ffmpeg failed to extract audio: {detail}")

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise ProviderError("ffmpeg produced no audio file.")
    return output_path


def split_audio(
    path,
    chunk_seconds: int,
    workdir,
    ffmpeg_path: str = "ffmpeg",
    runner=None,
) -> list[Path]:
    """Split an audio file into consecutive numbered chunks using stream copy."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    pattern = workdir / "chunk_%03d.mp3"
    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(path),
        "-c",
        "copy",
        "-f",
        "segment",
        "-segment_time",
        str(chunk_seconds),
        "-reset_timestamps",
        "1",
        str(pattern),
    ]
    exec_runner = runner or run_ffmpeg
    try:
        completed = exec_runner(command)
    except FileNotFoundError as exc:
        raise ProviderError(
            "ffmpeg was not found. Install ffmpeg or add it to PATH."
        ) from exc
    except OSError as exc:
        raise ProviderError(f"Could not run ffmpeg: {exc}") from exc

    if getattr(completed, "returncode", 1) != 0:
        detail = (getattr(completed, "stderr", "") or "").strip()
        raise ProviderError(f"ffmpeg failed to split audio: {detail}")

    chunks = sorted(workdir.glob("chunk_*.mp3"))
    if not chunks:
        raise ProviderError("ffmpeg produced no audio chunks.")
    return chunks
