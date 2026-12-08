"""Generic URL ingestion through yt-dlp (YouTube, Twitter/X, and others)."""

import re
import shutil
import tempfile
from pathlib import Path

from src.summarizer.errors import BrokenUrlError

from .base import MediaAsset, MediaIngestor
from .local import VIDEO_EXTENSIONS, probe_media

URL_RE = re.compile(r"^https?://", re.IGNORECASE)
YOUTUBE_URL_RE = re.compile(
    r"^https?://(?:www\.|m\.)?(?:youtube\.com|youtu\.be)/", re.IGNORECASE
)


def is_supported_url(source: str) -> bool:
    return bool(URL_RE.match(source.strip()))


def is_youtube_url(source: str) -> bool:
    return bool(YOUTUBE_URL_RE.match(source.strip()))


def _first_video_file(directory: Path) -> Path | None:
    try:
        candidates = sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
        )
    except OSError:
        return None
    return candidates[0] if candidates else None


def download_with_yt_dlp(url: str, outdir: Path) -> Path:
    """Download any yt-dlp-supported URL into outdir and return the video file."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise BrokenUrlError(
            "yt-dlp is not installed. Run: pip install -r requirements.txt"
        ) from exc

    options = {
        "outtmpl": str(outdir / "%(id)s.%(ext)s"),
        "format": "bv*+ba/b",
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "noprogress": True,
    }
    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            info = downloader.extract_info(url, download=True)
    except Exception as exc:
        raise BrokenUrlError(f"Could not download {url}: {exc}") from exc

    for entry in info.get("requested_downloads") or []:
        candidate = entry.get("filepath") or entry.get("_filename")
        if candidate and Path(candidate).exists():
            return Path(candidate)

    candidate = info.get("_filename")
    if candidate and Path(candidate).exists():
        return Path(candidate)

    found = _first_video_file(outdir)
    if found is None:
        raise BrokenUrlError("Download finished but no video file was produced.")
    return found


class UrlIngestor(MediaIngestor):
    """Download a URL supported by yt-dlp into a temporary directory."""

    def __init__(self, downloader=None, ffprobe_path: str = "ffprobe", runner=None):
        self._downloader = downloader or download_with_yt_dlp
        self._ffprobe_path = ffprobe_path
        self._runner = runner

    def ingest(self, source: str) -> MediaAsset:
        source = source.strip()
        if not is_supported_url(source):
            raise BrokenUrlError(f"Invalid or unsupported URL: {source}")

        workdir = Path(tempfile.mkdtemp(prefix="video-summarizer-"))
        try:
            downloaded = self._downloader(source, workdir)
        except BrokenUrlError:
            shutil.rmtree(workdir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(workdir, ignore_errors=True)
            raise BrokenUrlError(f"Could not download {source}: {exc}") from exc

        path = Path(downloaded) if downloaded is not None else None
        if path is not None and not path.exists():
            path = _first_video_file(workdir)
        if path is None or not path.exists():
            shutil.rmtree(workdir, ignore_errors=True)
            raise BrokenUrlError(f"Could not download {source}")

        resolved = path.resolve()
        try:
            duration_sec, has_audio = probe_media(
                resolved,
                source,
                ffprobe_path=self._ffprobe_path,
                runner=self._runner,
            )
        except Exception:
            shutil.rmtree(workdir, ignore_errors=True)
            raise

        return MediaAsset(
            path=resolved,
            source_type="youtube" if is_youtube_url(source) else "url",
            duration_sec=duration_sec,
            has_audio=has_audio,
            temp_files=(workdir,),
            original_source=source,
        )


# Backwards-compatible alias for code written before generic URL support.
YouTubeIngestor = UrlIngestor
