"""Select the ingestor strategy from the source shape."""

from .base import MediaIngestor
from .local import LocalFileIngestor
from .youtube import YouTubeIngestor


def create_ingestor(source: str, ffprobe_path: str = "ffprobe") -> MediaIngestor:
    normalized = source.strip().lower()
    if normalized.startswith(("http://", "https://")):
        return YouTubeIngestor()
    return LocalFileIngestor(ffprobe_path=ffprobe_path)
