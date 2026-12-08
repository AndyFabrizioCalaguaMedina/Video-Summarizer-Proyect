"""Select the ingestor strategy from the source shape."""

from .base import MediaIngestor
from .local import LocalFileIngestor
from .youtube import UrlIngestor, is_supported_url


def create_ingestor(source: str, ffprobe_path: str = "ffprobe") -> MediaIngestor:
    if is_supported_url(source):
        return UrlIngestor(ffprobe_path=ffprobe_path)
    return LocalFileIngestor(ffprobe_path=ffprobe_path)
