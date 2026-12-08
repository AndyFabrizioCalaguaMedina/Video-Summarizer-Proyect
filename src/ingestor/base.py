"""Ingestor contract and the shared media asset value object."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MediaAsset:
    """A normalized media source ready to be summarized."""

    path: Path
    source_type: str
    duration_sec: float | None
    has_audio: bool
    temp_files: tuple[Path, ...] = ()
    original_source: str = ""


class MediaIngestor(ABC):
    """Strategy contract for local files and remote video sources."""

    @abstractmethod
    def ingest(self, source: str) -> MediaAsset:
        """Validate the source and return a normalized media asset."""
        raise NotImplementedError
