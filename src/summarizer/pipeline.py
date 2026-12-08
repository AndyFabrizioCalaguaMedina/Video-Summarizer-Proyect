"""Orchestrate ingestion, summarization, formatting and cleanup."""

import shutil
from pathlib import Path

from src.ingestor.base import MediaAsset, MediaIngestor
from src.providers.base import SummarizerProvider
from src.summarizer.errors import NoAudioStreamError


class VideoSummarizerService:
    def __init__(self, ingestor: MediaIngestor, provider: SummarizerProvider, formatter):
        self._ingestor = ingestor
        self._provider = provider
        self._formatter = formatter
        self.last_evidence = None

    def run(self, source: str, mode: str = "transcript", progress=None) -> str:
        self.last_evidence = None
        report = progress or (lambda _message: None)
        report("Ingesting source")
        asset = self._ingestor.ingest(source)
        try:
            if mode == "transcript" and not asset.has_audio:
                raise NoAudioStreamError(
                    f"No audio stream detected in {asset.path.name}; transcript mode requires audio."
                )
            provider = self._provider() if callable(self._provider) else self._provider
            if progress is not None:
                setter = getattr(provider, "set_progress", None)
                if setter is not None:
                    setter(progress)
            report("Summarizing")
            result = provider.summarize(asset)
            self.last_evidence = getattr(provider, "last_evidence", None)
            report("Formatting output")
            return self._formatter.format(result)
        finally:
            self._cleanup(asset.temp_files)

    @staticmethod
    def _cleanup(temp_files) -> None:
        for entry in temp_files or ():
            path = Path(entry)
            try:
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                elif path.exists():
                    path.unlink()
            except OSError:
                pass
