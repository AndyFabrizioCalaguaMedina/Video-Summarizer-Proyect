import pytest

from src.ingestor.base import MediaAsset
from src.providers.base import SummaryResult
from src.summarizer.errors import NoAudioStreamError, ProviderError
from src.summarizer.formatters import MarkdownFormatter
from src.summarizer.pipeline import VideoSummarizerService


class FakeIngestor:
    def __init__(self, asset):
        self.asset = asset
        self.source = None

    def ingest(self, source):
        self.source = source
        return self.asset


class FakeProvider:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.called = False

    def summarize(self, asset):
        self.called = True
        if self.error is not None:
            raise self.error
        return self.result


def make_asset(tmp_path, has_audio=True, temp_files=()):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"video")
    return MediaAsset(
        path=path,
        source_type="local",
        duration_sec=10.0,
        has_audio=has_audio,
        temp_files=temp_files,
        original_source=str(path),
    )


def sample_result():
    return SummaryResult("Summary", (), ("One", "Two", "Three"))


def test_run_returns_formatted_output(tmp_path):
    asset = make_asset(tmp_path)
    ingestor = FakeIngestor(asset)
    provider = FakeProvider(result=sample_result())
    service = VideoSummarizerService(ingestor, provider, MarkdownFormatter())

    output = service.run("clip.mp4", mode="transcript")

    assert "## Executive Summary" in output
    assert ingestor.source == "clip.mp4"


def test_transcript_mode_without_audio_raises(tmp_path):
    asset = make_asset(tmp_path, has_audio=False)
    provider = FakeProvider(result=sample_result())
    service = VideoSummarizerService(ingestor=FakeIngestor(asset), provider=provider, formatter=MarkdownFormatter())

    with pytest.raises(NoAudioStreamError):
        service.run("clip.mp4", mode="transcript")
    assert provider.called is False


def test_multimodal_mode_allows_video_without_audio(tmp_path):
    asset = make_asset(tmp_path, has_audio=False)
    provider = FakeProvider(result=sample_result())
    service = VideoSummarizerService(ingestor=FakeIngestor(asset), provider=provider, formatter=MarkdownFormatter())

    output = service.run("clip.mp4", mode="multimodal")

    assert "## Executive Summary" in output
    assert provider.called is True


def test_run_cleans_temp_files_even_on_provider_error(tmp_path):
    temp_dir = tmp_path / "download"
    temp_dir.mkdir()
    (temp_dir / "video.mp4").write_bytes(b"video")
    asset = make_asset(tmp_path, has_audio=False, temp_files=(temp_dir,))
    provider = FakeProvider(error=ProviderError("provider failed"))
    service = VideoSummarizerService(ingestor=FakeIngestor(asset), provider=provider, formatter=MarkdownFormatter())

    with pytest.raises(ProviderError):
        service.run("https://youtu.be/abc", mode="multimodal")

    assert not temp_dir.exists()


def test_run_reports_pipeline_progress(tmp_path):
    messages = []
    service = VideoSummarizerService(
        ingestor=FakeIngestor(make_asset(tmp_path)),
        provider=FakeProvider(result=sample_result()),
        formatter=MarkdownFormatter(),
    )

    service.run("clip.mp4", progress=messages.append)

    assert "Ingesting source" in messages
    assert "Summarizing" in messages
    assert "Formatting output" in messages


def test_run_passes_progress_to_provider(tmp_path):
    class ProgressProvider(FakeProvider):
        def __init__(self):
            super().__init__(result=sample_result())
            self.progress = None

        def set_progress(self, callback):
            self.progress = callback

    provider = ProgressProvider()
    service = VideoSummarizerService(
        ingestor=FakeIngestor(make_asset(tmp_path)),
        provider=provider,
        formatter=MarkdownFormatter(),
    )

    service.run("clip.mp4", progress=lambda message: None)

    assert provider.progress is not None
