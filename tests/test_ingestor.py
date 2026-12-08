import json
from pathlib import Path

import pytest

from src.ingestor.factory import create_ingestor
from src.ingestor.local import LocalFileIngestor
from src.ingestor.youtube import (
    UrlIngestor,
    YouTubeIngestor,
    is_supported_url,
    is_youtube_url,
)
from src.summarizer.errors import BrokenUrlError, IngestionError, InvalidPathError


class FakeCompleted:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def probe_payload(has_audio=True, duration="12.5"):
    streams = [{"codec_type": "video"}]
    if has_audio:
        streams.append({"codec_type": "audio"})
    return json.dumps({"streams": streams, "format": {"duration": duration}})


def test_missing_file_raises_invalid_path(tmp_path):
    ingestor = LocalFileIngestor(runner=lambda cmd: FakeCompleted())
    with pytest.raises(InvalidPathError):
        ingestor.ingest(str(tmp_path / "missing.mp4"))


def test_directory_raises_invalid_path(tmp_path):
    ingestor = LocalFileIngestor(runner=lambda cmd: FakeCompleted())
    with pytest.raises(InvalidPathError):
        ingestor.ingest(str(tmp_path))


def test_non_video_extension_raises_invalid_path(tmp_path):
    target = tmp_path / "notes.txt"
    target.write_text("not a video", encoding="utf-8")
    ingestor = LocalFileIngestor(runner=lambda cmd: FakeCompleted())
    with pytest.raises(InvalidPathError):
        ingestor.ingest(str(target))


def test_valid_video_returns_asset(tmp_path):
    target = tmp_path / "clip.mp4"
    target.write_bytes(b"video")
    calls = []

    def runner(command):
        calls.append(command)
        return FakeCompleted(stdout=probe_payload(has_audio=True, duration="12.5"))

    asset = LocalFileIngestor(runner=runner).ingest(str(target))

    assert asset.path == target.resolve()
    assert asset.source_type == "local"
    assert asset.has_audio is True
    assert asset.duration_sec == 12.5
    assert asset.temp_files == ()
    assert "-show_streams" in calls[0]


def test_video_without_audio_sets_flag(tmp_path):
    target = tmp_path / "silent.mp4"
    target.write_bytes(b"video")
    runner = lambda command: FakeCompleted(stdout=probe_payload(has_audio=False))
    asset = LocalFileIngestor(runner=runner).ingest(str(target))
    assert asset.has_audio is False


def test_ffprobe_nonzero_raises_invalid_path(tmp_path):
    target = tmp_path / "broken.mp4"
    target.write_bytes(b"video")
    runner = lambda command: FakeCompleted(returncode=1, stderr="bad file")
    with pytest.raises(InvalidPathError):
        LocalFileIngestor(runner=runner).ingest(str(target))


def test_ffprobe_missing_raises_ingestion_error(tmp_path):
    target = tmp_path / "clip.mp4"
    target.write_bytes(b"video")

    def runner(command):
        raise FileNotFoundError("ffprobe not found")

    with pytest.raises(IngestionError):
        LocalFileIngestor(runner=runner).ingest(str(target))


def test_factory_returns_local_for_path():
    assert isinstance(create_ingestor("clip.mp4"), LocalFileIngestor)


def test_factory_returns_youtube_for_url():
    assert isinstance(create_ingestor("https://youtu.be/abc"), YouTubeIngestor)


def test_is_youtube_url():
    assert is_youtube_url("https://youtu.be/abc")
    assert is_youtube_url("https://www.youtube.com/watch?v=abc")
    assert is_youtube_url("https://m.youtube.com/watch?v=abc")
    assert not is_youtube_url("https://example.com/not-video")
    assert not is_youtube_url("clip.mp4")


def test_invalid_url_raises_broken_url():
    ingestor = YouTubeIngestor(downloader=lambda url, outdir: None)
    with pytest.raises(BrokenUrlError):
        ingestor.ingest("https://example.com/not-video")


def test_downloader_failure_raises_broken_url():
    def downloader(url, outdir):
        raise RuntimeError("network down")

    ingestor = YouTubeIngestor(downloader=downloader)
    with pytest.raises(BrokenUrlError):
        ingestor.ingest("https://www.youtube.com/watch?v=abc")


def test_youtube_success_returns_asset_with_temp_files():
    def downloader(url, outdir):
        path = Path(outdir) / "video.mp4"
        path.write_bytes(b"video")
        return path

    runner = lambda command: FakeCompleted(stdout=probe_payload(has_audio=True, duration="42.0"))
    asset = YouTubeIngestor(downloader=downloader, runner=runner).ingest(
        "https://youtu.be/abc"
    )

    assert asset.source_type == "youtube"
    assert asset.has_audio is True
    assert asset.duration_sec == 42.0
    assert asset.path.exists()
    assert asset.temp_files
    assert Path(asset.temp_files[0]).exists()


def test_youtube_without_audio_sets_flag():
    def downloader(url, outdir):
        path = Path(outdir) / "silent.mp4"
        path.write_bytes(b"video")
        return path

    runner = lambda command: FakeCompleted(stdout=probe_payload(has_audio=False, duration="10.0"))
    asset = YouTubeIngestor(downloader=downloader, runner=runner).ingest(
        "https://youtu.be/abc"
    )

    assert asset.has_audio is False
    assert asset.duration_sec == 10.0


def test_is_supported_url_accepts_http_and_rejects_paths():
    assert is_supported_url("https://x.com/user/status/1")
    assert is_supported_url("http://example.com/video")
    assert not is_supported_url("clip.mp4")


def test_factory_returns_url_ingestor_for_twitter():
    assert isinstance(create_ingestor("https://x.com/user/status/1"), UrlIngestor)


def test_twitter_url_success_returns_url_asset():
    def downloader(url, outdir):
        path = Path(outdir) / "tweet.mp4"
        path.write_bytes(b"video")
        return path

    runner = lambda command: FakeCompleted(
        stdout=probe_payload(has_audio=True, duration="12.0")
    )
    asset = UrlIngestor(downloader=downloader, runner=runner).ingest(
        "https://x.com/user/status/1"
    )

    assert asset.source_type == "url"
    assert asset.has_audio is True
    assert asset.duration_sec == 12.0
    assert asset.path.exists()


def test_url_duration_comes_from_ffprobe():
    def downloader(url, outdir):
        path = Path(outdir) / "long.mp4"
        path.write_bytes(b"video")
        return path

    runner = lambda command: FakeCompleted(
        stdout=probe_payload(has_audio=True, duration="3725.0")
    )
    asset = UrlIngestor(downloader=downloader, runner=runner).ingest(
        "https://youtu.be/long"
    )

    assert asset.duration_sec == 3725.0
