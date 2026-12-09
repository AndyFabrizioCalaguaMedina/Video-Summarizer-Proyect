import json
from pathlib import Path

import pytest

from src.ingestor.base import MediaAsset
from src.providers.base import ProviderConfig
from src.providers.cache import TranscriptCache, compute_content_key
from src.providers.retry import call_with_retry, is_transient_error
from src.providers.transcript_provider import TranscriptProvider
from src.summarizer.errors import ProviderError


def valid_payload():
    return json.dumps(
        {
            "executive_summary": "Summary.",
            "timestamps": [{"time": "00:00", "description": "Start"}],
            "conclusions": ["A", "B", "C"],
        }
    )


def make_asset(path: Path) -> MediaAsset:
    return MediaAsset(
        path=path,
        source_type="local",
        duration_sec=1200.0,
        has_audio=True,
        original_source=str(path),
    )


def test_is_transient_error_detects_503_and_429_only():
    assert is_transient_error(RuntimeError("503 UNAVAILABLE high demand")) is True
    assert is_transient_error(RuntimeError("429 RESOURCE_EXHAUSTED")) is True
    assert is_transient_error(RuntimeError("404 NOT_FOUND")) is False
    assert is_transient_error(RuntimeError("invalid API key")) is False


def test_call_with_retry_succeeds_after_transient_503():
    attempts = {"n": 0}
    slept = []
    retries = []

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")
        return "ok"

    result = call_with_retry(
        flaky,
        delays=(1.0, 2.0, 4.0),
        sleep=slept.append,
        on_retry=lambda attempt, total, delay, exc: retries.append((attempt, total, delay)),
    )

    assert result == "ok"
    assert attempts["n"] == 3
    assert slept == [1.0, 2.0]
    assert retries == [(1, 3, 1.0), (2, 3, 2.0)]


def test_call_with_retry_does_not_retry_non_transient_error():
    attempts = {"n": 0}
    slept = []

    def permanent():
        attempts["n"] += 1
        raise ValueError("bad request")

    with pytest.raises(ValueError, match="bad request"):
        call_with_retry(permanent, delays=(1.0, 2.0), sleep=slept.append)

    assert attempts["n"] == 1
    assert slept == []


def test_gemini_transcriber_retries_503_and_reports_progress(tmp_path):
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"retry-test-video")
    cache_dir = tmp_path / "cache"

    def fake_extractor(path, output_path, ffmpeg_path="ffmpeg", runner=None):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"mono")
        return output_path

    def fake_splitter(audio_path, chunk_seconds, workdir, ffmpeg_path="ffmpeg", runner=None):
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        p = workdir / "chunk_000.mp3"
        p.write_bytes(b"chunk")
        return [p]

    attempts = {"n": 0}

    class FlakyModels:
        def generate_content(self, **kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("503 UNAVAILABLE high demand")
            return type(
                "Response",
                (),
                {"text": json.dumps({"segments": [{"time": "00:02", "text": "Recovered."}]})},
            )()

    class FakeFiles:
        def __init__(self):
            self.deleted = []

        def upload(self, file):
            return type("U", (), {"name": "files/1", "state": type("S", (), {"name": "ACTIVE"})()})()

        def delete(self, name):
            self.deleted.append(name)

    client = type("Client", (), {"files": FakeFiles(), "models": FlakyModels()})()
    stages = []
    slept = []

    provider = TranscriptProvider(
        ProviderConfig(gemini_api_key="key", transcriber="gemini", cache_dir=str(cache_dir)),
        llm=lambda _: valid_payload(),
        progress=stages.append,
        gemini_client=client,
        audio_extractor=fake_extractor,
        audio_splitter=fake_splitter,
        retry_delays=(5.0, 15.0),
        sleep=slept.append,
    )
    res = provider.summarize(make_asset(media))

    assert res.conclusions == ("A", "B", "C")
    assert attempts["n"] == 2
    assert slept == [5.0]
    assert any("retrying" in s.lower() for s in stages)
    assert client.files.deleted == ["files/1"]


def test_gemini_transcriber_resumes_from_cached_parts_after_partial_failure(tmp_path):
    media = tmp_path / "long.mp4"
    media.write_bytes(b"long-video-bytes-for-resume")
    cache_dir = tmp_path / "cache"

    def fake_extractor(path, output_path, ffmpeg_path="ffmpeg", runner=None):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"mono")
        return output_path

    def fake_splitter(audio_path, chunk_seconds, workdir, ffmpeg_path="ffmpeg", runner=None):
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        files = []
        for i in range(2):
            p = workdir / f"chunk_{i:03d}.mp3"
            p.write_bytes(f"chunk-{i}".encode())
            files.append(p)
        return files

    class FakeFiles:
        def __init__(self):
            self.uploads = []
            self.deleted = []

        def upload(self, file):
            self.uploads.append(Path(file).name)
            name = f"files/{len(self.uploads)}"
            return type("U", (), {"name": name, "state": type("S", (), {"name": "ACTIVE"})()})()

        def delete(self, name):
            self.deleted.append(name)

    # Run 1: part 1 succeeds, part 2 fails with persistent 503 even after retries
    class FailPart2Models:
        def __init__(self):
            self.calls = 0

        def generate_content(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return type(
                    "Response",
                    (),
                    {"text": json.dumps({"segments": [{"time": "00:05", "text": "Part one ok."}]})},
                )()
            raise RuntimeError("503 UNAVAILABLE high demand")

    files1 = FakeFiles()
    client1 = type("Client", (), {"files": files1, "models": FailPart2Models()})()
    config = ProviderConfig(
        gemini_api_key="key",
        transcriber="gemini",
        transcribe_chunk_seconds=600,
        cache_dir=str(cache_dir),
    )

    p1 = TranscriptProvider(
        config,
        llm=lambda _: valid_payload(),
        gemini_client=client1,
        audio_extractor=fake_extractor,
        audio_splitter=fake_splitter,
        retry_delays=(1.0,),
        sleep=lambda _: None,
    )
    with pytest.raises(ProviderError, match="part 2/2"):
        p1.summarize(make_asset(media))

    # Part 1 must be cached on disk
    key = compute_content_key(media)
    assert TranscriptCache(cache_dir).load_part(key, 0, 600) == [
        {"start": 5.0, "text": "Part one ok."}
    ]

    # Run 2: skips part 1 (uses cached part), only transcribes part 2!
    class Part2OnlyModels:
        def __init__(self):
            self.calls = 0

        def generate_content(self, **kwargs):
            self.calls += 1
            return type(
                "Response",
                (),
                {"text": json.dumps({"segments": [{"time": "00:10", "text": "Part two recovered."}]})},
            )()

    files2 = FakeFiles()
    models2 = Part2OnlyModels()
    client2 = type("Client", (), {"files": files2, "models": models2})()
    stages2 = []

    p2 = TranscriptProvider(
        config,
        llm=lambda _: valid_payload(),
        progress=stages2.append,
        gemini_client=client2,
        audio_extractor=fake_extractor,
        audio_splitter=fake_splitter,
        retry_delays=(1.0,),
        sleep=lambda _: None,
    )
    res = p2.summarize(make_asset(media))

    assert res.conclusions == ("A", "B", "C")
    assert models2.calls == 1
    assert files2.uploads == ["chunk_001.mp3"]
    assert "Using cached part 1/2" in stages2
    assert p2.last_evidence is not None
    assert "[00:05] Part one ok." in p2.last_evidence.full_transcript
    assert "[10:10] Part two recovered." in p2.last_evidence.full_transcript
    # Temporary per-part cache files cleaned up after full transcript cache is written
    assert TranscriptCache(cache_dir).load_part(key, 0, 600) is None
    assert TranscriptCache(cache_dir).load(key) is not None
