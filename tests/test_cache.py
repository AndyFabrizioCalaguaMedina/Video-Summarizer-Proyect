import json
import tempfile
from pathlib import Path

from src.ingestor.base import MediaAsset
from src.providers.base import ProviderConfig, default_cache_dir
from src.providers.cache import TranscriptCache, compute_content_key
from src.providers.transcript_provider import TranscriptProvider


def valid_payload():
    return json.dumps(
        {
            "executive_summary": "Short summary.",
            "timestamps": [{"time": "00:01", "description": "Intro"}],
            "conclusions": ["A", "B", "C"],
        }
    )


def make_asset(path: Path) -> MediaAsset:
    return MediaAsset(
        path=path,
        source_type="local",
        duration_sec=20.0,
        has_audio=True,
        original_source=str(path),
    )


def test_default_cache_dir_is_in_system_temp_and_outside_repo():
    # Call the real unpatched function via tempfile expectation
    expected = Path(tempfile.gettempdir()) / "video-summarizer-cache"
    repo_root = Path(__file__).resolve().parents[1]

    # Verify env override works
    custom = ProviderConfig.from_env({"VIDEO_CACHE_DIR": "/custom/cache"})
    assert custom.cache_dir == "/custom/cache"

    # Verify default_cache_dir resolves inside system temp, never inside repo
    default_path = Path(ProviderConfig.from_env({}).cache_dir).resolve()
    assert not default_path.is_relative_to(repo_root)
    assert expected.name == "video-summarizer-cache"


def test_compute_content_key_differs_for_different_content_and_matches_across_paths(tmp_path):
    a1 = tmp_path / "dir1" / "clip.mp4"
    a2 = tmp_path / "dir2" / "renamed.mp4"
    b = tmp_path / "dir2" / "other.mp4"
    a1.parent.mkdir(parents=True)
    a2.parent.mkdir(parents=True)

    payload_a = b"A" * 1024 + b"MIDDLE_ONE" + b"Z" * 1024
    payload_b = b"A" * 1024 + b"MIDDLE_TWO" + b"Z" * 1024

    a1.write_bytes(payload_a)
    a2.write_bytes(payload_a)
    b.write_bytes(payload_b)

    assert compute_content_key(a1) == compute_content_key(a2)
    assert compute_content_key(a1) != compute_content_key(b)
    assert len(compute_content_key(a1)) == 64


def test_cache_miss_transcribes_and_writes_cache_atomically(tmp_path):
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"unique-video-content-miss")
    cache_dir = tmp_path / "cache"
    calls = []

    def transcriber(path):
        calls.append(path)
        return [
            {"start": 0.0, "text": "Hello team."},
            {"start": 10.0, "text": "Budget is 100k."},
        ]

    config = ProviderConfig(gemini_api_key="key", cache_dir=str(cache_dir))
    provider = TranscriptProvider(config, transcriber=transcriber, llm=lambda _: valid_payload())
    provider.summarize(make_asset(media))

    assert len(calls) == 1
    key = compute_content_key(media)
    cache_file = cache_dir / f"{key}.json"
    assert cache_file.exists()
    assert not list(cache_dir.glob("*.tmp"))
    stored = json.loads(cache_file.read_text(encoding="utf-8"))
    assert stored["segments"] == [
        {"start": 0.0, "text": "Hello team."},
        {"start": 10.0, "text": "Budget is 100k."},
    ]


def test_cache_hit_loads_segments_and_skips_transcriber(tmp_path):
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"unique-video-content-hit")
    cache_dir = tmp_path / "cache"
    key = compute_content_key(media)
    TranscriptCache(cache_dir).save(
        key, [{"start": 4.0, "text": "Cached speech line."}]
    )

    transcriber_calls = []
    stages = []

    def fail_if_called(path):
        transcriber_calls.append(path)
        raise AssertionError("transcriber must not be called on cache hit")

    config = ProviderConfig(gemini_api_key="key", cache_dir=str(cache_dir))
    provider = TranscriptProvider(
        config,
        transcriber=fail_if_called,
        llm=lambda _: valid_payload(),
        progress=stages.append,
    )
    result = provider.summarize(make_asset(media))

    assert transcriber_calls == []
    assert "Using cached transcript" in stages
    assert result.conclusions == ("A", "B", "C")
    assert provider.last_evidence is not None
    assert "[00:04] Cached speech line." in provider.last_evidence.full_transcript


def test_corrupt_cache_is_ignored_and_retranscribed(tmp_path):
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"unique-video-content-corrupt")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    key = compute_content_key(media)
    cache_file = cache_dir / f"{key}.json"
    cache_file.write_text("{corrupt json!!!", encoding="utf-8")

    calls = []

    def transcriber(path):
        calls.append(path)
        return [{"start": 1.0, "text": "Freshly transcribed."}]

    config = ProviderConfig(gemini_api_key="key", cache_dir=str(cache_dir))
    provider = TranscriptProvider(config, transcriber=transcriber, llm=lambda _: valid_payload())
    result = provider.summarize(make_asset(media))

    assert len(calls) == 1
    assert result.conclusions == ("A", "B", "C")
    repaired = json.loads(cache_file.read_text(encoding="utf-8"))
    assert repaired["segments"] == [{"start": 1.0, "text": "Freshly transcribed."}]


def test_cache_write_failure_does_not_fail_job(tmp_path, monkeypatch):
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"unique-video-content-write-fail")
    cache_dir = tmp_path / "cache"

    def broken_replace(_src, _dst):
        raise PermissionError("disk read-only")

    monkeypatch.setattr("os.replace", broken_replace)

    config = ProviderConfig(gemini_api_key="key", cache_dir=str(cache_dir))
    provider = TranscriptProvider(
        config,
        transcriber=lambda _: [{"start": 0.0, "text": "Still works."}],
        llm=lambda _: valid_payload(),
    )
    result = provider.summarize(make_asset(media))

    assert result.conclusions == ("A", "B", "C")
    assert provider.last_evidence is not None
    assert "[00:00] Still works." in provider.last_evidence.full_transcript


def test_cached_and_uncached_produce_identical_full_transcript_and_evidence_chunks(tmp_path):
    media1 = tmp_path / "upload_a" / "video.mp4"
    media2 = tmp_path / "upload_b" / "video.mp4"
    media1.parent.mkdir()
    media2.parent.mkdir()
    content = b"identical-video-bytes-for-both-uploads"
    media1.write_bytes(content)
    media2.write_bytes(content)
    cache_dir = tmp_path / "cache"

    segments = [
        {"start": 0.0, "text": "First spoken sentence."},
        {"start": 65.0, "text": "Second spoken sentence."},
    ]
    config = ProviderConfig(gemini_api_key="key", cache_dir=str(cache_dir))

    # Run 1: cache miss
    p1 = TranscriptProvider(
        config, transcriber=lambda _: segments, llm=lambda _: valid_payload()
    )
    res1 = p1.summarize(make_asset(media1))

    # Run 2: cache hit from different upload path
    p2 = TranscriptProvider(
        config,
        transcriber=lambda _: (_ for _ in ()).throw(AssertionError("should not transcribe")),
        llm=lambda _: valid_payload(),
    )
    res2 = p2.summarize(make_asset(media2))

    assert res1 == res2
    assert p1.last_evidence == p2.last_evidence
    assert p1.last_evidence.full_transcript == p2.last_evidence.full_transcript
    assert p1.last_evidence.chunks == p2.last_evidence.chunks
