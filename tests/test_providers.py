import json
from pathlib import Path

import pytest

from src.ingestor.base import MediaAsset
from src.providers.base import (
    ProviderConfig,
    SummaryResult,
    TimestampEntry,
    parse_summary_payload,
)
from src.providers.factory import ProviderFactory
from src.providers.multimodal_provider import MultimodalProvider
from src.providers.transcript_provider import TranscriptProvider
from src.summarizer.errors import NoAudioStreamError, ProviderError


def make_asset(tmp_path, has_audio=True, duration_sec=10.0):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"video")
    return MediaAsset(
        path=path,
        source_type="local",
        duration_sec=duration_sec,
        has_audio=has_audio,
        original_source=str(path),
    )


def valid_payload():
    return json.dumps(
        {
            "executive_summary": "Short summary.",
            "timestamps": [{"time": "00:01", "description": "Intro"}],
            "conclusions": ["A", "B", "C"],
        }
    )


def test_factory_transcript_returns_transcript_provider():
    config = ProviderConfig(gemini_api_key="key")
    assert isinstance(ProviderFactory.create("transcript", config), TranscriptProvider)


def test_factory_multimodal_returns_multimodal_provider():
    config = ProviderConfig(gemini_api_key="key")
    assert isinstance(ProviderFactory.create("multimodal", config), MultimodalProvider)


def test_factory_unknown_mode_raises_value_error():
    config = ProviderConfig(gemini_api_key="key")
    with pytest.raises(ValueError):
        ProviderFactory.create("audio", config)


def test_factory_transcript_requires_gemini_key():
    config = ProviderConfig(gemini_api_key=None, deepseek_api_key=None)
    with pytest.raises(ProviderError):
        ProviderFactory.create("transcript", config)


def test_factory_deepseek_requires_deepseek_key():
    config = ProviderConfig(gemini_api_key="key", deepseek_api_key=None, text_llm="deepseek")
    with pytest.raises(ProviderError):
        ProviderFactory.create("transcript", config)


def test_factory_multimodal_requires_gemini_key():
    config = ProviderConfig(gemini_api_key=None)
    with pytest.raises(ProviderError):
        ProviderFactory.create("multimodal", config)


def test_config_from_env_prefers_gemini_key():
    config = ProviderConfig.from_env(
        {"GEMINI_API_KEY": "g1", "GOOGLE_API_KEY": "g2", "TEXT_LLM_PROVIDER": "deepseek"}
    )
    assert config.gemini_api_key == "g1"
    assert config.text_llm == "deepseek"


def test_config_from_env_falls_back_to_google_key():
    config = ProviderConfig.from_env({"GOOGLE_API_KEY": "g2"})
    assert config.gemini_api_key == "g2"


def test_config_from_env_defaults():
    config = ProviderConfig.from_env({})
    assert config.gemini_api_key is None
    assert config.text_llm == "gemini"
    assert config.gemini_model == "gemini-3.5-flash-lite"
    assert config.whisper_model == "base"
    assert config.ffprobe_path == "ffprobe"


def test_summary_result_requires_three_conclusions():
    with pytest.raises(ValueError):
        SummaryResult("summary", (), ("only", "two"))


def test_parse_summary_payload_normalizes_timestamps():
    result = parse_summary_payload(
        json.dumps(
            {
                "executive_summary": "Summary",
                "timestamps": [{"time": "1:05", "description": "Later"}],
                "conclusions": ["One", "Two", "Three"],
            }
        )
    )
    assert result.timestamps == (TimestampEntry("01:05", "Later"),)


def test_parse_summary_payload_rejects_invalid_json():
    with pytest.raises(ProviderError):
        parse_summary_payload("not json")


def test_parse_summary_payload_rejects_wrong_conclusion_count():
    payload = json.loads(valid_payload())
    payload["conclusions"] = ["A", "B"]
    with pytest.raises(ProviderError):
        parse_summary_payload(json.dumps(payload))


def test_transcript_provider_maps_llm_json(tmp_path):
    captured = {}

    def transcriber(path):
        captured["path"] = path
        return [{"start": 1.0, "text": "hello"}, {"start": 65.0, "text": "bye"}]

    def llm(prompt):
        captured["prompt"] = prompt
        return valid_payload()

    provider = TranscriptProvider(
        ProviderConfig(gemini_api_key="key"), transcriber=transcriber, llm=llm
    )
    result = provider.summarize(make_asset(tmp_path))

    assert result.executive_summary == "Short summary."
    assert result.conclusions == ("A", "B", "C")
    assert result.timestamps[0].time == "00:01"
    assert "hello" in captured["prompt"]
    assert "01:05" in captured["prompt"]


def test_transcript_provider_requires_audio(tmp_path):
    provider = TranscriptProvider(
        ProviderConfig(gemini_api_key="key"),
        transcriber=lambda path: [],
        llm=lambda prompt: valid_payload(),
    )
    with pytest.raises(NoAudioStreamError):
        provider.summarize(make_asset(tmp_path, has_audio=False))


def test_transcript_provider_rejects_empty_transcript(tmp_path):
    provider = TranscriptProvider(
        ProviderConfig(gemini_api_key="key"),
        transcriber=lambda path: [],
        llm=lambda prompt: valid_payload(),
    )
    with pytest.raises(ProviderError):
        provider.summarize(make_asset(tmp_path))


def test_transcript_provider_invalid_json_raises_provider_error(tmp_path):
    provider = TranscriptProvider(
        ProviderConfig(gemini_api_key="key"),
        transcriber=lambda path: [{"start": 0.0, "text": "hello"}],
        llm=lambda prompt: "not json",
    )
    with pytest.raises(ProviderError):
        provider.summarize(make_asset(tmp_path))


class FakeUploaded:
    name = "files/1"
    state = type("State", (), {"name": "ACTIVE"})()


class FakeFiles:
    def __init__(self):
        self.uploaded = None
        self.deleted = []

    def upload(self, file):
        self.uploaded = file
        return FakeUploaded()

    def delete(self, name):
        self.deleted.append(name)


class FakeModels:
    def __init__(self, text):
        self.text = text
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return type("Response", (), {"text": self.text})()


class FakeClient:
    def __init__(self, text):
        self.files = FakeFiles()
        self.models = FakeModels(text)


def test_multimodal_provider_maps_response_and_deletes_upload(tmp_path):
    client = FakeClient(valid_payload())
    provider = MultimodalProvider(ProviderConfig(gemini_api_key="key"), client=client)

    result = provider.summarize(make_asset(tmp_path))

    assert result.conclusions == ("A", "B", "C")
    assert client.files.uploaded.endswith("clip.mp4")
    assert client.files.deleted == ["files/1"]
    assert client.models.calls[0]["model"] == "gemini-3.5-flash-lite"


def test_multimodal_provider_invalid_json_raises_provider_error(tmp_path):
    client = FakeClient("not json")
    provider = MultimodalProvider(ProviderConfig(gemini_api_key="key"), client=client)
    with pytest.raises(ProviderError):
        provider.summarize(make_asset(tmp_path))


def test_multimodal_provider_failed_upload_state_raises_provider_error(tmp_path):
    class FailedFiles(FakeFiles):
        def upload(self, file):
            self.uploaded = file
            return type(
                "FailedUploaded",
                (),
                {"name": "files/failed", "state": type("State", (), {"name": "FAILED"})()},
            )()

    client = FakeClient(valid_payload())
    client.files = FailedFiles()
    provider = MultimodalProvider(ProviderConfig(gemini_api_key="key"), client=client)

    with pytest.raises(ProviderError, match="failed"):
        provider.summarize(make_asset(tmp_path))
    assert client.files.deleted == ["files/failed"]


def test_transcript_provider_records_transcript_evidence(tmp_path):
    provider = TranscriptProvider(
        ProviderConfig(gemini_api_key="key"),
        transcriber=lambda path: [
            {"start": 0.0, "text": "Intro to FastAPI"},
            {"start": 75.0, "text": "Streaming uploads save memory"},
        ],
        llm=lambda prompt: valid_payload(),
    )
    provider.summarize(make_asset(tmp_path))

    assert provider.last_evidence is not None
    assert provider.last_evidence.grounding == "transcript"
    assert len(provider.last_evidence.chunks) == 2
    assert provider.last_evidence.chunks[1].time == "01:15"
    assert "Streaming uploads" in provider.last_evidence.chunks[1].text


def test_multimodal_provider_records_summary_evidence(tmp_path):
    client = FakeClient(valid_payload())
    provider = MultimodalProvider(ProviderConfig(gemini_api_key="key"), client=client)
    provider.summarize(make_asset(tmp_path))

    assert provider.last_evidence is not None
    assert provider.last_evidence.grounding == "summary"
    assert any("Short summary." in chunk.text for chunk in provider.last_evidence.chunks)


def test_config_whisper_language_env_handling():
    assert ProviderConfig.from_env({}).whisper_language is None
    assert ProviderConfig.from_env({"WHISPER_LANGUAGE": ""}).whisper_language is None
    assert ProviderConfig.from_env({"WHISPER_LANGUAGE": "auto"}).whisper_language is None
    assert ProviderConfig.from_env({"WHISPER_LANGUAGE": "  AUTO "}).whisper_language is None
    assert ProviderConfig.from_env({"WHISPER_LANGUAGE": "EN"}).whisper_language == "en"
    assert (
        ProviderConfig.from_env({"WHISPER_LANGUAGE": "en"})
        .with_overrides(whisper_language="auto")
        .whisper_language
        is None
    )


def test_default_transcriber_passes_explicit_whisper_language(monkeypatch):
    import sys
    import types

    calls = {}

    class FakeWhisperModel:
        def __init__(self, model_name, device=None, compute_type=None):
            calls["init"] = model_name

        def transcribe(self, path, **kwargs):
            calls["kwargs"] = kwargs
            seg = types.SimpleNamespace(start=0.0, text="hello")
            info = types.SimpleNamespace(language="en", language_probability=0.99)
            return [seg], info

    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        types.SimpleNamespace(WhisperModel=FakeWhisperModel),
    )
    stages = []
    provider = TranscriptProvider(
        ProviderConfig(gemini_api_key="key", whisper_language="en"),
        progress=stages.append,
    )
    segments = provider._default_transcriber("clip.mp4")

    assert calls["kwargs"]["language"] == "en"
    assert segments == [{"start": 0.0, "text": "hello"}]
    assert not any("language:" in stage for stage in stages)


def test_default_transcriber_reports_detected_language_when_auto(monkeypatch):
    import sys
    import types

    calls = {}

    class FakeWhisperModel:
        def __init__(self, model_name, device=None, compute_type=None):
            pass

        def transcribe(self, path, **kwargs):
            calls["kwargs"] = kwargs
            seg = types.SimpleNamespace(start=0.0, text="hola")
            info = types.SimpleNamespace(language="es", language_probability=0.655)
            return [seg], info

    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        types.SimpleNamespace(WhisperModel=FakeWhisperModel),
    )
    stages = []
    provider = TranscriptProvider(
        ProviderConfig(gemini_api_key="key", whisper_language=None),
        progress=stages.append,
    )
    provider._default_transcriber("clip.mp4")

    assert "language" not in calls["kwargs"]
    assert "Transcribing (language: es, 66%)" in stages


def test_transcript_provider_chunks_long_transcript(tmp_path):
    segments = [
        {"start": 0, "text": "a" * 80},
        {"start": 60, "text": "b" * 80},
        {"start": 120, "text": "c" * 80},
    ]
    calls = []

    def llm(prompt):
        calls.append(prompt)
        if "CHUNK" in prompt:
            return json.dumps(
                {
                    "chunk_summary": "part",
                    "timestamps": [{"time": "00:01", "description": "x"}],
                    "key_points": ["p"],
                }
            )
        return valid_payload()

    provider = TranscriptProvider(
        ProviderConfig(gemini_api_key="key", transcript_chunk_chars=100),
        transcriber=lambda path: segments,
        llm=llm,
    )
    result = provider.summarize(make_asset(tmp_path))

    assert result.conclusions == ("A", "B", "C")
    assert len(calls) == 4
    assert sum("CHUNK" in prompt for prompt in calls) == 3
    assert any("FINAL" in prompt for prompt in calls)


def test_transcript_provider_reports_chunk_progress(tmp_path):
    segments = [
        {"start": 0, "text": "a" * 80},
        {"start": 60, "text": "b" * 80},
        {"start": 120, "text": "c" * 80},
    ]
    messages = []

    def llm(prompt):
        if "CHUNK" in prompt:
            return json.dumps(
                {"chunk_summary": "part", "timestamps": [], "key_points": []}
            )
        return valid_payload()

    provider = TranscriptProvider(
        ProviderConfig(gemini_api_key="key", transcript_chunk_chars=100),
        transcriber=lambda path: segments,
        llm=llm,
        progress=messages.append,
    )
    provider.summarize(make_asset(tmp_path))

    assert any("Summarizing chunk 1/3" in message for message in messages)
    assert any("Combining partial summaries" in message for message in messages)


class ScriptedModels:
    def __init__(self, scripts):
        self.scripts = list(scripts)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        contents = kwargs.get("contents")
        prompt = contents[0] if isinstance(contents, list) else contents
        for marker, text in self.scripts:
            if marker in prompt:
                return type("Response", (), {"text": text})()
        return type("Response", (), {"text": self.scripts[-1][1]})()


class MultiFakeFiles:
    def __init__(self):
        self.uploaded = []
        self.deleted = []
        self._counter = 0

    def upload(self, file):
        self._counter += 1
        self.uploaded.append(file)
        return type(
            "Uploaded",
            (),
            {
                "name": f"files/{self._counter}",
                "state": type("State", (), {"name": "ACTIVE"})(),
            },
        )()

    def delete(self, name):
        self.deleted.append(name)


class MultiFakeClient:
    def __init__(self, scripts):
        self.files = MultiFakeFiles()
        self.models = ScriptedModels(scripts)


def test_multimodal_provider_segments_long_video(tmp_path):
    workdirs = []

    def segmenter(path, segment_seconds, workdir):
        workdirs.append(Path(workdir))
        files = []
        for index in range(2):
            target = Path(workdir) / f"segment_{index}.mp4"
            target.write_bytes(b"video")
            files.append(target)
        return files

    chunk_payload = json.dumps(
        {
            "chunk_summary": "part",
            "timestamps": [{"time": "00:10", "description": "x"}],
            "key_points": ["p"],
        }
    )
    client = MultiFakeClient(
        [("SEGMENT", chunk_payload), ("FINAL", valid_payload())]
    )
    provider = MultimodalProvider(
        ProviderConfig(gemini_api_key="key", multimodal_segment_seconds=1800),
        client=client,
        segmenter=segmenter,
    )
    result = provider.summarize(make_asset(tmp_path, duration_sec=4000.0))

    assert result.conclusions == ("A", "B", "C")
    assert len(client.models.calls) == 3
    assert len(client.files.deleted) == 2
    assert "30:10" in str(client.models.calls[-1])
    assert not workdirs[0].exists()
