import pytest

from src.cli import main as cli_main
from src.summarizer.errors import (
    BrokenUrlError,
    InvalidPathError,
    NoAudioStreamError,
    ProviderError,
)


class FakeService:
    def __init__(self, output="OUTPUT", error=None):
        self.output = output
        self.error = error
        self.calls = []

    def run(self, source, mode="transcript"):
        self.calls.append((source, mode))
        if self.error is not None:
            raise self.error
        return self.output


def test_parser_defaults():
    args = cli_main.build_parser().parse_args(["video.mp4"])
    assert args.source == "video.mp4"
    assert args.mode == "transcript"
    assert args.output_format == "markdown"
    assert args.output is None


def test_parser_accepts_mode_and_format():
    args = cli_main.build_parser().parse_args(
        ["https://youtu.be/abc", "--mode", "multimodal", "--format", "json"]
    )
    assert args.mode == "multimodal"
    assert args.output_format == "json"


def test_main_success_prints_output(monkeypatch, capsys):
    service = FakeService(output="SUMMARY")
    monkeypatch.setattr(cli_main, "build_service", lambda args: service)

    code = cli_main.main(["video.mp4"])

    assert code == 0
    assert "SUMMARY" in capsys.readouterr().out
    assert service.calls == [("video.mp4", "transcript")]


def test_main_writes_output_file(monkeypatch, tmp_path, capsys):
    service = FakeService(output="SUMMARY")
    monkeypatch.setattr(cli_main, "build_service", lambda args: service)
    target = tmp_path / "summary.md"

    code = cli_main.main(["video.mp4", "--output", str(target)])

    assert code == 0
    assert target.read_text(encoding="utf-8") == "SUMMARY"
    assert capsys.readouterr().out == ""


def test_main_domain_error_returns_nonzero_without_traceback(monkeypatch, capsys):
    service = FakeService(error=InvalidPathError("File not found: x.mp4"))
    monkeypatch.setattr(cli_main, "build_service", lambda args: service)

    code = cli_main.main(["x.mp4"])

    captured = capsys.readouterr()
    assert code == 2
    assert "error: File not found: x.mp4" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize(
    ("error", "expected_code"),
    [
        (InvalidPathError("File not found: x.mp4"), 2),
        (BrokenUrlError("Could not download URL"), 3),
        (NoAudioStreamError("No audio stream"), 4),
        (ProviderError("GEMINI_API_KEY is not set"), 5),
    ],
)
def test_main_maps_domain_errors_to_distinct_exit_codes(
    monkeypatch, capsys, error, expected_code
):
    service = FakeService(error=error)
    monkeypatch.setattr(cli_main, "build_service", lambda args: service)

    code = cli_main.main(["video.mp4"])

    captured = capsys.readouterr()
    assert code == expected_code
    assert f"error: {error}" in captured.err
    assert "Traceback" not in captured.err


def test_main_provider_error_returns_nonzero(monkeypatch, capsys):
    service = FakeService(error=ProviderError("GEMINI_API_KEY is not set"))
    monkeypatch.setattr(cli_main, "build_service", lambda args: service)

    code = cli_main.main(["video.mp4", "--mode", "multimodal"])

    assert code == 5
    assert "GEMINI_API_KEY is not set" in capsys.readouterr().err


def test_main_validates_missing_path_before_provider_credentials(monkeypatch, capsys, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(cli_main, "_load_dotenv", lambda: None)

    missing = tmp_path / "does-not-exist.mp4"
    code = cli_main.main([str(missing)])

    captured = capsys.readouterr()
    assert code == 2
    assert "File not found" in captured.err
    assert "Traceback" not in captured.err


def test_parser_rejects_unknown_mode():
    with pytest.raises(SystemExit):
        cli_main.build_parser().parse_args(["video.mp4", "--mode", "audio"])


def test_parser_accepts_whisper_language():
    args = cli_main.build_parser().parse_args(
        ["video.mp4", "--whisper-language", "en"]
    )
    assert args.whisper_language == "en"
