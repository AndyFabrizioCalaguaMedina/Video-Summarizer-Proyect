"""Command-line entry point: python -m src.cli.main SOURCE."""

import argparse
import sys
from pathlib import Path

from src.ingestor.factory import create_ingestor
from src.providers.base import ProviderConfig
from src.providers.factory import ProviderFactory
from src.summarizer.errors import AppError
from src.summarizer.formatters import JsonFormatter, MarkdownFormatter
from src.summarizer.pipeline import VideoSummarizerService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="video-summarizer",
        description="Summarize a local video file or a YouTube URL.",
    )
    parser.add_argument("source", help="Local video path or YouTube URL")
    parser.add_argument(
        "--mode",
        choices=("transcript", "multimodal"),
        default="transcript",
        help="Summarization strategy (default: transcript)",
    )
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format (default: markdown)",
    )
    parser.add_argument(
        "--output", "-o", help="Write the result to this file instead of stdout"
    )
    parser.add_argument("--model", help="Override GEMINI_MODEL")
    parser.add_argument(
        "--text-llm",
        choices=("gemini", "deepseek"),
        help="Override TEXT_LLM_PROVIDER for transcript mode",
    )
    parser.add_argument(
        "--whisper-model", help="Override WHISPER_MODEL for transcript mode"
    )
    parser.add_argument(
        "--whisper-language",
        metavar="CODE",
        help="Override WHISPER_LANGUAGE (e.g. en, es, or auto) for transcript mode",
    )
    return parser


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def build_service(args: argparse.Namespace) -> VideoSummarizerService:
    _load_dotenv()
    config = ProviderConfig.from_env().with_overrides(
        gemini_model=args.model,
        text_llm=args.text_llm,
        whisper_model=args.whisper_model,
        whisper_language=args.whisper_language,
    )
    ingestor = create_ingestor(args.source, ffprobe_path=config.ffprobe_path)
    provider_factory = lambda: ProviderFactory.create(args.mode, config)
    formatter = JsonFormatter() if args.output_format == "json" else MarkdownFormatter()
    return VideoSummarizerService(ingestor, provider_factory, formatter)


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        service = build_service(args)
        output = service.run(args.source, mode=args.mode)
    except AppError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        return 130

    if args.output:
        try:
            Path(args.output).write_text(output, encoding="utf-8")
        except OSError as exc:
            print(f"error: could not write output file: {exc}", file=sys.stderr)
            return 2
    else:
        sys.stdout.write(output)
        if not output.endswith("\n"):
            sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
