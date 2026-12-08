"""Domain errors shared by the CLI, ingestor, providers and pipeline."""


class AppError(Exception):
    """Base class for every error the CLI can present without a traceback."""

    exit_code: int = 2


class InvalidPathError(AppError):
    """The local source is missing, is not a file, or is not a readable video."""

    exit_code: int = 2


class BrokenUrlError(AppError):
    """The URL is not a supported YouTube URL or cannot be downloaded."""

    exit_code: int = 3


class NoAudioStreamError(AppError):
    """Transcript mode needs an audio stream and the media has none."""

    exit_code: int = 4


class IngestionError(AppError):
    """The ingestion toolchain (for example ffprobe) is unavailable or failed."""

    exit_code: int = 2


class ProviderError(AppError):
    """A summarization provider is misconfigured, unavailable, or returned bad data."""

    exit_code: int = 5
