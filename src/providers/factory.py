"""Provider factory implementing the Strategy selection."""

from src.summarizer.errors import ProviderError

from .base import ProviderConfig, SummarizerProvider
from .multimodal_provider import MultimodalProvider
from .transcript_provider import TranscriptProvider


class ProviderFactory:
    @staticmethod
    def create(mode: str, config: ProviderConfig | None = None) -> SummarizerProvider:
        config = config or ProviderConfig.from_env()
        normalized = (mode or "").strip().lower()

        if normalized == "transcript":
            if config.transcriber not in {"gemini", "whisper"}:
                raise ProviderError(
                    f"Unsupported TRANSCRIBER: {config.transcriber}. Use 'gemini' or 'whisper'."
                )
            if config.transcriber == "gemini" and not config.gemini_api_key:
                raise ProviderError(
                    "GEMINI_API_KEY or GOOGLE_API_KEY is not set. Add one to .env."
                )
            if config.text_llm not in {"gemini", "deepseek"}:
                raise ProviderError(
                    f"Unsupported TEXT_LLM_PROVIDER: {config.text_llm}. Use 'gemini' or 'deepseek'."
                )
            if config.text_llm == "deepseek" and not config.deepseek_api_key:
                raise ProviderError(
                    "DEEPSEEK_API_KEY is not set. Add it to .env to use DeepSeek."
                )
            if config.text_llm == "gemini" and not config.gemini_api_key:
                raise ProviderError(
                    "GEMINI_API_KEY or GOOGLE_API_KEY is not set. Add one to .env."
                )
            return TranscriptProvider(config)

        if normalized == "multimodal":
            if not config.gemini_api_key:
                raise ProviderError(
                    "GEMINI_API_KEY or GOOGLE_API_KEY is not set. Multimodal mode requires Gemini."
                )
            return MultimodalProvider(config)

        raise ValueError(f"Unknown mode: {mode}. Use 'transcript' or 'multimodal'.")
