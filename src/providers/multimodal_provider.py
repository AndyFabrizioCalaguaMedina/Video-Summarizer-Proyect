"""Multimodal mode: google-genai Files API upload plus structured output."""

from src.ingestor.base import MediaAsset
from src.summarizer.errors import ProviderError

from .base import ProviderConfig, SummarizerProvider, SummaryResult, parse_summary_payload

PROMPT = """Analyze the attached video and return only a JSON object with this exact shape:
{
  "executive_summary": "one paragraph",
  "timestamps": [{"time": "MM:SS", "description": "what happens"}],
  "conclusions": ["first", "second", "third"]
}
Rules: exactly 3 conclusions; timestamps use MM:SS; no markdown fences; no extra keys."""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "executive_summary": {"type": "string"},
        "timestamps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "time": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["time", "description"],
            },
        },
        "conclusions": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 3,
            "maxItems": 3,
        },
    },
    "required": ["executive_summary", "timestamps", "conclusions"],
}


class MultimodalProvider(SummarizerProvider):
    """Send the media file directly to Gemini and parse structured output."""

    def __init__(self, config: ProviderConfig, client=None):
        self._config = config
        self._client = client

    def summarize(self, asset: MediaAsset) -> SummaryResult:
        client = self._client or self._build_client()
        uploaded = None
        try:
            uploaded = client.files.upload(file=str(asset.path))
            self._wait_until_active(client, uploaded)
            response = client.models.generate_content(
                model=self._config.gemini_model,
                contents=[PROMPT, uploaded],
                config={
                    "response_mime_type": "application/json",
                    "response_schema": RESPONSE_SCHEMA,
                },
            )
            return parse_summary_payload(response.text or "")
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"Multimodal request failed: {exc}") from exc
        finally:
            if uploaded is not None:
                try:
                    client.files.delete(name=uploaded.name)
                except Exception:
                    pass

    def _build_client(self):
        try:
            from google import genai
        except ImportError as exc:
            raise ProviderError(
                "google-genai is not installed. Run: pip install -r requirements.txt"
            ) from exc
        return genai.Client(api_key=self._config.gemini_api_key)

    @staticmethod
    def _wait_until_active(client, uploaded, attempts: int = 30, delay: float = 2.0):
        state = getattr(uploaded, "state", None)
        name = getattr(state, "name", state)
        if name == "FAILED":
            raise ProviderError("Uploaded media processing failed.")
        if name != "PROCESSING":
            return
        import time

        for _ in range(attempts):
            time.sleep(delay)
            uploaded = client.files.get(name=uploaded.name)
            state = getattr(uploaded, "state", None)
            name = getattr(state, "name", state)
            if name == "FAILED":
                raise ProviderError("Uploaded media processing failed.")
            if name != "PROCESSING":
                return
        raise ProviderError("Uploaded media did not finish processing in time.")
