import pytest


@pytest.fixture(autouse=True)
def isolated_video_cache_dir(tmp_path, monkeypatch):
    """Isolate default transcript cache directory per test so unit tests never cross-pollinate."""
    from src.providers import base as providers_base

    if hasattr(providers_base, "default_cache_dir"):
        monkeypatch.setattr(
            providers_base,
            "default_cache_dir",
            lambda: str(tmp_path / "video-summarizer-cache"),
        )
