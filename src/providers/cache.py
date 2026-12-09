"""Content-addressed disk cache for timestamped transcript segments."""

import hashlib
import json
import os
import uuid
from pathlib import Path

_SAMPLE_BYTES = 1024 * 1024  # 1 MiB


def compute_content_key(file_path: str | Path) -> str:
    """Compute a fast content-based SHA-256 key from size + first/middle/last 1 MiB."""
    path = Path(file_path)
    size = path.stat().st_size
    hasher = hashlib.sha256()
    hasher.update(f"{size}:".encode("ascii"))

    offsets = (
        0,
        max(0, (size - _SAMPLE_BYTES) // 2),
        max(0, size - _SAMPLE_BYTES),
    )
    with path.open("rb") as handle:
        for offset in offsets:
            handle.seek(offset)
            hasher.update(handle.read(_SAMPLE_BYTES))

    return hasher.hexdigest()


class TranscriptCache:
    """Atomic JSON file cache for transcribed segments keyed by media content."""

    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)

    def path_for(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    @staticmethod
    def part_key(key: str, part_index: int, chunk_seconds: int) -> str:
        return f"{key}.chunk{chunk_seconds}.p{part_index:03d}"

    def load_part(
        self, key: str, part_index: int, chunk_seconds: int
    ) -> list[dict] | None:
        return self.load(self.part_key(key, part_index, chunk_seconds))

    def save_part(
        self, key: str, part_index: int, chunk_seconds: int, segments: list[dict]
    ) -> Path | None:
        return self.save(self.part_key(key, part_index, chunk_seconds), segments)

    def clear_parts(self, key: str, chunk_seconds: int) -> None:
        try:
            pattern = f"{key}.chunk{chunk_seconds}.p*.json"
            for part_file in self.cache_dir.glob(pattern):
                part_file.unlink(missing_ok=True)
        except OSError:
            pass

    def load(self, key: str) -> list[dict] | None:
        target = self.path_for(key)
        try:
            raw = target.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None

        items = data.get("segments") if isinstance(data, dict) else data
        if not isinstance(items, list) or not items:
            return None

        segments: list[dict] = []
        for item in items:
            if not isinstance(item, dict):
                return None
            if "start" not in item or "text" not in item:
                return None
            try:
                start = max(0.0, float(item["start"]))
            except (TypeError, ValueError):
                return None
            text = str(item["text"]).strip()
            if not text:
                continue
            segments.append({"start": start, "text": text})

        return segments or None

    def save(self, key: str, segments: list[dict]) -> Path | None:
        target = self.path_for(key)
        tmp_path = None
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = self.cache_dir / f".{key}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
            payload = json.dumps({"segments": segments}, ensure_ascii=False)
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, target)
            return target
        except Exception:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            return None
