"""Split timestamped transcript segments into LLM-sized chunks."""

from .base import format_mmss


def _segment_value(segment, key, default=None):
    if isinstance(segment, dict):
        return segment.get(key, default)
    return getattr(segment, key, default)


def chunk_segments(segments, max_chars: int = 12000, overlap_segments: int = 1):
    """Group segments into overlapping timestamped text chunks.

    ``max_chars`` is a soft limit: a chunk may exceed it when a single
    segment is larger or when overlap is carried into the next chunk.
    """
    lines = []
    for segment in segments or []:
        start = _segment_value(segment, "start", 0.0) or 0.0
        text = str(_segment_value(segment, "text", "")).strip()
        if text:
            lines.append(f"[{format_mmss(start)}] {text}")

    if not lines:
        return []

    chunks = []
    current = []
    size = 0
    for line in lines:
        if current and size + len(line) + 1 > max_chars:
            chunks.append("\n".join(current))
            current = current[-overlap_segments:] if overlap_segments > 0 else []
            size = sum(len(item) + 1 for item in current)
        current.append(line)
        size += len(line) + 1

    if current:
        chunks.append("\n".join(current))
    return chunks
