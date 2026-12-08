from src.providers.chunking import chunk_segments


def segment(start, text):
    return {"start": start, "text": text}


def test_short_transcript_stays_in_one_chunk():
    chunks = chunk_segments([segment(0, "hello")], max_chars=1000)
    assert len(chunks) == 1
    assert "[00:00] hello" in chunks[0]


def test_empty_transcript_returns_no_chunks():
    assert chunk_segments([], max_chars=1000) == []


def test_long_transcript_splits_with_overlap():
    segments = [
        segment(0, "a" * 80),
        segment(60, "b" * 80),
        segment(120, "c" * 80),
    ]
    chunks = chunk_segments(segments, max_chars=100, overlap_segments=1)

    assert len(chunks) == 3
    assert "[00:00]" in chunks[0]
    assert "[00:00]" in chunks[1] and "[01:00]" in chunks[1]
    assert "[01:00]" in chunks[2] and "[02:00]" in chunks[2]


def test_single_oversized_segment_is_kept():
    chunks = chunk_segments([segment(0, "x" * 500)], max_chars=100)
    assert len(chunks) == 1
    assert "x" * 500 in chunks[0]
