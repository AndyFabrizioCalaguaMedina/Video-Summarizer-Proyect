"""Transient provider error retry helper with exponential backoff."""

import time
from typing import Callable, Sequence, TypeVar

T = TypeVar("T")

DEFAULT_RETRY_DELAYS: tuple[float, ...] = (5.0, 15.0, 30.0)
_TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_TRANSIENT_MARKERS = (
    "503",
    "unavailable",
    "429",
    "resource_exhausted",
    "overloaded",
    "high demand",
    "try again later",
    "502",
    "504",
)


def is_transient_error(exc: Exception) -> bool:
    """Return True when an exception looks like a temporary provider overload/rate limit."""
    for attr in ("code", "status_code"):
        status = getattr(exc, attr, None)
        if isinstance(status, int) and status in _TRANSIENT_STATUS_CODES:
            return True
    message = str(exc).lower()
    return any(marker in message for marker in _TRANSIENT_MARKERS)


def call_with_retry(
    fn: Callable[[], T],
    delays: Sequence[float] = DEFAULT_RETRY_DELAYS,
    sleep: Callable[[float], None] = time.sleep,
    on_retry: Callable[[int, int, float, Exception], None] | None = None,
) -> T:
    """Call fn(), retrying on transient provider errors with the configured delays."""
    total_retries = len(delays)
    for attempt in range(total_retries + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt >= total_retries or not is_transient_error(exc):
                raise
            delay = delays[attempt]
            if on_retry is not None:
                on_retry(attempt + 1, total_retries, delay, exc)
            sleep(delay)
    raise AssertionError("unreachable")
