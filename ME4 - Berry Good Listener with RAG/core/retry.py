#!/usr/bin/env python3
"""
Transient Error Retry / Exponential Backoff Helper for Berry Good Listener w/ RAG (ME4).
Handles transient Gemini API / HTTP failures (504 GatewayTimeout, 503 ServiceUnavailable,
502 BadGateway, 500 Internal, 429 ResourceExhausted, read timeouts, connection resets)
while failing fast on permanent client errors (400, 401, 403, 404).
"""

from __future__ import annotations

import random
import time
from typing import Callable, TypeVar

T = TypeVar("T")

TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
_TRANSIENT_MARKERS = (
    "504",
    "503",
    "502",
    "500",
    "429",
    "deadline_exceeded",
    "deadline exceeded",
    "gateway timeout",
    "gateway_timeout",
    "service unavailable",
    "unavailable",
    "temporarily unavailable",
    "resource_exhausted",
    "rate limit",
    "timed out",
    "timeout",
    "connection reset",
    "connection aborted",
    "remote protocol error",
)
_PERMANENT_CODES = frozenset({400, 401, 403, 404, 422})


def is_transient_api_error(exc: BaseException) -> bool:
    """Returns True if `exc` represents a retryable transient server/network error."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True

    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            if val in _PERMANENT_CODES:
                return False
            if val in TRANSIENT_HTTP_CODES:
                return True

    resp = getattr(exc, "response", None)
    if resp is not None:
        sc = getattr(resp, "status_code", None)
        if isinstance(sc, int):
            if sc in _PERMANENT_CODES:
                return False
            if sc in TRANSIENT_HTTP_CODES:
                return True

    msg = f"{type(exc).__name__}: {exc}".lower()
    if any(f"{c} " in msg or f" {c}" in msg or f"({c}" in msg for c in _PERMANENT_CODES):
        # Guard against permanent errors that happen to contain words like "timeout"
        if not any(tok in msg for tok in ("504", "503", "502", "429", "deadline_exceeded")):
            return False
    return any(marker in msg for marker in _TRANSIENT_MARKERS)


def call_with_retry(
    fn: Callable[[], T],
    *,
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 8.0,
    label: str = "API call",
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """
    Executes `fn()` with jittered exponential backoff on transient errors (504/503/502/500/429).
    Non-transient errors propagate immediately on the first failure.
    """
    attempts = max(1, int(max_attempts))
    last_exc: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= attempts or not is_transient_api_error(exc):
                raise
            delay = min(max_delay, base_delay * (2.0 ** (attempt - 1)))
            jitter = random.uniform(0.0, delay * 0.25)
            wait_s = round(delay + jitter, 2)
            print(
                f"🔁 [RETRY]: {label} transient error ({type(exc).__name__}: {str(exc)[:120]}); "
                f"retrying {attempt + 1}/{attempts} in {wait_s:.2f}s...",
                flush=True,
            )
            sleep_fn(wait_s)
    assert last_exc is not None
    raise last_exc
