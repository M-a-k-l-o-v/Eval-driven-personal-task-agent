"""HTTP status -> (ErrorType, retryable, retry_after_s) (TOOL_CONTRACTS_V2 C7).

`retryable` here means "the failure is transient". Whether retrying is SAFE
(reads and deduplicable writes only, D1) is decided in one place:
`dispatcher.should_retry`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from baymax.core.contracts import ErrorType

# scope_hint values on a 403 that mean "quota exhausted", not "missing scope".
_QUOTA_HINTS = frozenset({"quota", "rate_limit", "rate_limited", "user_rate_limit"})


def parse_retry_after(
    value: str | float | int | None, *, now: datetime | None = None
) -> float | None:
    """Parse a Retry-After header (delta-seconds or HTTP-date) into seconds."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    text = value.strip()
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    current = now or datetime.now(timezone.utc)
    return max(0.0, (when - current).total_seconds())


def map_http_error(
    status: int | None,
    retry_after: str | float | int | None = None,
    scope_hint: str | None = None,
) -> tuple[ErrorType, bool, float | None]:
    """Map an HTTP status to (error type, transient?, seconds to wait).

    `status=None` means the request timed out before any response.
    """
    wait = parse_retry_after(retry_after)
    if status is None or status == 408:
        return ErrorType.TOOL_TIMEOUT, True, wait
    if status == 401:
        return ErrorType.AUTH_ERROR, False, None
    if status == 403:
        if scope_hint is not None and scope_hint.lower() in _QUOTA_HINTS:
            return ErrorType.RATE_LIMITED, True, wait
        return ErrorType.AUTH_ERROR, False, None
    if status == 404:
        return ErrorType.NOT_FOUND, False, None
    if status in (409, 412):
        return ErrorType.CONFLICT, False, None
    if status == 429:
        return ErrorType.RATE_LIMITED, True, wait
    if 500 <= status <= 599:
        return ErrorType.TOOL_EXECUTION_ERROR, True, wait
    # Any other 4xx (400, 422, ...) is a request we built wrongly: do not retry.
    return ErrorType.TOOL_EXECUTION_ERROR, False, None
