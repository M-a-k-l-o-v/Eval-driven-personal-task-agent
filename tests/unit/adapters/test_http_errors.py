"""map_http_error: one assertion per row of TOOL_CONTRACTS_V2 C7."""

from __future__ import annotations

import pytest

from baymax.core.adapters.http_errors import map_http_error, parse_retry_after
from baymax.core.contracts import ErrorType


@pytest.mark.parametrize(
    ("status", "hint", "expected"),
    [
        (401, None, (ErrorType.AUTH_ERROR, False)),
        (403, None, (ErrorType.AUTH_ERROR, False)),
        (403, "insufficient_scope", (ErrorType.AUTH_ERROR, False)),
        (403, "quota", (ErrorType.RATE_LIMITED, True)),
        (404, None, (ErrorType.NOT_FOUND, False)),
        (409, None, (ErrorType.CONFLICT, False)),
        (412, None, (ErrorType.CONFLICT, False)),
        (429, None, (ErrorType.RATE_LIMITED, True)),
        (500, None, (ErrorType.TOOL_EXECUTION_ERROR, True)),
        (503, None, (ErrorType.TOOL_EXECUTION_ERROR, True)),
        (400, None, (ErrorType.TOOL_EXECUTION_ERROR, False)),
        (None, None, (ErrorType.TOOL_TIMEOUT, True)),
    ],
)
def test_status_mapping(status, hint, expected):
    error_type, retryable, _ = map_http_error(status, scope_hint=hint)
    assert (error_type, retryable) == expected


def test_retry_after_seconds_honoured_on_429():
    assert map_http_error(429, retry_after="7")[2] == 7.0


def test_retry_after_ignored_on_non_retry_statuses():
    assert map_http_error(401, retry_after="7")[2] is None


def test_parse_retry_after_garbage_and_negative():
    assert parse_retry_after("soon") is None
    assert parse_retry_after(-3) == 0.0
    assert parse_retry_after(None) is None
