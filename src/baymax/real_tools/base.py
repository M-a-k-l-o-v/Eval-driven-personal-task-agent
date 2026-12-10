"""Shared plumbing for real tool adapters.

`RealToolAdapter.execute` is the single place where errors are turned into a
`ToolCallResult`, so no exception escapes to the dispatcher. Error strings never
contain message bodies, draft text, clipboard text, tokens or provider messages: only
the provider name, HTTP status and a short machine code.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote, urlencode

from jsonschema import Draft202012Validator

from baymax.core.adapters.http_errors import map_http_error
from baymax.core.adapters.protocol import (
    ToolAdapterBase,
    ToolContext,
    ToolKind,
    canonical_arguments,
)
from baymax.core.contracts import ActionLogEntry, ErrorType, ToolCallResult, UndoResult
from baymax.core.tools.registry import TOOL_CONTRACT_V2, TOOL_INFO_V2
from baymax.real_tools.credentials import AccessTokenProvider, CredentialError
from baymax.real_tools.transport import (
    HttpResponse,
    HttpTransport,
    TransportError,
    TransportTimeout,
    get_header,
)

_SAFE_CODE = re.compile(r"^[A-Za-z0-9_]{1,64}$")


class ToolFailure(Exception):
    """Early exit from a tool adapter body. Carries the fields of a failed result."""

    def __init__(
        self,
        error: str,
        error_type: ErrorType,
        *,
        retryable: bool = False,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(error)
        self.error = error
        self.error_type = error_type
        self.retryable = retryable
        self.retry_after_s = retry_after_s


def argument_failure(detail: str) -> ToolFailure:
    return ToolFailure(detail, ErrorType.ARGUMENT_TYPE_ERROR)


def http_failure(
    provider: str, resp: HttpResponse, *, code: str | None = None, scope_hint: str | None = None
) -> ToolFailure:
    """Map a non-success response with `map_http_error` (C7)."""
    error_type, retryable, retry_after = map_http_error(
        resp.status, get_header(resp.headers, "retry-after"), scope_hint
    )
    text = f"{provider} returned HTTP {resp.status}"
    if code and _SAFE_CODE.match(code):
        text += f" ({code})"
    return ToolFailure(text, error_type, retryable=retryable, retry_after_s=retry_after)


def google_error_info(resp: HttpResponse) -> tuple[str | None, str | None]:
    """(status code string, scope hint) from a Google error body. Never the message."""
    body = resp.json
    if not isinstance(body, dict):
        return None, None
    error = body.get("error")
    if not isinstance(error, dict):
        return None, None
    status = error.get("status")
    hint: str | None = None
    for item in error.get("errors") or []:
        reason = str(item.get("reason", "")).lower() if isinstance(item, dict) else ""
        if "ratelimit" in reason or "quota" in reason:
            hint = "quota"
    return (status if isinstance(status, str) else None), hint


def notion_error_code(resp: HttpResponse) -> str | None:
    body = resp.json
    if isinstance(body, dict) and isinstance(body.get("code"), str):
        return body["code"]
    return None


def call_idempotency_key(tool: str, args: Mapping[str, Any]) -> str:
    """Deterministic key for one logical call: same tool + canonical arguments, same key.

    DECISION (tool-contract/2, owner decision 1): the key is derived from the tool name and
    the canonical arguments ONLY, not from the trace id. A dispatcher retry reuses it, and so
    does the same call in a later request: that later call finds the earlier record (see
    `calendar.create_event`, which reports it as `already_existed`).
    """
    return hashlib.sha256(f"{tool}\x00{canonical_arguments(args)}".encode()).hexdigest()


def path_segment(value: str) -> str:
    """Percent-encode one URL path segment (so an id cannot add path parts)."""
    return quote(value, safe="")


class RealToolAdapter(ToolAdapterBase):
    """Base for tool adapters of tools in TOOL_CONTRACT_V2.

    Flags (kind, reversible, requires_verification, enabled) come from the registry
    so they cannot drift from the contract.
    """

    def __init__(self, name: str, *, timeout_s: float = 10.0, idempotent: bool = False) -> None:
        info = TOOL_INFO_V2.get(name)
        if info is None:
            raise ValueError(f"'{name}' is not in tool-contract/2")
        kind: ToolKind = "read" if info.kind == "read" else "write"
        super().__init__(
            name=name,
            kind=kind,
            reversible=info.reversible,
            idempotent=idempotent,
            timeout_s=timeout_s,
            deletes=info.kind == "delete",
        )
        if self.requires_verification != info.requires_verification:
            raise ValueError(f"'{name}': requires_verification disagrees with the registry")
        self.enabled = info.enabled
        self._validator = Draft202012Validator(TOOL_CONTRACT_V2[name])

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        try:
            if not self.enabled:
                raise ToolFailure(f"{self.name} is not enabled", ErrorType.PLAN_VALIDATION_ERROR)
            self._validate(args)
            return await self._execute(args, ctx)
        except ToolFailure as failure:
            return self._failed(failure)
        except TransportTimeout:
            return self._failed(self._timeout())
        except TransportError:
            return self._failed(
                ToolFailure("network error", ErrorType.TOOL_EXECUTION_ERROR, retryable=True)
            )
        except CredentialError as exc:  # message names the key only
            return self._failed(ToolFailure(str(exc), ErrorType.AUTH_ERROR))
        except Exception as exc:  # no exception may escape; type name only, no message
            return self._failed(
                ToolFailure(f"unexpected {type(exc).__name__}", ErrorType.TOOL_EXECUTION_ERROR)
            )

    async def undo(self, entry: ActionLogEntry) -> UndoResult:
        if self.kind == "read":
            return UndoResult(success=False, tool=self.name, error="reads have nothing to undo")
        try:
            await self._undo(entry)
            return UndoResult(success=True, tool=self.name)
        except ToolFailure as failure:
            return UndoResult(success=False, tool=self.name, error=failure.error)
        except TransportTimeout:
            return UndoResult(success=False, tool=self.name, error="undo timed out")
        except TransportError:
            return UndoResult(success=False, tool=self.name, error="network error")
        except CredentialError as exc:
            return UndoResult(success=False, tool=self.name, error=str(exc))
        except Exception as exc:
            return UndoResult(
                success=False, tool=self.name, error=f"unexpected {type(exc).__name__}"
            )

    # -- to implement ----------------------------------------------------

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        raise NotImplementedError

    async def _undo(self, entry: ActionLogEntry) -> None:
        raise NotImplementedError

    # -- helpers ---------------------------------------------------------

    def _validate(self, args: Mapping[str, Any]) -> None:
        errors = sorted(self._validator.iter_errors(dict(args)), key=lambda e: list(e.path))
        if errors:
            first = errors[0]
            where = ".".join(str(p) for p in first.path) or "<arguments>"
            # keyword only; the offending value is never echoed
            raise argument_failure(f"invalid arguments at {where}: failed '{first.validator}'")

    @staticmethod
    def _timeout() -> ToolFailure:
        return ToolFailure("request timed out", ErrorType.TOOL_TIMEOUT, retryable=True)

    def _failed(self, failure: ToolFailure) -> ToolCallResult:
        return ToolCallResult(
            success=False,
            tool=self.name,
            error=failure.error,
            error_type=failure.error_type,
            retryable=failure.retryable,
            retry_after_s=failure.retry_after_s,
        )

    def _ok(self, data: dict[str, Any], external_id: str | None = None) -> ToolCallResult:
        return ToolCallResult(success=True, tool=self.name, data=data, external_id=external_id)


class GoogleClient:
    """Authenticated JSON calls to a Google API through the injected transport."""

    def __init__(self, transport: HttpTransport, auth: AccessTokenProvider) -> None:
        self._transport = transport
        self._auth = auth

    async def call(
        self,
        method: str,
        url: str,
        *,
        query: Mapping[str, str | int] | list[tuple[str, str]] | None = None,
        body: Any = None,
    ) -> HttpResponse:
        token = await self._auth.get_access_token()
        full = f"{url}?{urlencode(query)}" if query else url
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        resp = await self._transport.request(method, full, headers, body)
        if resp.status == 401:
            self._auth.invalidate()
        return resp

    @staticmethod
    def check(provider: str, resp: HttpResponse, ok: tuple[int, ...] = (200,)) -> None:
        if resp.status in ok:
            return
        code, hint = google_error_info(resp)
        raise http_failure(provider, resp, code=code, scope_hint=hint)
