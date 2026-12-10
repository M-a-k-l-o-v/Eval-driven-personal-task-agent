"""Injected interfaces for external effects: HTTP and local commands.

Nothing here runs at import time. `UrllibTransport` and `SubprocessRunner` are the
production implementations; tests use fakes of the two Protocols.
"""

from __future__ import annotations

import asyncio
import json as _json
import os
import socket
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol


class TransportError(Exception):
    """A request failed before any HTTP response arrived. Message never holds secrets."""


class TransportTimeout(TransportError):
    """The request timed out before any HTTP response arrived."""


@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: Mapping[str, str] = field(default_factory=dict)
    json: Any = None


def get_header(headers: Mapping[str, str], name: str) -> str | None:
    """Case-insensitive header lookup."""
    wanted = name.lower()
    for key, value in headers.items():
        if key.lower() == wanted:
            return value
    return None


class HttpTransport(Protocol):
    async def request(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        json: Any = None,
        *,
        form: Mapping[str, str] | None = None,
    ) -> HttpResponse:
        """Send one request. `json` and `form` are mutually exclusive bodies.

        Raises `TransportTimeout` / `TransportError` when no response arrives.
        HTTP error statuses are returned, not raised.
        """
        ...


class UrllibTransport:
    """Stdlib implementation. Blocking `urllib` call run in a worker thread."""

    def __init__(self, timeout_s: float = 10.0) -> None:
        self._timeout_s = timeout_s

    async def request(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        json: Any = None,
        *,
        form: Mapping[str, str] | None = None,
    ) -> HttpResponse:
        return await asyncio.to_thread(self._request_sync, method, url, dict(headers), json, form)

    def _request_sync(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        json: Any,
        form: Mapping[str, str] | None,
    ) -> HttpResponse:
        if not url.startswith("https://"):
            raise TransportError("only https URLs are allowed")
        if json is not None and form is not None:
            raise TransportError("json and form are mutually exclusive")
        data: bytes | None = None
        if json is not None:
            data = _json.dumps(json).encode("utf-8")
        elif form is not None:
            data = urllib.parse.urlencode(form).encode("utf-8")
            headers = {**headers, "Content-Type": "application/x-www-form-urlencoded"}
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_s) as resp:
                return _to_response(resp.status, resp.headers.items(), resp.read())
        except urllib.error.HTTPError as exc:
            return _to_response(exc.code, exc.headers.items(), exc.read())
        except (TimeoutError, socket.timeout):
            raise TransportTimeout("request timed out") from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise TransportTimeout("request timed out") from None
            raise TransportError("connection failed") from None
        except OSError:
            raise TransportError("connection failed") from None


def _to_response(status: int, header_items: Any, raw: bytes) -> HttpResponse:
    headers = {str(k).lower(): str(v) for k, v in header_items}
    body: Any = None
    if raw:
        try:
            body = _json.loads(raw)
        except ValueError:
            body = None
    return HttpResponse(status=status, headers=headers, json=body)


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


class CommandRunner(Protocol):
    async def run(
        self, argv: Sequence[str], *, stdin: str | None = None, timeout_s: float = 5.0
    ) -> CommandResult:
        """Run `argv` (no shell). Raises `TransportTimeout` on timeout."""
        ...


class SubprocessRunner:
    """Production `CommandRunner` using `asyncio.create_subprocess_exec` (no shell)."""

    async def run(
        self, argv: Sequence[str], *, stdin: str | None = None, timeout_s: float = 5.0
    ) -> CommandResult:
        # pbcopy/pbpaste pick their text encoding from the locale; pin it to UTF-8.
        env = {**os.environ, "LC_ALL": "en_US.UTF-8"}
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        try:
            out, err = await asyncio.wait_for(
                proc.communicate(stdin.encode("utf-8") if stdin is not None else None),
                timeout=timeout_s,
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise TransportTimeout("command timed out") from None
        return CommandResult(
            returncode=proc.returncode if proc.returncode is not None else -1,
            stdout=out.decode("utf-8", errors="replace"),
            stderr=err.decode("utf-8", errors="replace"),
        )
