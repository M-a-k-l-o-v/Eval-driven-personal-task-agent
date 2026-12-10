"""Fakes for the three injected interfaces. No network, no Keychain, no clipboard."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from baymax.real_tools.transport import CommandResult, HttpResponse, TransportTimeout

SECRET_TOKEN = "SECRET-ACCESS-TOKEN-123"


@dataclass
class RecordedRequest:
    method: str
    url: str
    headers: dict[str, str]
    json: Any
    form: dict[str, str] | None


class FakeTransport:
    """Replays queued responses in order (an Exception instance is raised) and records calls."""

    def __init__(self, *responses: HttpResponse | Exception) -> None:
        self._queue = list(responses)
        self.requests: list[RecordedRequest] = []

    def queue(self, *responses: HttpResponse | Exception) -> None:
        self._queue.extend(responses)

    async def request(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        json: Any = None,
        *,
        form: Mapping[str, str] | None = None,
    ) -> HttpResponse:
        self.requests.append(
            RecordedRequest(method, url, dict(headers), json, dict(form) if form else None)
        )
        if not self._queue:
            raise AssertionError(f"unexpected request {method} {url}")
        item = self._queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def resp(status: int = 200, body: Any = None, **headers: str) -> HttpResponse:
    return HttpResponse(
        status=status, headers={k.replace("_", "-"): v for k, v in headers.items()}, json=body
    )


def timeout() -> TransportTimeout:
    return TransportTimeout("request timed out")


class FakeAuth:
    def __init__(self, token: str = SECRET_TOKEN) -> None:
        self.token = token
        self.invalidated = 0

    async def get_access_token(self) -> str:
        return self.token

    def invalidate(self) -> None:
        self.invalidated += 1


class FakeRunner:
    """Replays queued `CommandResult`s and records argv / stdin."""

    def __init__(self, *results: CommandResult | Exception) -> None:
        self._queue = list(results)
        self.calls: list[tuple[list[str], str | None]] = []

    async def run(
        self, argv: Sequence[str], *, stdin: str | None = None, timeout_s: float = 5.0
    ) -> CommandResult:
        self.calls.append((list(argv), stdin))
        if not self._queue:
            raise AssertionError(f"unexpected command {list(argv)}")
        item = self._queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class DictStore:
    def __init__(self, values: dict[str, str]) -> None:
        self.values = values

    async def get(self, key: str) -> str | None:
        return self.values.get(key)
