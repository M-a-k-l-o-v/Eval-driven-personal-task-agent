"""transport / credentials / config / base: all with fakes."""

from __future__ import annotations

import urllib.error
from typing import Any

import pytest

from baymax.core.adapters.protocol import ToolContext
from baymax.core.contracts import ErrorType
from baymax.real_tools import transport as transport_mod
from baymax.real_tools.base import RealToolAdapter, ToolFailure, call_idempotency_key
from baymax.real_tools.config import (
    CalendarConfig,
    ClipboardConfig,
    GmailConfig,
    NotionConfig,
)
from baymax.real_tools.credentials import (
    CredentialError,
    EnvCredentialStore,
    GoogleAccessTokenProvider,
    KeychainCredentialStore,
)
from baymax.real_tools.transport import (
    CommandResult,
    TransportError,
    TransportTimeout,
    UrllibTransport,
    get_header,
)

from .fakes import DictStore, FakeRunner, FakeTransport, resp

CTX = ToolContext(trace_id="trace-1")


# ---- credentials ---------------------------------------------------------


async def test_env_store_reads_prefixed_upper_key():
    store = EnvCredentialStore({"BAYMAX_NOTION_TOKEN": "tok"})
    assert await store.get("notion_token") == "tok"
    assert await store.get("missing") is None


async def test_keychain_store_argv_and_newline_strip():
    runner = FakeRunner(CommandResult(0, "refresh-secret\n"))
    store = KeychainCredentialStore(runner)
    assert await store.get("google_refresh_token") == "refresh-secret"
    assert runner.calls == [
        (
            [
                "/usr/bin/security",
                "find-generic-password",
                "-s",
                "baymax",
                "-a",
                "google_refresh_token",
                "-w",
            ],
            None,
        )
    ]


async def test_keychain_not_found_is_none_and_failure_hides_stderr():
    store = KeychainCredentialStore(FakeRunner(CommandResult(44, "", "stderr-SECRET")))
    assert await store.get("k") is None
    store = KeychainCredentialStore(FakeRunner(CommandResult(1, "", "stderr-SECRET")))
    with pytest.raises(CredentialError) as exc:
        await store.get("k")
    assert "SECRET" not in str(exc.value)


def _google_store() -> DictStore:
    return DictStore(
        {
            "google_client_id": "cid",
            "google_client_secret": "csecret",
            "google_refresh_token": "rtoken",
        }
    )


async def test_google_token_refresh_request_and_cache():
    t = FakeTransport(resp(200, {"access_token": "at-1", "expires_in": 3600}))
    now = [0.0]
    provider = GoogleAccessTokenProvider(_google_store(), t, clock=lambda: now[0])
    assert await provider.get_access_token() == "at-1"
    assert await provider.get_access_token() == "at-1"  # cached, no second request
    assert len(t.requests) == 1
    r = t.requests[0]
    assert (r.method, r.url) == ("POST", "https://oauth2.googleapis.com/token")
    assert r.json is None
    assert r.form == {
        "client_id": "cid",
        "client_secret": "csecret",
        "refresh_token": "rtoken",
        "grant_type": "refresh_token",
    }
    now[0] = 3550.0  # inside the 60 s early-expiry window
    t.queue(resp(200, {"access_token": "at-2", "expires_in": 3600}))
    assert await provider.get_access_token() == "at-2"


async def test_google_refresh_rejected_is_credential_error_without_secret():
    t = FakeTransport(resp(400, {"error": "invalid_grant"}))
    provider = GoogleAccessTokenProvider(_google_store(), t)
    with pytest.raises(CredentialError) as exc:
        await provider.get_access_token()
    assert "rtoken" not in str(exc.value) and "csecret" not in str(exc.value)


async def test_google_refresh_5xx_is_transport_error_and_missing_key_named():
    provider = GoogleAccessTokenProvider(_google_store(), FakeTransport(resp(503)))
    with pytest.raises(TransportError):
        await provider.get_access_token()
    empty = GoogleAccessTokenProvider(DictStore({}), FakeTransport())
    with pytest.raises(CredentialError, match="google_client_id"):
        await empty.get_access_token()


def test_google_provider_refuses_env_store():
    with pytest.raises(ValueError, match="Keychain"):
        GoogleAccessTokenProvider(EnvCredentialStore({}), FakeTransport())


# ---- config --------------------------------------------------------------


def test_config_validation():
    with pytest.raises(ValueError):
        NotionConfig(data_source_id="")
    with pytest.raises(ValueError):
        NotionConfig(data_source_id="x", status_map={"open": "a"})
    with pytest.raises(ValueError):
        GmailConfig(sender="not-an-email")
    with pytest.raises(ValueError):
        CalendarConfig(calendar_id="")
    assert ClipboardConfig("127.0.0.1").is_localhost
    assert ClipboardConfig("LocalHost").is_localhost
    assert not ClipboardConfig("0.0.0.0").is_localhost


# ---- base ----------------------------------------------------------------


def test_idempotency_key_is_deterministic_and_input_sensitive():
    a = call_idempotency_key("calendar.create_event", {"a": 1, "b": 2})
    assert a == call_idempotency_key("calendar.create_event", {"b": 2, "a": 1})
    assert a != call_idempotency_key("calendar.create_event", {"a": 1, "b": 3})
    assert a != call_idempotency_key("notion.create_task", {"a": 1, "b": 2})


class _Boom(RealToolAdapter):
    def __init__(self, exc: Exception) -> None:
        super().__init__("clipboard.read")
        self._exc = exc

    async def _execute(self, args: dict[str, Any], ctx: ToolContext):
        raise self._exc


@pytest.mark.parametrize(
    ("exc", "etype", "retryable"),
    [
        (TransportTimeout("x"), ErrorType.TOOL_TIMEOUT, True),
        (TransportError("x"), ErrorType.TOOL_EXECUTION_ERROR, True),
        (CredentialError("credential 'k' is not available"), ErrorType.AUTH_ERROR, False),
        (ToolFailure("nf", ErrorType.NOT_FOUND), ErrorType.NOT_FOUND, False),
        (KeyError("SECRET-in-message"), ErrorType.TOOL_EXECUTION_ERROR, False),
    ],
)
async def test_no_exception_escapes_execute(exc, etype, retryable):
    result = await _Boom(exc).execute({}, CTX)
    assert not result.success
    assert (result.error_type, result.retryable) == (etype, retryable)
    assert "SECRET" not in repr(result)


def test_unknown_tool_name_rejected():
    with pytest.raises(ValueError):
        RealToolAdapter("nope.tool")


async def test_argument_validation_never_echoes_value():
    result = await _Boom(RuntimeError()).execute({"surprise": "SECRET-VALUE"}, CTX)
    assert result.error_type == ErrorType.ARGUMENT_TYPE_ERROR
    assert "SECRET-VALUE" not in repr(result)


# ---- urllib transport (urlopen faked: no network) --------------------------


class _FakeHttpResp:
    status = 200
    headers = {"Content-Type": "application/json"}

    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a: object) -> None:
        return None


async def test_urllib_transport_builds_request_and_parses(monkeypatch: pytest.MonkeyPatch):
    seen: dict[str, Any] = {}

    def fake_urlopen(req, timeout):
        seen.update(url=req.full_url, method=req.get_method(), data=req.data, timeout=timeout)
        return _FakeHttpResp(b'{"ok": true}')

    monkeypatch.setattr(transport_mod.urllib.request, "urlopen", fake_urlopen)
    out = await UrllibTransport(timeout_s=3).request(
        "POST", "https://x.test/a", {"A": "b"}, {"k": 1}
    )
    assert seen == {"url": "https://x.test/a", "method": "POST", "data": b'{"k": 1}', "timeout": 3}
    assert out.status == 200 and out.json == {"ok": True}
    assert get_header(out.headers, "CONTENT-TYPE") == "application/json"


async def test_urllib_transport_rejects_http_and_maps_timeout(monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(TransportError):
        await UrllibTransport().request("GET", "http://x.test", {})

    def boom(req, timeout):
        raise urllib.error.URLError(TimeoutError())

    monkeypatch.setattr(transport_mod.urllib.request, "urlopen", boom)
    with pytest.raises(TransportTimeout):
        await UrllibTransport().request("GET", "https://x.test", {})


# ---- Google OAuth scopes (owner decisions 5 and 6) -------------------------


def test_google_scopes_are_the_least_privilege_set():
    from baymax.real_tools import credentials

    base = "https://www.googleapis.com/auth/"
    assert credentials.GOOGLE_SCOPES == {
        "calendar": (base + "calendar.events.owned",),
        "gmail": (base + "gmail.compose", base + "gmail.metadata"),
        "contacts": (base + "contacts.readonly",),
    }
    assert len(set(credentials.ALL_GOOGLE_SCOPES)) == 4
    # No full-mailbox, full-calendar or send-only scopes.
    for scope in credentials.ALL_GOOGLE_SCOPES:
        assert not scope.endswith(("/gmail.modify", "/gmail.send", "/calendar", "mail.google.com/"))
    doc = credentials.__doc__ or ""
    assert '"restricted" scopes' in doc and "expire after 7 days" in doc
