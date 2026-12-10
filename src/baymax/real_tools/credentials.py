"""Credential stores and the Google access-token provider (TOOL_CONTRACTS_V2 C9).

- Notion: internal integration token; env var is fine.
- Google: the refresh token (and OAuth client id/secret) live in the macOS Keychain,
  never in env or the repo. `GoogleAccessTokenProvider` refuses an `EnvCredentialStore`.

Secrets never appear in exception messages: errors name the KEY, never the value, and
never include command stderr.

Google OAuth scopes (`GOOGLE_SCOPES`) are the ones to request when minting the refresh
token; the tool adapters never ask for more.
gmail.compose and gmail.metadata are Google "restricted" scopes; an OAuth app in Testing
status gets refresh tokens that expire after 7 days.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Callable, Mapping
from typing import Protocol

from baymax.real_tools.transport import (
    CommandRunner,
    HttpTransport,
    TransportError,
)

SECURITY_BIN = "/usr/bin/security"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"

KEY_GOOGLE_CLIENT_ID = "google_client_id"
KEY_GOOGLE_CLIENT_SECRET = "google_client_secret"
KEY_GOOGLE_REFRESH_TOKEN = "google_refresh_token"
KEY_NOTION_TOKEN = "notion_token"

# Owner decision 6: least-privilege scopes per Google API used by the tool adapters.
# - calendar.events.owned: events on calendars the user owns (insert/patch/delete/list).
# - gmail.compose: create/delete drafts (send stays disabled in tool-contract/2).
# - gmail.metadata: headers only, no bodies; used to thread a reply (owner decision 5).
# - contacts.readonly: People API searchContacts for gmail.find_contact.
GOOGLE_SCOPES: dict[str, tuple[str, ...]] = {
    "calendar": ("https://www.googleapis.com/auth/calendar.events.owned",),
    "gmail": (
        "https://www.googleapis.com/auth/gmail.compose",
        "https://www.googleapis.com/auth/gmail.metadata",
    ),
    "contacts": ("https://www.googleapis.com/auth/contacts.readonly",),
}
ALL_GOOGLE_SCOPES: tuple[str, ...] = tuple(s for group in GOOGLE_SCOPES.values() for s in group)

_KEYCHAIN_NOT_FOUND = 44  # `security` exit code for "item could not be found"


class CredentialError(Exception):
    """A credential is missing or rejected. Maps to AUTH_ERROR. Never holds a secret."""


class CredentialStore(Protocol):
    async def get(self, key: str) -> str | None: ...


async def require_credential(store: CredentialStore, key: str) -> str:
    value = await store.get(key)
    if not value:
        raise CredentialError(f"credential '{key}' is not available")
    return value


class EnvCredentialStore:
    """Reads `<prefix><KEY>` from an environment mapping (default: `os.environ`)."""

    def __init__(self, environ: Mapping[str, str] | None = None, prefix: str = "BAYMAX_") -> None:
        self._environ = environ
        self._prefix = prefix

    async def get(self, key: str) -> str | None:
        environ = self._environ if self._environ is not None else os.environ
        return environ.get(f"{self._prefix}{key.upper()}") or None


class KeychainCredentialStore:
    """macOS Keychain generic passwords via `/usr/bin/security`, through a `CommandRunner`.

    Item = service `service`, account `key`. Read-only on purpose: writing a secret would
    put it on a command line. Add items yourself with `security add-generic-password -w`
    (prompts for the value).
    """

    def __init__(self, runner: CommandRunner, service: str = "baymax") -> None:
        self._runner = runner
        self._service = service

    async def get(self, key: str) -> str | None:
        result = await self._runner.run(
            [SECURITY_BIN, "find-generic-password", "-s", self._service, "-a", key, "-w"]
        )
        if result.returncode == _KEYCHAIN_NOT_FOUND:
            return None
        if result.returncode != 0:
            raise CredentialError(f"keychain read failed for '{key}' (exit {result.returncode})")
        value = result.stdout[:-1] if result.stdout.endswith("\n") else result.stdout
        return value or None


class AccessTokenProvider(Protocol):
    async def get_access_token(self) -> str: ...

    def invalidate(self) -> None:
        """Drop the cached token (call after a 401)."""
        ...


class GoogleAccessTokenProvider:
    """Exchanges the Keychain refresh token for a short-lived access token, cached."""

    _EARLY_EXPIRY_S = 60.0

    def __init__(
        self,
        store: CredentialStore,
        transport: HttpTransport,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(store, EnvCredentialStore):
            raise ValueError("Google refresh tokens must live in the Keychain, not in env vars")
        self._store = store
        self._transport = transport
        self._clock = clock
        self._token: str | None = None
        self._expires_at = 0.0
        self._lock = asyncio.Lock()

    def invalidate(self) -> None:
        self._token = None

    async def get_access_token(self) -> str:
        async with self._lock:
            if self._token is not None and self._clock() < self._expires_at - self._EARLY_EXPIRY_S:
                return self._token
            client_id = await require_credential(self._store, KEY_GOOGLE_CLIENT_ID)
            client_secret = await require_credential(self._store, KEY_GOOGLE_CLIENT_SECRET)
            refresh_token = await require_credential(self._store, KEY_GOOGLE_REFRESH_TOKEN)
            resp = await self._transport.request(
                "POST",
                GOOGLE_TOKEN_URL,
                {"Accept": "application/json"},
                form={
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "refresh_token": refresh_token,
                    "grant_type": "refresh_token",
                },
            )
            if resp.status in (400, 401, 403):
                raise CredentialError(f"google token refresh rejected (HTTP {resp.status})")
            if not 200 <= resp.status < 300 or not isinstance(resp.json, dict):
                raise TransportError(f"google token endpoint unavailable (HTTP {resp.status})")
            token = resp.json.get("access_token")
            expires_in = resp.json.get("expires_in", 3600)
            if not isinstance(token, str) or not token:
                raise TransportError("google token endpoint returned no access token")
            self._token = token
            self._expires_at = self._clock() + float(expires_in)
            return token
