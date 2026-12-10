"""Typed config for real tool adapters (TOOL_CONTRACTS_V2 C11).

These values are chosen by the operator, never by the model, and never appear in a
model-facing schema.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

EMAIL_RE = re.compile(r"^[^@\s<>,;\"\\]+@[^@\s<>,;\"\\]+\.[^@\s<>,;\"\\]+$")
LOCALHOST_NAMES = frozenset({"127.0.0.1", "::1", "localhost"})


def _default_status_map() -> Mapping[str, str]:
    return {"open": "Not started", "done": "Done"}


# Notion property types `notion.update_page` may write from a plain value (owner decision 8).
PAGE_PROPERTY_TYPES = frozenset(
    {"rich_text", "number", "checkbox", "select", "status", "date", "url", "email", "phone_number"}
)


# Notion API version sent as the Notion-Version header (owner decision 7). Kept at
# 2025-09-03; `archived` is a deprecated alias there and removed in 2026-03-11, so the tool
# adapters only ever send `in_trash`.
NOTION_API_VERSION = "2025-09-03"


@dataclass(frozen=True)
class NotionConfig:
    data_source_id: str
    title_property: str = "Name"
    status_property: str = "Status"
    due_date_property: str = "Due"
    # "status" (Notion's Status type) or "select"
    status_property_type: Literal["status", "select"] = "status"
    # model value (open/done) -> this database's own option name
    status_map: Mapping[str, str] = field(default_factory=_default_status_map)
    api_version: str = NOTION_API_VERSION
    # notion.create_page parent when the model gives no parent_page_id. None: such a call
    # is rejected with ARGUMENT_TYPE_ERROR.
    default_parent_page_id: str | None = None
    # notion.update_page: the only properties the model may set, Notion property name ->
    # Notion property type (one of PAGE_PROPERTY_TYPES). Empty: title only.
    page_properties: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.data_source_id:
            raise ValueError("data_source_id is required")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", self.api_version):
            raise ValueError("api_version must look like YYYY-MM-DD")
        if self.default_parent_page_id is not None and not self.default_parent_page_id:
            raise ValueError("default_parent_page_id must be None or a page id")
        unknown = set(self.page_properties.values()) - PAGE_PROPERTY_TYPES
        if unknown:
            raise ValueError(f"page_properties has unsupported types: {sorted(unknown)}")
        if set(self.status_map) != {"open", "done"}:
            raise ValueError("status_map must have exactly the keys 'open' and 'done'")


def is_iana_zone(name: str) -> bool:
    """True if stdlib `zoneinfo` knows `name` (tzdata or the system zone database)."""
    if not name:
        return False
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        return False
    return True


@dataclass(frozen=True)
class CalendarConfig:
    calendar_id: str = "primary"
    # Fallback IANA zone when neither the call nor ToolContext.user_time_zone gives one
    # (owner decision 3). None: such a call is rejected with ARGUMENT_TYPE_ERROR.
    default_time_zone: str | None = None

    def __post_init__(self) -> None:
        if not self.calendar_id:
            raise ValueError("calendar_id is required")
        if self.default_time_zone is not None and not is_iana_zone(self.default_time_zone):
            raise ValueError("default_time_zone is not a known IANA zone")


@dataclass(frozen=True)
class GmailConfig:
    sender: str  # the From address of drafts

    def __post_init__(self) -> None:
        if not EMAIL_RE.match(self.sender):
            raise ValueError("sender must be an email address")


@dataclass(frozen=True)
class ClipboardConfig:
    # Host the BAYMAX service is bound to (C14). The clipboard is the machine's own,
    # so the tool adapter only exists when the service is local.
    service_host: str

    @property
    def is_localhost(self) -> bool:
        return self.service_host.lower() in LOCALHOST_NAMES


# ---------------------------------------------------------------------------
# Whole real-tools config, read from the environment.
# ---------------------------------------------------------------------------

_T = TypeVar("_T")

ENV_PREFIX = "BAYMAX_"
DEFAULT_SERVICE_HOST = "127.0.0.1"
DEFAULT_KEYCHAIN_SERVICE = "baymax"


class RealToolsConfigError(ValueError):
    """A real-tools config value from the environment is missing or malformed."""


@dataclass(frozen=True)
class RealToolsConfig:
    """Config for every real tool adapter. Non-secret values only.

    A namespace whose config is None gets no tool adapters (e.g. Notion without a data
    source id). Secrets (Notion token, Google OAuth client and refresh token) are NOT here:
    they live in the macOS Keychain under `keychain_service` (see `credentials.py`).
    """

    notion: NotionConfig | None = None
    calendar: CalendarConfig | None = field(default_factory=CalendarConfig)
    gmail: GmailConfig | None = None
    clipboard: ClipboardConfig | None = field(
        default_factory=lambda: ClipboardConfig(service_host=DEFAULT_SERVICE_HOST)
    )
    keychain_service: str = DEFAULT_KEYCHAIN_SERVICE

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> RealToolsConfig:
        """Build from `BAYMAX_*` variables (default: `os.environ`). Never reads a secret.

        Notion is configured only if BAYMAX_NOTION_DATA_SOURCE_ID is set, Gmail only if
        BAYMAX_GMAIL_SENDER is set. Calendar always is (calendar id defaults to "primary").
        Clipboard is configured with BAYMAX_SERVICE_HOST (default 127.0.0.1); the factory
        skips it when that host is not localhost.

        Raises RealToolsConfigError naming the variable when a value is malformed.
        """
        env = environ if environ is not None else os.environ

        def get(name: str) -> str | None:
            value = env.get(f"{ENV_PREFIX}{name}")
            return value.strip() if value and value.strip() else None

        def build(name: str, factory: Callable[[], _T]) -> _T:
            try:
                return factory()
            except (TypeError, ValueError) as exc:
                raise RealToolsConfigError(f"invalid {name} config: {exc}") from None

        notion: NotionConfig | None = None
        data_source_id = get("NOTION_DATA_SOURCE_ID")
        if data_source_id is not None:
            notion_kwargs: dict[str, Any] = {"data_source_id": data_source_id}
            for attr, var in _NOTION_STRING_VARS.items():
                value = get(var)
                if value is not None:
                    notion_kwargs[attr] = value
            status_open, status_done = get("NOTION_STATUS_OPEN"), get("NOTION_STATUS_DONE")
            if status_open is not None or status_done is not None:
                defaults = _default_status_map()
                notion_kwargs["status_map"] = {
                    "open": status_open or defaults["open"],
                    "done": status_done or defaults["done"],
                }
            raw_props = get("NOTION_PAGE_PROPERTIES")
            if raw_props is not None:
                notion_kwargs["page_properties"] = _parse_page_properties(raw_props)
            notion = build("Notion", lambda: NotionConfig(**notion_kwargs))

        calendar = build(
            "Calendar",
            lambda: CalendarConfig(
                calendar_id=get("CALENDAR_ID") or "primary",
                default_time_zone=get("DEFAULT_TIME_ZONE"),
            ),
        )

        sender = get("GMAIL_SENDER")
        gmail = build("Gmail", lambda: GmailConfig(sender=sender)) if sender else None

        clipboard = ClipboardConfig(service_host=get("SERVICE_HOST") or DEFAULT_SERVICE_HOST)

        return cls(
            notion=notion,
            calendar=calendar,
            gmail=gmail,
            clipboard=clipboard,
            keychain_service=get("KEYCHAIN_SERVICE") or DEFAULT_KEYCHAIN_SERVICE,
        )


# NotionConfig string fields settable from the environment (attribute -> variable suffix).
_NOTION_STRING_VARS: dict[str, str] = {
    "title_property": "NOTION_TITLE_PROPERTY",
    "status_property": "NOTION_STATUS_PROPERTY",
    "due_date_property": "NOTION_DUE_DATE_PROPERTY",
    "status_property_type": "NOTION_STATUS_PROPERTY_TYPE",
    "default_parent_page_id": "NOTION_DEFAULT_PARENT_PAGE_ID",
}


def _parse_page_properties(raw: str) -> dict[str, str]:
    """BAYMAX_NOTION_PAGE_PROPERTIES: a JSON object, Notion property name -> property type."""
    try:
        parsed = json.loads(raw)
    except ValueError:
        raise RealToolsConfigError(
            f"{ENV_PREFIX}NOTION_PAGE_PROPERTIES must be a JSON object"
        ) from None
    if not isinstance(parsed, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in parsed.items()
    ):
        raise RealToolsConfigError(
            f"{ENV_PREFIX}NOTION_PAGE_PROPERTIES must map property names to type names"
        )
    return dict(parsed)
