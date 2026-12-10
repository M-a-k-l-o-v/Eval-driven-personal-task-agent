"""Typed config for real tool adapters (TOOL_CONTRACTS_V2 C11).

These values are chosen by the operator, never by the model, and never appear in a
model-facing schema.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal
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
