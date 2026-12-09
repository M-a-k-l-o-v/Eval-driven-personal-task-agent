"""Typed config for real tool adapters (TOOL_CONTRACTS_V2 C11).

These values are chosen by the operator, never by the model, and never appear in a
model-facing schema.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

EMAIL_RE = re.compile(r"^[^@\s<>,;\"\\]+@[^@\s<>,;\"\\]+\.[^@\s<>,;\"\\]+$")
LOCALHOST_NAMES = frozenset({"127.0.0.1", "::1", "localhost"})


def _default_status_map() -> Mapping[str, str]:
    return {"open": "Not started", "done": "Done"}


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

    def __post_init__(self) -> None:
        if not self.data_source_id:
            raise ValueError("data_source_id is required")
        if set(self.status_map) != {"open", "done"}:
            raise ValueError("status_map must have exactly the keys 'open' and 'done'")


@dataclass(frozen=True)
class CalendarConfig:
    calendar_id: str = "primary"

    def __post_init__(self) -> None:
        if not self.calendar_id:
            raise ValueError("calendar_id is required")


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
