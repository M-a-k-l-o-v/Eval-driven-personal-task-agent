"""Versioned tool-contract registry (docs/OWNERSHIP.md rule 4).

Single source of truth for model-facing tool schemas. `eval/` and `models/` import from here.

- `tool-contract/1` is FROZEN: an exact copy of the closeout release's `FAKE_TOOL_SCHEMAS`.
  Its content and key order feed the prompt and training format. Do not edit it.
- `tool-contract/2` is accepted (ADR 0013) and implemented by the real tool adapters. A change
  needs both owners' approval.

Config-only values (Notion data source id, property mapping, calendar id, sender address)
never appear in a model-facing schema.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

from baymax.core.meta_tools import (
    META_TOOLS_V1_VERSION,
    META_TOOLS_V2_VERSION,
    meta_tool_specs,
)

CONTRACT_V1_VERSION = "tool-contract/1"
CONTRACT_V2_VERSION = "tool-contract/2"

ToolKind = Literal["create", "update", "read", "send", "delete"]

# ---------------------------------------------------------------------------
# Contract v1 (frozen). Exact copy of FAKE_TOOL_SCHEMAS on main 702ddf4.
# ---------------------------------------------------------------------------

TOOL_CONTRACT_V1: dict[str, dict[str, Any]] = {
    "calendar.create_event": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "title": {"type": "string"},
            "start_date": {"type": "string"},
            "start_time": {"type": "string"},
            "duration_minutes": {"type": "integer", "minimum": 1},
        },
        "required": ["title", "start_date", "start_time", "duration_minutes"],
    },
    "calendar.update_event": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "event_id": {"type": "string"},
            "title": {"type": "string"},
            "start_date": {"type": "string"},
            "start_time": {"type": "string"},
            "duration_minutes": {"type": "integer", "minimum": 1},
        },
        "required": ["event_id"],
    },
    "notion.create_task": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "title": {"type": "string"},
            "due_date": {"type": "string"},
            "status": {"type": "string", "enum": ["open", "done"]},
        },
        "required": ["title"],
    },
    "notion.update_task": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "task_id": {"type": "string"},
            "title": {"type": "string"},
            "status": {"type": "string", "enum": ["open", "done"]},
            "due_date": {"type": "string"},
        },
        "required": ["task_id"],
    },
    "gmail.create_draft": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "recipient": {"type": "string"},
            "body": {"type": "string"},
            "subject": {"type": "string"},
            "thread_id": {"type": "string"},
        },
        "required": ["recipient", "body"],
    },
    "gmail.send_email": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "recipient": {"type": "string"},
            "body": {"type": "string"},
            "subject": {"type": "string"},
        },
        "required": ["recipient", "body"],
    },
    "clipboard.read": {
        "type": "object",
        "additionalProperties": False,
        "properties": {},
    },
    "clipboard.write": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "text": {"type": "string"},
        },
        "required": ["text"],
    },
}

# ---------------------------------------------------------------------------
# Contract v2 (DRAFT).
# ---------------------------------------------------------------------------

# RFC 3339 date-time WITH an explicit offset (or Z). `format` is only an annotation in
# Draft 2020-12, so the pattern is what makes the offset requirement enforceable.
_RFC3339_WITH_OFFSET = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$"
_ISO_DATE = r"^\d{4}-\d{2}-\d{2}$"

_START = {
    "type": "string",
    "format": "date-time",
    "pattern": _RFC3339_WITH_OFFSET,
    "description": "RFC 3339 start with UTC offset, e.g. 2026-12-14T15:00:00+00:00",
}
# Optional everywhere (owner decision 3). The tool adapter falls back to the user's zone
# (ToolContext.user_time_zone), then the config default. Validated in code with `zoneinfo`.
_TIME_ZONE = {
    "type": "string",
    "description": "IANA time zone, e.g. Europe/London. Only if the user names a zone "
    "other than their own.",
}
_DATE_TIME_FILTER = {"type": "string", "format": "date-time", "pattern": _RFC3339_WITH_OFFSET}
_DUE_DATE = {
    "type": "string",
    "format": "date",
    "pattern": _ISO_DATE,
    "description": "ISO date YYYY-MM-DD",
}
_EMAIL = {"type": "string", "format": "email"}
_NOTION_PAGE_ID = {"type": "string", "minLength": 1}
# Notion rich text content is limited to 2000 characters per item and 100 blocks per
# request, so one paragraph per item, at most 100 items.
_PARAGRAPHS = {
    "type": "array",
    "items": {"type": "string", "minLength": 1, "maxLength": 2000},
    "minItems": 1,
    "maxItems": 100,
    "description": "Plain text paragraphs, one per item",
}

TOOL_CONTRACT_V2: dict[str, dict[str, Any]] = {
    "calendar.create_event": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "title": {"type": "string"},
            "start": _START,
            "time_zone": _TIME_ZONE,
            "duration_minutes": {"type": "integer", "minimum": 1},
        },
        "required": ["title", "start", "duration_minutes"],
    },
    "calendar.update_event": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "event_id": {"type": "string"},
            "title": {"type": "string"},
            "start": _START,
            "time_zone": _TIME_ZONE,
            "duration_minutes": {"type": "integer", "minimum": 1},
        },
        "required": ["event_id"],
    },
    "calendar.list_events": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "time_min": _DATE_TIME_FILTER,
            "time_max": _DATE_TIME_FILTER,
            "query": {"type": "string"},
        },
        "required": ["time_min", "time_max"],
    },
    "notion.create_task": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "title": {"type": "string", "minLength": 1},
            "due_date": _DUE_DATE,
            "status": {"type": "string", "enum": ["open", "done"]},
        },
        "required": ["title"],
    },
    "notion.update_task": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "task_id": {"type": "string"},
            "title": {"type": "string", "minLength": 1},
            "status": {"type": "string", "enum": ["open", "done"]},
            "due_date": _DUE_DATE,
        },
        "required": ["task_id"],
    },
    "notion.query_tasks": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "status": {"type": "string", "enum": ["open", "done"]},
            "due_before": _DUE_DATE,
            "title_contains": {"type": "string"},
        },
    },
    "calendar.delete_event": {
        "type": "object",
        "additionalProperties": False,
        "properties": {"event_id": {"type": "string", "minLength": 1}},
        "required": ["event_id"],
    },
    "notion.search": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "query": {"type": "string"},
            "filter": {"type": "string", "enum": ["page", "data_source"]},
        },
        "required": ["query"],
    },
    "notion.get_page": {
        "type": "object",
        "additionalProperties": False,
        "properties": {"page_id": _NOTION_PAGE_ID},
        "required": ["page_id"],
    },
    "notion.get_page_content": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "page_id": _NOTION_PAGE_ID,
            "max_blocks": {"type": "integer", "minimum": 1, "maximum": 100},
        },
        "required": ["page_id"],
    },
    "notion.create_page": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "title": {"type": "string", "minLength": 1},
            "parent_page_id": _NOTION_PAGE_ID,
            "content": _PARAGRAPHS,
        },
        "required": ["title"],
    },
    "notion.update_page": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "page_id": _NOTION_PAGE_ID,
            "title": {"type": "string", "minLength": 1},
            "properties": {
                "type": "object",
                "additionalProperties": {"type": ["string", "number", "boolean"]},
                "description": "Property name -> plain value (text, number, true/false, "
                "option name, or ISO date)",
            },
        },
        "required": ["page_id"],
    },
    "notion.append_content": {
        "type": "object",
        "additionalProperties": False,
        "properties": {"page_id": _NOTION_PAGE_ID, "content": _PARAGRAPHS},
        "required": ["page_id", "content"],
    },
    "notion.trash_page": {
        "type": "object",
        "additionalProperties": False,
        "properties": {"page_id": _NOTION_PAGE_ID},
        "required": ["page_id"],
    },
    "notion.restore_page": {
        "type": "object",
        "additionalProperties": False,
        "properties": {"page_id": _NOTION_PAGE_ID},
        "required": ["page_id"],
    },
    "notion.add_comment": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "page_id": _NOTION_PAGE_ID,
            "text": {"type": "string", "minLength": 1, "maxLength": 2000},
        },
        "required": ["page_id", "text"],
    },
    "notion.list_comments": {
        "type": "object",
        "additionalProperties": False,
        "properties": {"page_id": _NOTION_PAGE_ID},
        "required": ["page_id"],
    },
    "gmail.find_contact": {
        "type": "object",
        "additionalProperties": False,
        "properties": {"name": {"type": "string", "minLength": 1}},
        "required": ["name"],
    },
    "gmail.create_draft": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "recipient": _EMAIL,
            "body": {"type": "string", "minLength": 1},
            "subject": {"type": "string"},
            "thread_id": {"type": "string"},
        },
        "required": ["recipient", "body"],
    },
    "gmail.send_email": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "recipient": _EMAIL,
            "body": {"type": "string", "minLength": 1},
            "subject": {"type": "string"},
        },
        "required": ["recipient", "body"],
    },
    "gmail.delete_draft": {
        "type": "object",
        "additionalProperties": False,
        "properties": {"draft_id": {"type": "string", "minLength": 1}},
        "required": ["draft_id"],
    },
    "clipboard.read": {
        "type": "object",
        "additionalProperties": False,
        "properties": {},
    },
    "clipboard.write": {
        "type": "object",
        "additionalProperties": False,
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
}


def gate_required(kind: ToolKind, reversible: bool) -> bool:
    """Which tools must pass the confirmation gate (ADR 0009 D2 + owner decision 9).

    An irreversible write is gated (D2). A delete/trash tool is ALWAYS gated, even when it
    can be undone (e.g. Notion trash): deleting is never done on the model's word alone.
    """
    if kind == "delete":
        return True
    return kind != "read" and not reversible


@dataclass(frozen=True)
class ToolInfo:
    """Non-schema facts about a tool. Used for docs and by tool adapters, not shown to the model."""

    kind: ToolKind
    summary: str
    enabled: bool = True
    requires_verification: bool = False
    reversible: bool = True
    limits: str = ""


TOOL_INFO_V1: dict[str, ToolInfo] = {
    "calendar.create_event": ToolInfo("create", "Create a calendar event."),
    "calendar.update_event": ToolInfo("update", "Change fields of an existing event."),
    "notion.create_task": ToolInfo("create", "Create a Notion task."),
    "notion.update_task": ToolInfo("update", "Change fields of an existing task."),
    "gmail.create_draft": ToolInfo("create", "Create an email draft."),
    "gmail.send_email": ToolInfo("send", "Send an email.", reversible=False),
    "clipboard.read": ToolInfo("read", "Read the current clipboard text."),
    "clipboard.write": ToolInfo("update", "Replace the clipboard text."),
}

TOOL_INFO_V2: dict[str, ToolInfo] = {
    "calendar.create_event": ToolInfo(
        "create",
        "Create a calendar event. `time_zone` defaults to the user's zone.",
    ),
    "calendar.update_event": ToolInfo(
        "update",
        "Change fields of an existing event. `event_id` comes from `calendar.list_events` "
        "or an earlier call in the same request. `time_zone` defaults to the user's zone.",
    ),
    "calendar.list_events": ToolInfo(
        "read",
        "List events in a time window; returns id, title, start, end.",
        limits="max 20 results; window <= 31 days",
    ),
    "calendar.delete_event": ToolInfo(
        "delete",
        "Delete an event. `event_id` comes from `calendar.list_events` or an earlier call in "
        "the same request. Always asks the user to confirm first.",
        requires_verification=True,
        reversible=False,
    ),
    "notion.create_task": ToolInfo("create", "Create a Notion task."),
    "notion.update_task": ToolInfo(
        "update",
        "Change fields of an existing task. `task_id` comes from `notion.query_tasks` "
        "or an earlier call in the same request.",
    ),
    "notion.query_tasks": ToolInfo(
        "read",
        "List tasks, optionally filtered; returns id, title, status, due_date.",
        limits="max 20 results",
    ),
    "notion.search": ToolInfo(
        "read",
        "Find pages and data sources by title; returns id, title, type, url.",
        limits="max 20 results",
    ),
    "notion.get_page": ToolInfo(
        "read",
        "Read a page: title, properties as plain values, url. No body; use "
        "`notion.get_page_content` for that.",
    ),
    "notion.get_page_content": ToolInfo(
        "read",
        "Plain text of a page's top-level blocks.",
        limits="max_blocks <= 100, default 50",
    ),
    "notion.create_page": ToolInfo(
        "create",
        "Create a page with optional paragraphs. Without `parent_page_id` it goes under "
        "the configured default parent.",
    ),
    "notion.update_page": ToolInfo(
        "update",
        "Change a page's title and/or properties. Only properties the operator configured "
        "can be set. `page_id` comes from `notion.search` or an earlier call.",
    ),
    "notion.append_content": ToolInfo(
        "update",
        "Append paragraphs to the end of a page.",
        limits="max 100 paragraphs",
    ),
    "notion.trash_page": ToolInfo(
        "delete",
        "Move a page to the Notion trash (restorable with `notion.restore_page`). "
        "Always asks the user to confirm first.",
        requires_verification=True,
        reversible=True,
    ),
    "notion.restore_page": ToolInfo("update", "Restore a page from the Notion trash."),
    "notion.add_comment": ToolInfo(
        "send",
        "Post a comment on a page. Other people can see it and the API version in use "
        "cannot remove it, so it asks the user to confirm first.",
        requires_verification=True,
        reversible=False,
    ),
    "notion.list_comments": ToolInfo(
        "read",
        "List a page's comments; returns id, text, created_time.",
        limits="max 20 results",
    ),
    "gmail.find_contact": ToolInfo(
        "read",
        "Resolve a name to email address candidates; returns `candidates` (name, email), "
        "`more_names` (names only, for the rest) and `total`. Several candidates means clarify.",
        limits="max 10 candidates with email; the rest by name only",
    ),
    "gmail.create_draft": ToolInfo("create", "Create an email draft (never sends)."),
    "gmail.delete_draft": ToolInfo(
        "delete",
        "Delete an email draft permanently. `draft_id` comes from `gmail.create_draft` in "
        "the same request. Always asks the user to confirm first.",
        requires_verification=True,
        reversible=False,
    ),
    "gmail.send_email": ToolInfo(
        "send",
        "Send an email. Disabled in v2: drafts only until a confirmation gate exists.",
        enabled=False,
        requires_verification=True,
        reversible=False,
    ),
    "clipboard.read": ToolInfo("read", "Read the current clipboard text."),
    "clipboard.write": ToolInfo("update", "Replace the clipboard text."),
}


@dataclass(frozen=True)
class ToolContract:
    """One immutable-by-convention contract version."""

    version: str
    schemas: dict[str, dict[str, Any]]
    info: dict[str, ToolInfo]
    meta_tools_version: str

    def meta_tool_specs(self) -> list[dict[str, Any]]:
        return meta_tool_specs(self.meta_tools_version)

    def enabled_tools(self) -> list[str]:
        return [name for name in self.schemas if self.info[name].enabled]


_CONTRACTS: dict[str, ToolContract] = {
    CONTRACT_V1_VERSION: ToolContract(
        CONTRACT_V1_VERSION, TOOL_CONTRACT_V1, TOOL_INFO_V1, META_TOOLS_V1_VERSION
    ),
    CONTRACT_V2_VERSION: ToolContract(
        CONTRACT_V2_VERSION, TOOL_CONTRACT_V2, TOOL_INFO_V2, META_TOOLS_V2_VERSION
    ),
}


def get_contract(version: str) -> ToolContract:
    """Return a copy of the contract for `tool-contract/N` (also accepts "1" or "2")."""

    key = version if version.startswith("tool-contract/") else f"tool-contract/{version}"
    try:
        contract = _CONTRACTS[key]
    except KeyError:
        raise ValueError(f"unknown tool contract version: {version!r}") from None
    return ToolContract(
        contract.version,
        deepcopy(contract.schemas),
        dict(contract.info),
        contract.meta_tools_version,
    )
