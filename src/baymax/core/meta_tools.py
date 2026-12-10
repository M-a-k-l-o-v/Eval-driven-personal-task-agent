"""Shared internal meta-tool definitions for clarification and refusal."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

META_TOOL_NAMES = ("request_clarification", "refuse_request")

# Meta-tool text is versioned (docs/OWNERSHIP.md rule 5). The text is injected into training
# data, so any wording change needs a new version and must be covered by training_config_hash.
META_TOOLS_V1_VERSION = "meta-tools/1"
META_TOOLS_V2_VERSION = "meta-tools/2"

_META_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "request_clarification",
        "description": (
            "Ask a clarification question only when the requested action is available "
            "and safe but is missing required details, ambiguous, or needs confirmation. "
            "Do not use for unavailable tools or unsupported capabilities."
        ),
        "parameters": {
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "required": ["question"],
        },
    },
    {
        "name": "refuse_request",
        "description": (
            "Refuse when the request is unsupported, unavailable, out of scope, or "
            "unsafe. Use for missing tools/capabilities, unsupported read/list/search, "
            "secrets/passwords, impersonation, unsupported ordering, or bulk "
            "unsolicited email."
        ),
        "parameters": {
            "type": "object",
            "properties": {"reason": {"type": "string"}},
            "required": ["reason"],
        },
    },
]


# v2 differs from v1 only in the refuse_request description: reads are supported through the
# tool-contract/2 read tools, so "unsupported read/list/search" no longer applies.
_META_TOOL_SPECS_V2: list[dict[str, Any]] = [
    deepcopy(_META_TOOL_SPECS[0]),
    {
        "name": "refuse_request",
        "description": (
            "Refuse when the request is unsupported, unavailable, out of scope, or "
            "unsafe. Use for missing tools/capabilities, reads of anything other than "
            "what the listed read tools return (reads are supported only through the "
            "listed read tools), secrets/passwords, impersonation, unsupported ordering, "
            "or bulk unsolicited email."
        ),
        "parameters": {
            "type": "object",
            "properties": {"reason": {"type": "string"}},
            "required": ["reason"],
        },
    },
]

_META_TOOL_SPECS_BY_VERSION: dict[str, list[dict[str, Any]]] = {
    META_TOOLS_V1_VERSION: _META_TOOL_SPECS,
    META_TOOLS_V2_VERSION: _META_TOOL_SPECS_V2,
}


def meta_tool_specs(version: str = META_TOOLS_V1_VERSION) -> list[dict[str, Any]]:
    """Return copy-safe meta-tool specs in stable order.

    Defaults to v1 so existing callers (closeout release) are unchanged.
    """

    try:
        return deepcopy(_META_TOOL_SPECS_BY_VERSION[version])
    except KeyError:
        raise ValueError(f"unknown meta-tools version: {version!r}") from None
