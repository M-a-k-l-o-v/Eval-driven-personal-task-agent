"""The tool adapter protocol (tool-contract/2, ADR 0009 + TOOL_CONTRACTS_V2 C1).

A "tool adapter" wraps one real tool (e.g. `calendar.create_event`). It declares
what it is (kind, reversibility, idempotency, timeout) as DATA, and the
dispatcher decides what to do with that data. This module holds the types only;
no I/O happens here.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Protocol, runtime_checkable

from baymax.core.contracts import ActionLogEntry, ToolCallResult, UndoResult

ToolKind = Literal["read", "write"]


@dataclass(frozen=True)
class ToolContext:
    """Per-request context handed to every tool adapter call."""

    trace_id: str
    # IANA name, e.g. "Europe/London". None: the tool adapter uses its config default.
    user_time_zone: str | None = None
    # Explicit user confirmation for tool adapters that require verification.
    # DECISION: the gate only checks that a non-empty token is present. Binding
    # a token to one specific call (hash of tool + args) is a later hardening.
    confirmation_token: str | None = None
    # Timezone-aware wall-clock deadline for the whole request; None = no deadline.
    deadline: datetime | None = None


def canonical_arguments(args: Mapping[str, Any]) -> str:
    """Canonical JSON of a call's arguments: sorted keys, no spaces, ASCII only.

    Two argument dicts that differ only in key order give the same text, so anything
    hashed from it (idempotency key, confirmation digest) ignores key order.
    """
    return json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def requires_verification_for(kind: ToolKind, reversible: bool) -> bool:
    """D2: an irreversible write must pass the confirmation gate.

    DECISION: reads are excluded. A read has no side effect to reverse, so
    `reversible` is meaningless for it and gating reads would block every
    `gmail.search_messages` / `clipboard.read` call.
    """
    return kind == "write" and not reversible


@runtime_checkable
class ToolAdapter(Protocol):
    """What the dispatcher needs from a tool adapter."""

    name: str  # namespaced, e.g. "notion.create_task"
    kind: ToolKind
    reversible: bool
    requires_verification: bool  # must be True when kind == "write" and not reversible
    # True only if the provider can deduplicate a repeated call (e.g. Calendar
    # insert with a client-chosen event id). Never True for Notion/Gmail writes.
    idempotent: bool
    timeout_s: float

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult: ...

    async def undo(self, entry: ActionLogEntry) -> UndoResult:
        """Reverse `entry`. Required iff `reversible` is True."""
        ...


class ToolAdapterBase:
    """Optional convenience base: derives `requires_verification` so it cannot drift.

    Subclasses implement `execute` (and `undo` if reversible). The dispatcher
    only relies on the `ToolAdapter` protocol, not on this class.
    """

    def __init__(
        self,
        *,
        name: str,
        kind: ToolKind,
        reversible: bool,
        idempotent: bool = False,
        timeout_s: float = 10.0,
    ) -> None:
        self.name = name
        self.kind: ToolKind = kind
        self.reversible = reversible
        self.requires_verification = requires_verification_for(kind, reversible)
        self.idempotent = idempotent
        self.timeout_s = timeout_s

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        raise NotImplementedError

    async def undo(self, entry: ActionLogEntry) -> UndoResult:
        raise NotImplementedError(f"{self.name} declares reversible=True but has no undo")


def summarize_call(tool_adapter: ToolAdapter, args: dict[str, Any]) -> str:
    """Human-readable summary of a call, shown when confirmation is required.

    A tool adapter may define `summarize(args) -> str` to show real content
    (recipient, subject). The fallback lists argument NAMES only, so nothing
    sensitive is echoed by default.
    """
    custom = getattr(tool_adapter, "summarize", None)
    if callable(custom):
        return str(custom(args))
    names = ", ".join(sorted(args)) or "no arguments"
    return f"{tool_adapter.name} (irreversible) with: {names}"
