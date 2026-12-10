"""The tool adapter protocol (tool-contract/2, ADR 0009 + TOOL_CONTRACTS_V2 C1).

A "tool adapter" wraps one real tool (e.g. `calendar.create_event`). It declares
what it is (kind, reversibility, idempotency, timeout) as DATA, and the
dispatcher decides what to do with that data. This module holds the types only;
no I/O happens here.
"""

from __future__ import annotations

import hashlib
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
    # Owner decision 10: the token is bound to ONE call. The dispatcher runs a gated
    # call only if this equals `confirmation_digest(tool, args)` for that exact call.
    confirmation_token: str | None = None
    # Timezone-aware wall-clock deadline for the whole request; None = no deadline.
    deadline: datetime | None = None


def canonical_arguments(args: Mapping[str, Any]) -> str:
    """Canonical JSON of a call's arguments: sorted keys, no spaces, ASCII only.

    Two argument dicts that differ only in key order give the same text, so anything
    hashed from it (idempotency key, confirmation digest) ignores key order.
    """
    return json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


_CONFIRM_DOMAIN = "baymax-confirm/1"


def confirmation_digest(tool: str, args: Mapping[str, Any]) -> str:
    """The confirmation token for exactly this call: tool name + canonical arguments.

    The gate hands this digest out with the confirmation request; the client sends it back
    as `ToolContext.confirmation_token` once the user says yes. A token for other arguments
    or another tool does not match. It binds a yes to one call; it is not a secret (anyone
    with the call can compute it), so it does not authenticate who said yes.
    """
    canonical = canonical_arguments(args)
    return hashlib.sha256(f"{_CONFIRM_DOMAIN}\x00{tool}\x00{canonical}".encode()).hexdigest()


def requires_verification_for(kind: ToolKind, reversible: bool, *, deletes: bool = False) -> bool:
    """D2: an irreversible write must pass the confirmation gate.

    Owner decision 9: a delete/trash tool (`deletes=True`) is ALWAYS gated, even when it
    can be undone.

    DECISION: reads are excluded. A read has no side effect to reverse, so
    `reversible` is meaningless for it and gating reads would block every
    `gmail.search_messages` / `clipboard.read` call.
    """
    if deletes:
        return True
    return kind == "write" and not reversible


@runtime_checkable
class ToolAdapter(Protocol):
    """What the dispatcher needs from a tool adapter."""

    name: str  # namespaced, e.g. "notion.create_task"
    kind: ToolKind
    reversible: bool
    requires_verification: bool  # must be True for irreversible writes and for deletes
    # True for delete/trash tools; they are gated regardless of `reversible`.
    deletes: bool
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
        deletes: bool = False,
    ) -> None:
        self.name = name
        self.kind: ToolKind = kind
        self.reversible = reversible
        self.deletes = deletes
        self.requires_verification = requires_verification_for(kind, reversible, deletes=deletes)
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
    what = "irreversible" if not tool_adapter.reversible else "needs confirmation"
    return f"{tool_adapter.name} ({what}) with: {names}"


def confirmation_reason(tool_adapter: ToolAdapter) -> str:
    """Why this call needs the user's confirmation, for the model's reply to the user.

    A tool adapter may set a `confirmation_reason` attribute with a specific reason.
    Otherwise the reason is derived from its flags.
    """
    custom = getattr(tool_adapter, "confirmation_reason", None)
    if isinstance(custom, str) and custom:
        return custom
    if not tool_adapter.reversible:
        return "This action can't be undone once it runs."
    return "This action changes or removes your data, so it needs your confirmation first."
