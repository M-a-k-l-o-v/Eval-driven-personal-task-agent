"""Harness for the tool-contract suite: the subjects under test and schema-derived samples.

Written from the tool schemas (`core/tools/registry.py`) and the contract documents
(`docs/TOOLS.md`, `docs/TOOLS_V2.md`, TOOL_CONTRACTS_V2 C1-C8) only. It does not read
`scenarios/**` or `results/**` (docs/OWNERSHIP.md rule 3).
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Protocol

import pytest

from baymax.core.adapters.dispatcher import AbortReport, AdapterDispatcher
from baymax.core.adapters.protocol import ToolAdapter, ToolContext, confirmation_digest
from baymax.core.contracts import ToolCallResult, ToolCallStep
from baymax.core.dispatcher import FakeAdapterDispatcher
from baymax.core.tools.registry import ToolContract, ToolInfo, get_contract

HAVE_LIVE_APIS = os.environ.get("HAVE_LIVE_APIS") == "1"

# TOOL_CONTRACTS_V2 C3: only Calendar insert can be deduplicated (client-chosen event id).
# Notion and Gmail writes have no equivalent, so they must never claim to be idempotent.
DEDUPLICABLE_TOOLS = frozenset({"calendar.create_event"})

# Contract v1 returns the new record's id inside `data`, under a per-tool key (docs/TOOLS.md).
V1_ID_KEY = {
    "calendar.create_event": "event_id",
    "notion.create_task": "task_id",
    "gmail.create_draft": "draft_id",
    "gmail.send_email": "email_id",
}

# Fake tool adapter state key holding the records a tool creates (docs/TOOLS.md, state keys).
_FAKE_STATE_KEY = {
    "calendar.create_event": "calendar_events",
    "notion.create_task": "notion_tasks",
    "gmail.create_draft": "gmail_drafts",
    "gmail.send_email": "sent_emails",
}


@dataclass(frozen=True)
class Impl:
    """One subject kind: which contract it claims and whether it touches real services."""

    name: str
    contract_version: str  # "1" or "2"
    live: bool = False


IMPLS: tuple[Impl, ...] = (
    Impl("fake-v1", "1"),
    Impl("fake-v2", "2"),
    Impl("live-v2", "2", live=True),
)
IMPL_BY_NAME = {impl.name: impl for impl in IMPLS}


class Subject(Protocol):
    """What the suite needs from a thing that executes tool calls."""

    impl: Impl
    contract: ToolContract

    async def call(
        self, tool: str, args: dict[str, Any], *, confirm: bool = False
    ) -> ToolCallResult:
        """Run one call. Must return a result for bad arguments; never raise for them."""
        ...

    async def abort(self) -> AbortReport | None:
        """Undo every reversible write made so far. None if the subject has no undo."""
        ...

    def tool_adapter(self, tool: str) -> ToolAdapter | None:
        """The tool adapter for `tool`, if the subject exposes one (fakes do not)."""
        ...

    def count_records(self, tool: str) -> int | None:
        """How many records `tool` has created so far, or None if the subject cannot tell."""
        ...


class FakeSubject:
    """The Ronin fake tool adapters, driven through `FakeAdapterDispatcher` (read only)."""

    def __init__(self, impl: Impl) -> None:
        self.impl = impl
        self.contract = get_contract(impl.contract_version)
        self._dispatcher = FakeAdapterDispatcher()

    async def call(
        self, tool: str, args: dict[str, Any], *, confirm: bool = False
    ) -> ToolCallResult:
        return await self._dispatcher(ToolCallStep(tool=tool, arguments=args))

    async def abort(self) -> AbortReport | None:
        return None

    def tool_adapter(self, tool: str) -> ToolAdapter | None:
        return None

    def count_records(self, tool: str) -> int | None:
        key = _FAKE_STATE_KEY.get(tool)
        if key is None:
            return None
        return len(self._dispatcher.export_state()[key])


class LiveSubject:
    """Real tool adapters behind `AdapterDispatcher`. Only built when HAVE_LIVE_APIS=1."""

    def __init__(self, impl: Impl, tool_adapters: list[ToolAdapter]) -> None:
        self.impl = impl
        self.contract = get_contract(impl.contract_version)
        self._adapters = {a.name: a for a in tool_adapters}
        self._dispatcher = AdapterDispatcher(tool_adapters, ToolContext(trace_id="contract-test"))

    async def call(
        self, tool: str, args: dict[str, Any], *, confirm: bool = False
    ) -> ToolCallResult:
        ctx = ToolContext(
            trace_id="contract-test",
            # Owner decision 10: the token is the digest of this exact call.
            confirmation_token=confirmation_digest(tool, args) if confirm else None,
        )
        return await self._dispatcher.dispatch(ToolCallStep(tool=tool, arguments=args), ctx)

    async def abort(self) -> AbortReport | None:
        return await self._dispatcher.abort()

    def tool_adapter(self, tool: str) -> ToolAdapter | None:
        return self._adapters.get(tool)

    def count_records(self, tool: str) -> int | None:
        return None  # a live account has other records; the suite compares ids instead


def load_live_tool_adapters() -> list[ToolAdapter]:
    """Hook for the real tool adapters. Expects `baymax.real_tools.build_tool_adapters()`."""
    try:
        module = importlib.import_module("baymax.real_tools")
    except ImportError:
        pytest.fail("HAVE_LIVE_APIS=1 but `baymax.real_tools` is not importable")
    factory = getattr(module, "build_tool_adapters", None)
    if factory is None:
        pytest.fail("HAVE_LIVE_APIS=1 but `baymax.real_tools.build_tool_adapters` does not exist")
    built = factory()
    # `build_tool_adapters()` returns {tool name: tool adapter}; accept a plain iterable too.
    return list(built.values()) if isinstance(built, Mapping) else list(built)


def build_subject(impl: Impl) -> Subject:
    if impl.live:
        return LiveSubject(impl, load_live_tool_adapters())
    return FakeSubject(impl)


# ----------------------------------------------------------------------------------------
# Schema-derived samples
# ----------------------------------------------------------------------------------------

_SAMPLE_START = datetime.fromisoformat("2030-01-15T10:00:00+00:00")


def sample_value(name: str, prop: dict[str, Any]) -> Any:
    """A value that satisfies `prop`, derived from its enum / format / type."""
    if "enum" in prop:
        return prop["enum"][0]
    if name == "time_min":
        return _SAMPLE_START.isoformat()
    if name == "time_max":
        return (_SAMPLE_START + timedelta(days=1)).isoformat()
    kind = prop.get("type")
    if kind == "integer":
        return min(max(int(prop.get("minimum", 1)), 30), int(prop.get("maximum", 30)))
    if kind == "array":  # e.g. paragraphs: one schema-valid item
        return [sample_value(f"{name} item", prop.get("items", {"type": "string"}))]
    if kind == "object":  # e.g. a property map: empty is valid and changes nothing
        return {}
    if kind == "string":
        fmt = prop.get("format")
        if fmt == "email" or name == "recipient":  # v1 documents it as an address, schema silent
            return "contract.test@example.com"
        if fmt == "date-time":
            return _SAMPLE_START.isoformat()
        if fmt == "date":
            return "2030-01-15"
        if name == "time_zone":  # the schema only says "IANA time zone" in its description
            return "Europe/London"
        return f"contract test {name}"
    raise AssertionError(f"no sample rule for property {name!r}: {prop}")


def minimal_args(schema: dict[str, Any]) -> dict[str, Any]:
    """Required fields only, each with a schema-valid sample. Update tools need an id on top."""
    props = schema.get("properties", {})
    return {name: sample_value(name, props[name]) for name in schema.get("required", [])}


def id_field(schema: dict[str, Any]) -> str | None:
    """The required `*_id` argument that names an existing record (update tools)."""
    for name in schema.get("required", []):
        if name.endswith("_id"):
            return name
    return None


def creator_for(contract: ToolContract, tool: str) -> str:
    """The create tool in the same namespace, used to make a record an update can target."""
    namespace = tool.split(".", 1)[0]
    for name, info in contract.info.items():
        if name.startswith(f"{namespace}.") and info.kind == "create" and info.enabled:
            return name
    raise AssertionError(f"no create tool in namespace {namespace!r}")


def record_id(subject: Subject, tool: str, result: ToolCallResult) -> str:
    """The id of a record a create call made: `external_id` in v2, a `data` key in v1."""
    if subject.impl.contract_version == "2":
        assert result.external_id, f"{tool}: success result has no external_id"
        return result.external_id
    key = V1_ID_KEY[tool]
    value = result.data.get(key)
    assert isinstance(value, str) and value, f"{tool}: v1 result has no data.{key}"
    return value


async def valid_args(subject: Subject, tool: str) -> dict[str, Any]:
    """Minimal valid arguments for `tool`; creates a target record first for update tools."""
    schema = subject.contract.schemas[tool]
    args = minimal_args(schema)
    field = id_field(schema)
    if field is not None:
        creator = creator_for(subject.contract, tool)
        created = await subject.call(creator, minimal_args(subject.contract.schemas[creator]))
        assert created.success, f"could not seed a record with {creator}: {created.error}"
        args[field] = record_id(subject, creator, created)
    return args


def info_for(subject: Subject, tool: str) -> ToolInfo:
    return subject.contract.info[tool]


def gated(subject: Subject, tool: str) -> bool:
    """True if `tool` must pass the confirmation gate (irreversible writes and deletes).

    Cases that test something other than the gate call such a tool WITH confirmation, so the
    call reaches the tool adapter (argument checks, not-found, result shape).
    """
    return subject.contract.info[tool].requires_verification
