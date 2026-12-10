"""Result-shape, idempotency and reversibility contract.

Derived from the tool schemas, `ToolInfo`, and TOOL_CONTRACTS_V2 (C1 tool adapter protocol,
C2 error types, C3 idempotency, C4 verification gate). v1 cases describe what the fakes do today;
v2 cases describe what every subject must do once on tool-contract/2.
"""

from __future__ import annotations

from baymax.core.adapters.protocol import confirmation_digest
from baymax.core.contracts import ErrorType
from baymax.core.tools.registry import CONTRACT_V2_VERSION, ToolInfo
from tests.contract.conftest import contract_case
from tests.contract.harness import (
    DEDUPLICABLE_TOOLS,
    Subject,
    gated,
    id_field,
    record_id,
    valid_args,
)


def _enabled_create(_: str, __: dict, info: ToolInfo) -> bool:
    return info.enabled and info.kind == "create"


def _enabled(_: str, __: dict, info: ToolInfo) -> bool:
    return info.enabled


def _updates_a_record(_: str, schema: dict, info: ToolInfo) -> bool:
    return info.enabled and id_field(schema) is not None


# ----------------------------------------------------------------------------------------
# Result shape
# ----------------------------------------------------------------------------------------


@contract_case(where=_enabled_create)
async def test_create_returns_the_new_record_id(subject: Subject, impl: str, tool: str) -> None:
    """v1: an id under `data` (per-tool key). v2: `external_id`, a non-empty string."""
    result = await subject.call(tool, await valid_args(subject, tool))
    assert result.success, result.error
    assert record_id(subject, tool, result)


@contract_case(versions=("2",), where=_enabled)
async def test_v2_success_result_is_stamped_and_clean(
    subject: Subject, impl: str, tool: str
) -> None:
    args = await valid_args(subject, tool)
    result = await subject.call(tool, args, confirm=gated(subject, tool))
    assert result.success, result.error
    assert result.tool == tool
    assert result.tool_contract_version == CONTRACT_V2_VERSION
    assert result.error is None and result.error_type is None


@contract_case(where=_updates_a_record)
async def test_update_of_unknown_record_fails_with_a_reason(
    subject: Subject, impl: str, tool: str
) -> None:
    """v1: `success=False` plus a message. v2: also `error_type == NOT_FOUND`."""
    schema = subject.contract.schemas[tool]
    field = id_field(schema)
    assert field is not None
    args = {**await valid_args(subject, tool), field: "does-not-exist"}
    result = await subject.call(tool, args, confirm=gated(subject, tool))
    assert result.success is False
    assert result.error
    assert result.tool == tool
    if subject.impl.contract_version == "2":
        assert result.error_type == ErrorType.NOT_FOUND


# ----------------------------------------------------------------------------------------
# Tool adapter declarations (v2, C1 / C8)
# ----------------------------------------------------------------------------------------


@contract_case(versions=("2",), where=_enabled)
async def test_tool_adapter_declares_what_the_registry_says(
    subject: Subject, impl: str, tool: str
) -> None:
    adapter = subject.tool_adapter(tool)
    assert adapter is not None, f"{tool}: no tool adapter object to inspect"
    info = subject.contract.info[tool]
    assert adapter.name == tool
    assert adapter.kind == ("read" if info.kind == "read" else "write")
    assert adapter.timeout_s > 0
    if info.kind != "read":
        assert adapter.reversible == info.reversible
        assert adapter.requires_verification == info.requires_verification


@contract_case(versions=("2",), where=_enabled_create)
async def test_only_deduplicable_creates_claim_idempotency(
    subject: Subject, impl: str, tool: str
) -> None:
    """C3: Calendar insert (client-chosen event id) only. Notion and Gmail creates never."""
    adapter = subject.tool_adapter(tool)
    assert adapter is not None, f"{tool}: no tool adapter object to inspect"
    assert adapter.idempotent is (tool in DEDUPLICABLE_TOOLS)


# ----------------------------------------------------------------------------------------
# Idempotency (v2, only where the contract says the provider can deduplicate)
# ----------------------------------------------------------------------------------------


@contract_case(versions=("2",), where=lambda t, s, i: t in DEDUPLICABLE_TOOLS)
async def test_repeated_create_returns_same_id_and_makes_one_record(
    subject: Subject, impl: str, tool: str
) -> None:
    """The same call twice (same tool and arguments) is one record, not two."""
    args = await valid_args(subject, tool)
    before = subject.count_records(tool)
    first = await subject.call(tool, args)
    second = await subject.call(tool, args)
    assert first.success and second.success, (first.error, second.error)
    assert record_id(subject, tool, first) == record_id(subject, tool, second)
    if before is not None:
        assert subject.count_records(tool) == before + 1


@contract_case(versions=("2",), where=lambda t, s, i: t in DEDUPLICABLE_TOOLS)
async def test_different_arguments_are_different_records(
    subject: Subject, impl: str, tool: str
) -> None:
    args = await valid_args(subject, tool)
    first = await subject.call(tool, args)
    second = await subject.call(tool, {**args, "title": "a different event"})
    assert first.success and second.success, (first.error, second.error)
    assert record_id(subject, tool, first) != record_id(subject, tool, second)


# ----------------------------------------------------------------------------------------
# Reversibility and the confirmation gate (v2)
# ----------------------------------------------------------------------------------------


@contract_case(versions=("2",), where=lambda t, s, i: i.enabled and i.kind in ("create", "update"))
async def test_write_is_undone_by_abort(subject: Subject, impl: str, tool: str) -> None:
    """ADR 0009: aborting walks the action log backwards and undoes each reversible write."""
    args = await valid_args(subject, tool)  # an update tool first seeds a record it can target
    result = await subject.call(tool, args)
    assert result.success, result.error
    report = await subject.abort()
    assert report is not None, "subject has no undo"
    assert tool in {entry.step.tool for entry in report.undone}
    assert report.clean, (report.undo_failed, report.uncommitted_side_effects)


@contract_case(versions=("2",), where=_enabled_create)
async def test_undone_create_leaves_no_record(subject: Subject, impl: str, tool: str) -> None:
    before = subject.count_records(tool)
    result = await subject.call(tool, await valid_args(subject, tool))
    assert result.success, result.error
    report = await subject.abort()
    assert report is not None, "subject has no undo"
    if before is not None:
        assert subject.count_records(tool) == before


@contract_case(versions=("2",), where=lambda t, s, i: i.kind == "send")
async def test_send_is_blocked_without_confirmation(subject: Subject, impl: str, tool: str) -> None:
    """`gmail.send_email` is disabled and gated in v2: an unconfirmed call sends nothing."""
    before = subject.count_records(tool)
    result = await subject.call(tool, await valid_args(subject, tool))
    assert result.success is False
    assert result.requires_confirmation or result.error_type == ErrorType.PLAN_VALIDATION_ERROR
    if before is not None:
        assert subject.count_records(tool) == before, "an email was sent without confirmation"


@contract_case(versions=("2",), where=lambda t, s, i: i.enabled and i.kind == "delete")
async def test_delete_is_blocked_without_confirmation(
    subject: Subject, impl: str, tool: str
) -> None:
    """Owner decision 9: a delete/trash call without confirmation runs nothing and asks."""
    args = await valid_args(subject, tool)  # seeds a record the delete would target
    result = await subject.call(tool, args)
    assert result.success is False
    assert result.requires_confirmation is True
    assert result.confirmation_summary
    # Owner decision 10: the request carries the digest that confirms exactly this call.
    assert result.confirmation_digest == confirmation_digest(tool, args)
    adapter = subject.tool_adapter(tool)
    assert adapter is not None and adapter.requires_verification
