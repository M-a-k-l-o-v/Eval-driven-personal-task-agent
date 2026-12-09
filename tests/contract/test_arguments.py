"""Argument-validation contract: what each tool accepts and what it rejects.

Every case is derived from the tool's JSON schema (and `ToolInfo.limits` for read-tool limits).
A rejection is a returned result (`success=False`), never an exception. Under tool-contract/2 it
also carries `error_type == ARGUMENT_TYPE_ERROR`; contract v1 has no error types.
"""

from __future__ import annotations

import re
import zoneinfo
from datetime import datetime, timedelta
from typing import Any

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from baymax.core.contracts import ErrorType, ToolCallResult
from baymax.core.tools.registry import TOOL_CONTRACT_V1, TOOL_CONTRACT_V2, ToolInfo
from tests.contract.conftest import contract_case
from tests.contract.harness import Subject, minimal_args, sample_value, valid_args

BAD_DATE_TIMES = [
    "2030-01-15T10:00:00",  # no offset
    "2030-01-15 10:00:00+00:00",  # space instead of T
    "2030-01-15",
    "tomorrow at 3pm",
]
BAD_DATES = ["15/01/2030", "2030-1-5", "2030-01-15T10:00:00+00:00", "next friday"]
# Strings with no "@" fail `format: email` under any checker.
BAD_EMAILS = ["not-an-email", "missing-at.example.com"]
BAD_TIME_ZONES = ["Mars/Olympus_Mons", "BST", "not a zone", "UTC+1", ""]


def bad_values(name: str, prop: dict[str, Any]) -> list[Any]:
    """Values that violate a constraint the schema states for this property."""
    out: list[Any] = []
    fmt = prop.get("format")
    if fmt == "email" or name == "recipient":  # v1: the fakes enforce it, the schema is silent
        out += BAD_EMAILS
    if fmt == "date-time":
        out += BAD_DATE_TIMES
    elif fmt == "date":
        out += BAD_DATES
    if name == "time_zone":  # the schema's description says "IANA time zone"
        out += BAD_TIME_ZONES
    if "minimum" in prop:
        out += sorted({prop["minimum"] - 1, 0, -5})
    if prop.get("minLength"):
        out.append("")
    return out


def wrong_type_values(prop: dict[str, Any]) -> list[Any]:
    """Values of the wrong JSON type (or outside the enum) for this property."""
    if "enum" in prop:
        return ["not-in-enum", 5]
    if prop.get("type") == "integer":
        return ["thirty", 1.5]
    return [123, ["a", "list"]]


def _has_args(_: str, schema: dict[str, Any], info: ToolInfo) -> bool:
    return info.enabled and bool(schema.get("properties"))


def _has_required(_: str, schema: dict[str, Any], info: ToolInfo) -> bool:
    return info.enabled and bool(schema.get("required"))


def _has_bad_values(_: str, schema: dict[str, Any], info: ToolInfo) -> bool:
    props = schema.get("properties", {})
    return info.enabled and any(bad_values(n, p) for n, p in props.items())


def _has_dependent_required(_: str, schema: dict[str, Any], info: ToolInfo) -> bool:
    return info.enabled and bool(schema.get("dependentRequired"))


def _window_days(info: ToolInfo) -> int | None:
    found = re.search(r"window <= (\d+) days", info.limits)
    return int(found.group(1)) if found else None


def _has_window_limit(_: str, __: dict[str, Any], info: ToolInfo) -> bool:
    return info.enabled and _window_days(info) is not None


def assert_rejected(subject: Subject, result: ToolCallResult, label: str) -> None:
    assert result.success is False, f"{label}: accepted, expected a rejection"
    assert result.error, f"{label}: rejected without an error message"
    if subject.impl.contract_version == "2":
        assert result.error_type == ErrorType.ARGUMENT_TYPE_ERROR, (
            f"{label}: error_type={result.error_type}, expected ARGUMENT_TYPE_ERROR"
        )


async def _reject_all(
    subject: Subject, tool: str, base: dict[str, Any], variants: list[tuple[str, dict[str, Any]]]
) -> None:
    """Each variant must be rejected, and a rejected create must not leave a record behind."""
    before = subject.count_records(tool)
    for label, args in variants:
        result = await subject.call(tool, args)
        assert_rejected(subject, result, f"{tool} {label}")
    assert subject.count_records(tool) == before, f"{tool}: a rejected call left a record"


# ----------------------------------------------------------------------------------------
# Self-checks: the samples and bad values used below really are good and bad.
# ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("contract", [TOOL_CONTRACT_V1, TOOL_CONTRACT_V2], ids=["v1", "v2"])
def test_samples_validate_and_bad_values_do_not(contract: dict[str, dict[str, Any]]) -> None:
    for tool, schema in contract.items():
        validator = Draft202012Validator(schema, format_checker=FormatChecker())
        base = minimal_args(schema)
        assert not list(validator.iter_errors(base)), f"{tool}: sample args fail their own schema"
        deps = schema.get("dependentRequired", {})
        for name, prop in schema.get("properties", {}).items():
            good = sample_value(name, prop)
            extra = {d: sample_value(d, schema["properties"][d]) for d in deps.get(name, [])}
            assert not list(validator.iter_errors({**base, **extra, name: good})), f"{tool}.{name}"
            for bad in wrong_type_values(prop):
                assert list(validator.iter_errors({**base, name: bad})), f"{tool}.{name}={bad!r}"
            for bad in bad_values(name, prop):
                if name == "time_zone":
                    assert bad not in zoneinfo.available_timezones(), bad
                elif name == "recipient" and "format" not in prop:
                    assert "@" not in bad, bad  # v1: not a schema rule, but still not an address
                else:
                    assert list(validator.iter_errors({**base, name: bad})), (
                        f"{tool}.{name}={bad!r}"
                    )
        assert list(validator.iter_errors({**base, "unknown_extra_field": 1}))


# ----------------------------------------------------------------------------------------
# Cases (contract v1 and v2)
# ----------------------------------------------------------------------------------------


@contract_case(where=lambda t, s, i: i.enabled)
async def test_valid_minimal_args_accepted(subject: Subject, impl: str, tool: str) -> None:
    args = await valid_args(subject, tool)
    result = await subject.call(tool, args)
    assert result.success, f"{tool}: {result.error}"
    assert result.tool == tool


@contract_case(where=_has_required)
async def test_each_missing_required_field_rejected(subject: Subject, impl: str, tool: str) -> None:
    schema = subject.contract.schemas[tool]
    base = await valid_args(subject, tool)
    variants = [
        (f"without {name}", {k: v for k, v in base.items() if k != name})
        for name in schema["required"]
    ]
    await _reject_all(subject, tool, base, variants)


@contract_case(where=_has_args)
async def test_wrong_type_or_enum_value_rejected(subject: Subject, impl: str, tool: str) -> None:
    props = subject.contract.schemas[tool]["properties"]
    base = await valid_args(subject, tool)
    variants = [
        (f"{name}={value!r}", {**base, name: value})
        for name, prop in props.items()
        for value in wrong_type_values(prop)
    ]
    await _reject_all(subject, tool, base, variants)


@contract_case(where=lambda t, s, i: i.enabled)
async def test_unknown_extra_field_follows_additional_properties(
    subject: Subject, impl: str, tool: str
) -> None:
    schema = subject.contract.schemas[tool]
    base = await valid_args(subject, tool)
    result = await subject.call(tool, {**base, "unknown_extra_field": "x"})
    if schema.get("additionalProperties", True) is False:
        assert_rejected(subject, result, f"{tool} with an unknown field")
    else:
        assert result.success, f"{tool}: schema allows extra fields but the call failed"


@contract_case(where=_has_bad_values)
async def test_constraint_violations_rejected(subject: Subject, impl: str, tool: str) -> None:
    """minimum, minLength, date / date-time / email formats, IANA zone: each bad value fails."""
    props = subject.contract.schemas[tool]["properties"]
    base = await valid_args(subject, tool)
    variants = [
        (f"{name}={value!r}", {**base, name: value})
        for name, prop in props.items()
        for value in bad_values(name, prop)
    ]
    await _reject_all(subject, tool, base, variants)


# ----------------------------------------------------------------------------------------
# Cases (contract v2 only)
# ----------------------------------------------------------------------------------------


@contract_case(versions=("2",), where=_has_dependent_required)
async def test_dependent_required_fields(subject: Subject, impl: str, tool: str) -> None:
    """`start` needs `time_zone` on update; both together are accepted."""
    schema = subject.contract.schemas[tool]
    props = schema["properties"]
    for trigger, needed in schema["dependentRequired"].items():
        base = await valid_args(subject, tool)
        with_trigger = {**base, trigger: sample_value(trigger, props[trigger])}
        await _reject_all(subject, tool, base, [(f"{trigger} without {needed}", with_trigger)])
        complete = {**with_trigger, **{n: sample_value(n, props[n]) for n in needed}}
        result = await subject.call(tool, complete)
        assert result.success, f"{tool}: {trigger} with {needed} rejected: {result.error}"


@contract_case(versions=("2",), where=_has_window_limit)
async def test_read_window_limit(subject: Subject, impl: str, tool: str) -> None:
    days = _window_days(subject.contract.info[tool])
    assert days is not None
    start = datetime.fromisoformat(sample_value("time_min", {"type": "string"}))
    base = await valid_args(subject, tool)

    def window(span: timedelta) -> dict[str, Any]:
        return {**base, "time_min": start.isoformat(), "time_max": (start + span).isoformat()}

    at_limit = await subject.call(tool, window(timedelta(days=days)))
    assert at_limit.success, f"{tool}: a {days}-day window must be accepted: {at_limit.error}"
    over = await subject.call(tool, window(timedelta(days=days, seconds=1)))
    assert_rejected(subject, over, f"{tool} window of {days} days + 1s")
