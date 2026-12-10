"""Parametrisation for the tool-contract suite.

A test marked with `@contract_case(...)` takes `impl` and `tool` arguments. This hook expands
it into one case per (subject kind, tool in that subject's contract) that passes the filter.
`subject` is a fresh, empty subject for the test's `impl`.

`fake-v2` cases run as strict xfail (reasons in `FAKE_V2_GAP_REASONS`) unless listed in
`FAKE_V2_ALREADY_CONFORMANT`. When Ronin's fakes conform, the XPASS fails the suite and the
gap entry must be deleted in the same release (OWNERSHIP rule 1).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from baymax.core.tools.registry import ToolInfo, get_contract
from tests.contract.harness import HAVE_LIVE_APIS, IMPL_BY_NAME, IMPLS, Subject, build_subject

Where = Callable[[str, dict[str, Any], ToolInfo], bool]

XFAIL_REASON = "fakes not yet on tool-contract/2"

# Why each v2 case fails against the v1 fakes today (the fakes are Ronin's, read only here).
# A fake-v2 case is strict xfail unless it is in FAKE_V2_ALREADY_CONFORMANT.
_NO_ERROR_TYPE = "rejections return success=False with no error_type=ARGUMENT_TYPE_ERROR"
FAKE_V2_GAP_REASONS: dict[str, str] = {
    "test_valid_minimal_args_accepted": (
        "calendar fakes take start_date/start_time, not start+time_zone; no read tools; "
        "creates return no external_id, so update tools have no id to target"
    ),
    "test_each_missing_required_field_rejected": _NO_ERROR_TYPE,
    "test_wrong_type_or_enum_value_rejected": _NO_ERROR_TYPE,
    "test_unknown_extra_field_follows_additional_properties": _NO_ERROR_TYPE,
    "test_constraint_violations_rejected": (
        "no start offset, IANA zone, ISO date or email check; " + _NO_ERROR_TYPE
    ),
    "test_read_window_limit": "calendar.list_events does not exist in the fakes",
    "test_create_returns_the_new_record_id": "creates return data.<kind>_id, no external_id",
    "test_v2_success_result_is_stamped_and_clean": "results carry no tool_contract_version",
    "test_update_of_unknown_record_fails_with_a_reason": "failure carries no error_type NOT_FOUND",
    "test_tool_adapter_declares_what_the_registry_says": "fakes are not ToolAdapter objects",
    "test_only_deduplicable_creates_claim_idempotency": "fakes are not ToolAdapter objects",
    "test_repeated_create_returns_same_id_and_makes_one_record": "no idempotency: two records",
    "test_different_arguments_are_different_records": "calendar fake takes no start/time_zone",
    "test_write_is_undone_by_abort": "fakes have no undo",
    "test_undone_create_leaves_no_record": "fakes have no undo",
    "test_send_is_blocked_without_confirmation": "fake send_email sends with no gate",
    "test_delete_is_blocked_without_confirmation": "the fakes have no delete/trash tools",
}
FAKE_V2_ALREADY_CONFORMANT: frozenset[tuple[str, str]] = frozenset(
    {
        ("test_valid_minimal_args_accepted", "notion.create_task"),
        ("test_valid_minimal_args_accepted", "gmail.create_draft"),
        ("test_valid_minimal_args_accepted", "clipboard.read"),
        ("test_valid_minimal_args_accepted", "clipboard.write"),
    }
)


def contract_case(
    *, versions: tuple[str, ...] = ("1", "2"), where: Where | None = None
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Mark a test as a contract case for the given contract versions and tool filter."""

    def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        fn._contract_case = (versions, where)  # type: ignore[attr-defined]
        return fn

    return decorate


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    spec = getattr(metafunc.function, "_contract_case", None)
    if spec is None:
        return
    versions, where = spec
    params: list[Any] = []
    for impl in IMPLS:
        if impl.contract_version not in versions:
            continue
        contract = get_contract(impl.contract_version)
        for tool, schema in contract.schemas.items():
            if where is not None and not where(tool, schema, contract.info[tool]):
                continue
            marks: list[Any] = []
            if impl.live:
                marks.append(
                    pytest.mark.skipif(not HAVE_LIVE_APIS, reason="set HAVE_LIVE_APIS=1 to run")
                )
            if impl.name == "fake-v2":
                fn_name = metafunc.function.__name__
                if (fn_name, tool) not in FAKE_V2_ALREADY_CONFORMANT:
                    reason = FAKE_V2_GAP_REASONS[fn_name]  # KeyError: give a new case a reason
                    marks.append(pytest.mark.xfail(strict=True, reason=f"{XFAIL_REASON}: {reason}"))
            params.append(pytest.param(impl.name, tool, marks=marks, id=f"{impl.name}-{tool}"))
    metafunc.parametrize(("impl", "tool"), params)


@pytest.fixture
def subject(impl: str) -> Subject:
    return build_subject(IMPL_BY_NAME[impl])
