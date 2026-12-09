"""Parametrisation for the tool-contract suite.

A test marked with `@contract_case(...)` takes `impl` and `tool` arguments. This hook expands
it into one case per (subject kind, tool in that subject's contract) that passes the filter.
`subject` is a fresh, empty subject for the test's `impl`.

Cases for `fake-v2` that fail today are listed in `FAKE_V2_GAPS` below and run as strict xfail,
so the day Ronin's fakes conform, the xfail flips to a failure and the entry must be deleted.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from baymax.core.tools.registry import ToolInfo, get_contract
from tests.contract.harness import HAVE_LIVE_APIS, IMPL_BY_NAME, IMPLS, Subject, build_subject

Where = Callable[[str, dict[str, Any], ToolInfo], bool]

XFAIL_REASON = "fakes not yet on tool-contract/2"

# (test function name, tool or "*") -> why the v1 fakes fail this v2 case.
FAKE_V2_GAPS: dict[tuple[str, str], str] = {}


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
                reason = FAKE_V2_GAPS.get((metafunc.function.__name__, tool)) or FAKE_V2_GAPS.get(
                    (metafunc.function.__name__, "*")
                )
                if reason:
                    marks.append(pytest.mark.xfail(strict=True, reason=f"{XFAIL_REASON}: {reason}"))
            params.append(pytest.param(impl.name, tool, marks=marks, id=f"{impl.name}-{tool}"))
    metafunc.parametrize(("impl", "tool"), params)


@pytest.fixture
def subject(impl: str) -> Subject:
    return build_subject(IMPL_BY_NAME[impl])
