"""AdapterDispatcher branches, using test-local fake tool adapters (no network)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from baymax.core.adapters.dispatcher import (
    AdapterDispatcher,
    backoff_delay,
    should_retry,
)
from baymax.core.adapters.protocol import ToolAdapterBase, ToolContext, confirmation_digest
from baymax.core.contracts import (
    TOOL_CONTRACT_VERSION,
    ActionLogEntry,
    ErrorType,
    ToolCallResult,
    ToolCallStep,
    UndoResult,
)


class ScriptedToolAdapter(ToolAdapterBase):
    """Returns scripted results in order; records calls and undos."""

    def __init__(self, *, results=None, delay_s: float = 0.0, undo_ok: bool = True, **kw):
        super().__init__(**kw)
        self._results = list(results or [])
        self._delay_s = delay_s
        self._undo_ok = undo_ok
        self.calls = 0
        self.undo_log: list[str] = []

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        self.calls += 1
        if self._delay_s:
            await asyncio.sleep(self._delay_s)
        if self._results:
            return self._results.pop(0)
        return ok(self.name)

    async def undo(self, entry: ActionLogEntry) -> UndoResult:
        self.undo_log.append(entry.step.tool)
        return UndoResult(
            success=self._undo_ok, tool=self.name, error=None if self._undo_ok else "boom"
        )


def ok(tool: str) -> ToolCallResult:
    return ToolCallResult(success=True, tool=tool, external_id="x1")


def rate_limited(tool: str, retry_after_s: float | None = None) -> ToolCallResult:
    return ToolCallResult(
        success=False,
        tool=tool,
        error="429",
        error_type=ErrorType.RATE_LIMITED,
        retryable=True,
        retry_after_s=retry_after_s,
    )


def step(tool: str, **args: Any) -> ToolCallStep:
    return ToolCallStep(tool=tool, arguments=args)


CTX = ToolContext(trace_id="t1")


class Sleeps:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, s: float) -> None:
        self.delays.append(s)


def make(tool_adapters, ctx=CTX, **kw):
    sleeps = Sleeps()
    return AdapterDispatcher(tool_adapters, ctx, sleep=sleeps, **kw), sleeps


# ---------------------------------------------------------------- should_retry


def test_should_retry_matrix():
    read = ScriptedToolAdapter(name="gmail.search_messages", kind="read", reversible=True)
    write = ScriptedToolAdapter(name="notion.create_task", kind="write", reversible=True)
    dedup = ScriptedToolAdapter(
        name="calendar.create_event", kind="write", reversible=True, idempotent=True
    )
    fail = rate_limited("x")
    assert should_retry(read, fail, 1)
    assert not should_retry(write, fail, 1)
    assert should_retry(dedup, fail, 1)
    assert not should_retry(read, fail, 3)  # attempts exhausted
    assert not should_retry(read, ok("x"), 1)
    permanent = fail.model_copy(update={"retryable": False})
    assert not should_retry(read, permanent, 1)


def test_backoff_caps_and_honours_retry_after():
    plain = rate_limited("x")
    assert backoff_delay(1, plain, base_delay_s=1, factor=2, max_delay_s=10) == 1
    assert backoff_delay(3, plain, base_delay_s=1, factor=2, max_delay_s=10) == 4
    assert backoff_delay(10, plain, base_delay_s=1, factor=2, max_delay_s=10) == 10
    hinted = rate_limited("x", retry_after_s=7)
    assert backoff_delay(1, hinted, base_delay_s=1, factor=2, max_delay_s=10) == 7
    huge = rate_limited("x", retry_after_s=999)
    assert backoff_delay(1, huge, base_delay_s=1, factor=2, max_delay_s=10) == 10


# ----------------------------------------------------------------- retry paths


async def test_write_is_never_retried():
    w = ScriptedToolAdapter(
        name="notion.create_task", kind="write", reversible=True, results=[rate_limited("n")] * 3
    )
    d, sleeps = make([w])
    result = await d(step("notion.create_task", title="a"))
    assert not result.success
    assert w.calls == 1
    assert sleeps.delays == []
    assert len(d.action_log) == 1


async def test_read_retried_on_429_honouring_retry_after():
    r = ScriptedToolAdapter(
        name="gmail.search_messages",
        kind="read",
        reversible=True,
        results=[rate_limited("g", 7), rate_limited("g", None), ok("gmail.search_messages")],
    )
    d, sleeps = make([r], base_delay_s=0.5)
    result = await d(step("gmail.search_messages", query="q"))
    assert result.success
    assert r.calls == 3
    assert sleeps.delays == [7, 1.0]  # Retry-After beats 0.5; then plain backoff 0.5*2
    assert [e.attempt_number for e in d.action_log] == [1, 2, 3]
    assert result.tool_contract_version == TOOL_CONTRACT_VERSION


async def test_idempotent_write_is_retried():
    w = ScriptedToolAdapter(
        name="calendar.create_event",
        kind="write",
        reversible=True,
        idempotent=True,
        results=[rate_limited("c"), ok("calendar.create_event")],
    )
    d, _ = make([w])
    assert (await d(step("calendar.create_event"))).success
    assert w.calls == 2


async def test_read_gives_up_after_max_attempts():
    r = ScriptedToolAdapter(
        name="clipboard.read", kind="read", reversible=True, results=[rate_limited("c")] * 5
    )
    d, sleeps = make([r], max_attempts=3)
    result = await d(step("clipboard.read"))
    assert not result.success
    assert r.calls == 3
    assert len(sleeps.delays) == 2


async def test_no_retry_when_backoff_exceeds_deadline():
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    ctx = ToolContext(trace_id="t", deadline=now + timedelta(seconds=2))
    r = ScriptedToolAdapter(
        name="clipboard.read", kind="read", reversible=True, results=[rate_limited("c", 30)] * 3
    )
    d, sleeps = make([r], ctx=ctx, clock=lambda: now)
    await d(step("clipboard.read"))
    assert r.calls == 1
    assert sleeps.delays == []


# --------------------------------------------------------------------- timeout


async def test_timeout_returns_tool_timeout_and_write_not_retried():
    w = ScriptedToolAdapter(
        name="notion.create_task", kind="write", reversible=True, timeout_s=0.01, delay_s=1.0
    )
    d, _ = make([w])
    result = await d(step("notion.create_task"))
    assert result.error_type == ErrorType.TOOL_TIMEOUT
    assert w.calls == 1


async def test_timeout_on_read_is_retried():
    r = ScriptedToolAdapter(
        name="clipboard.read", kind="read", reversible=True, timeout_s=0.01, delay_s=1.0
    )
    d, sleeps = make([r], max_attempts=2)
    result = await d(step("clipboard.read"))
    assert result.error_type == ErrorType.TOOL_TIMEOUT
    assert r.calls == 2
    assert len(sleeps.delays) == 1


async def test_passed_deadline_skips_execution():
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    ctx = ToolContext(trace_id="t", deadline=now - timedelta(seconds=1))
    r = ScriptedToolAdapter(name="clipboard.read", kind="read", reversible=True)
    d, _ = make([r], ctx=ctx, clock=lambda: now)
    result = await d(step("clipboard.read"))
    assert result.error_type == ErrorType.TOOL_TIMEOUT
    assert r.calls == 0


async def test_exception_becomes_tool_execution_error():
    class Boom(ScriptedToolAdapter):
        async def execute(self, args, ctx):
            raise RuntimeError("kaput")

    d, _ = make([Boom(name="clipboard.read", kind="read", reversible=True)])
    result = await d(step("clipboard.read"))
    assert result.error_type == ErrorType.TOOL_EXECUTION_ERROR
    assert "kaput" in (result.error or "")
    assert not result.retryable


async def test_unknown_tool():
    d, _ = make([])
    result = await d(step("notion.nope"))
    assert result.error_type == ErrorType.PLAN_VALIDATION_ERROR


def test_duplicate_registration_rejected():
    a = ScriptedToolAdapter(name="clipboard.read", kind="read", reversible=True)
    b = ScriptedToolAdapter(name="clipboard.read", kind="read", reversible=True)
    with pytest.raises(ValueError, match="duplicate"):
        AdapterDispatcher([a, b], CTX)


# ------------------------------------------------------------------------ gate


def test_irreversible_write_auto_requires_verification():
    send = ScriptedToolAdapter(name="gmail.send_email", kind="write", reversible=False)
    assert send.requires_verification
    assert not ScriptedToolAdapter(name="x.y", kind="write", reversible=True).requires_verification
    assert not ScriptedToolAdapter(name="x.z", kind="read", reversible=False).requires_verification


def test_hand_written_adapter_cannot_skip_gate():
    send = ScriptedToolAdapter(name="gmail.send_email", kind="write", reversible=False)
    send.requires_verification = False
    with pytest.raises(ValueError, match="requires_verification"):
        AdapterDispatcher([send], CTX)


def test_delete_tool_is_always_gated_even_if_reversible():
    trash = ScriptedToolAdapter(
        name="notion.trash_page", kind="write", reversible=True, deletes=True
    )
    assert trash.requires_verification
    trash.requires_verification = False
    with pytest.raises(ValueError, match="requires_verification"):
        AdapterDispatcher([trash], CTX)


async def test_gate_blocks_reversible_delete_without_token():
    trash = ScriptedToolAdapter(
        name="notion.trash_page", kind="write", reversible=True, deletes=True
    )
    d, _ = make([trash])
    result = await d(step("notion.trash_page", page_id="p1"))
    assert result.requires_confirmation and not result.success
    assert trash.calls == 0 and d.action_log == []
    assert result.confirmation_summary == "notion.trash_page (needs confirmation) with: page_id"
    assert result.confirmation_reason is not None
    assert "confirmation" in result.confirmation_reason


async def test_gate_blocks_without_token():
    send = ScriptedToolAdapter(name="gmail.send_email", kind="write", reversible=False)
    d, _ = make([send])
    result = await d(step("gmail.send_email", to="a@b.c", body="secret"))
    assert result.requires_confirmation
    assert not result.success
    assert send.calls == 0
    assert d.action_log == []
    assert "gmail.send_email" in (result.confirmation_summary or "")
    assert "secret" not in (result.confirmation_summary or "")  # names only by default


async def test_gate_custom_summary():
    class WithSummary(ScriptedToolAdapter):
        def summarize(self, args):
            return f"Send email to {args['to']}"

    send = WithSummary(name="gmail.send_email", kind="write", reversible=False)
    d, _ = make([send])
    result = await d(step("gmail.send_email", to="a@b.c"))
    assert result.confirmation_summary == "Send email to a@b.c"


async def test_gate_passes_with_the_digest_of_this_exact_call():
    send = ScriptedToolAdapter(name="gmail.send_email", kind="write", reversible=False)
    token = confirmation_digest("gmail.send_email", {"to": "a@b.c", "body": "hi"})
    d, _ = make([send], ctx=ToolContext(trace_id="t", confirmation_token=token))
    result = await d(step("gmail.send_email", body="hi", to="a@b.c"))  # key order irrelevant
    assert result.success
    assert send.calls == 1


async def test_gated_result_carries_the_digest_to_confirm_with():
    trash = ScriptedToolAdapter(
        name="notion.trash_page", kind="write", reversible=True, deletes=True
    )
    d, _ = make([trash])
    blocked = await d(step("notion.trash_page", page_id="p1"))
    assert blocked.requires_confirmation
    assert blocked.confirmation_digest == confirmation_digest(
        "notion.trash_page", {"page_id": "p1"}
    )
    ctx = ToolContext(trace_id="t", confirmation_token=blocked.confirmation_digest)
    confirmed = await d.dispatch(step("notion.trash_page", page_id="p1"), ctx)
    assert confirmed.success and trash.calls == 1


@pytest.mark.parametrize(
    ("token_tool", "token_args"),
    [
        ("notion.trash_page", {"page_id": "p2"}),  # same tool, other arguments
        ("notion.trash_page", {"page_id": "p1", "extra": 1}),  # extra argument
        ("calendar.delete_event", {"page_id": "p1"}),  # other tool, same arguments
    ],
)
async def test_token_for_another_call_is_refused(token_tool, token_args):
    trash = ScriptedToolAdapter(
        name="notion.trash_page", kind="write", reversible=True, deletes=True
    )
    token = confirmation_digest(token_tool, token_args)
    d, _ = make([trash], ctx=ToolContext(trace_id="t", confirmation_token=token))
    result = await d(step("notion.trash_page", page_id="p1"))
    assert not result.success and result.requires_confirmation
    assert result.error == "confirmation does not match this call"
    assert trash.calls == 0 and d.action_log == []


async def test_arbitrary_non_empty_token_is_refused():
    send = ScriptedToolAdapter(name="gmail.send_email", kind="write", reversible=False)
    d, _ = make([send], ctx=ToolContext(trace_id="t", confirmation_token="ok-123"))
    result = await d(step("gmail.send_email"))
    assert not result.success and result.requires_confirmation and send.calls == 0


def test_confirmation_digest_is_deterministic_and_call_specific():
    a = confirmation_digest("x.y", {"a": 1, "b": [1, 2]})
    assert a == confirmation_digest("x.y", {"b": [1, 2], "a": 1})
    assert a != confirmation_digest("x.y", {"a": 1, "b": [2, 1]})
    assert a != confirmation_digest("x.z", {"a": 1, "b": [1, 2]})
    assert len(a) == 64


# ----------------------------------------------------------------------- abort


async def test_undo_runs_in_reverse_order():
    a = ScriptedToolAdapter(name="notion.create_task", kind="write", reversible=True)
    b = ScriptedToolAdapter(name="calendar.create_event", kind="write", reversible=True)
    d, _ = make([a, b])
    await d(step("notion.create_task"))
    await d(step("calendar.create_event"))
    report = await d.abort()
    assert [e.step.tool for e in report.undone] == ["calendar.create_event", "notion.create_task"]
    assert report.clean


async def test_abort_is_idempotent():
    a = ScriptedToolAdapter(name="notion.create_task", kind="write", reversible=True)
    d, _ = make([a])
    await d(step("notion.create_task"))
    await d.abort()
    await d.abort()
    assert a.undo_log == ["notion.create_task"]


async def test_irreversible_flagged_not_undone():
    task = ScriptedToolAdapter(name="notion.create_task", kind="write", reversible=True)
    send = ScriptedToolAdapter(name="gmail.send_email", kind="write", reversible=False)
    token = confirmation_digest("gmail.send_email", {})
    d, _ = make([task, send], ctx=ToolContext(trace_id="t", confirmation_token=token))
    await d(step("notion.create_task"))
    await d(step("gmail.send_email"))
    report = await d.abort()
    assert [e.step.tool for e in report.uncommitted_side_effects] == ["gmail.send_email"]
    assert [e.step.tool for e in report.undone] == ["notion.create_task"]
    assert send.undo_log == []
    assert not report.clean


async def test_reads_and_failures_are_not_undone():
    r = ScriptedToolAdapter(name="clipboard.read", kind="read", reversible=True)
    w = ScriptedToolAdapter(
        name="notion.create_task",
        kind="write",
        reversible=True,
        results=[
            ToolCallResult(
                success=False, tool="notion.create_task", error="bad", error_type=ErrorType.CONFLICT
            )
        ],
    )
    d, _ = make([r, w])
    await d(step("clipboard.read"))
    await d(step("notion.create_task"))
    report = await d.abort()
    assert r.undo_log == [] and w.undo_log == []
    assert report.clean


async def test_failed_undo_is_reported_and_walk_continues():
    a = ScriptedToolAdapter(name="notion.create_task", kind="write", reversible=True)
    b = ScriptedToolAdapter(
        name="calendar.create_event", kind="write", reversible=True, undo_ok=False
    )
    d, _ = make([a, b])
    await d(step("notion.create_task"))
    await d(step("calendar.create_event"))
    report = await d.abort()
    assert [e.step.tool for e, _ in report.undo_failed] == ["calendar.create_event"]
    assert [e.step.tool for e in report.undone] == ["notion.create_task"]


async def test_undo_exception_is_contained():
    class BadUndo(ScriptedToolAdapter):
        async def undo(self, entry):
            raise NotImplementedError("no undo")

    a = BadUndo(name="notion.create_task", kind="write", reversible=True)
    d, _ = make([a])
    await d(step("notion.create_task"))
    report = await d.abort()
    assert len(report.undo_failed) == 1


async def test_timed_out_write_is_unknown_outcome():
    w = ScriptedToolAdapter(
        name="notion.create_task", kind="write", reversible=True, timeout_s=0.01, delay_s=1.0
    )
    d, _ = make([w])
    await d(step("notion.create_task"))
    report = await d.abort()
    assert len(report.unknown_outcome) == 1
    assert w.undo_log == []
