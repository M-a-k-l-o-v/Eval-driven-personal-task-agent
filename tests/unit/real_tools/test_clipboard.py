from __future__ import annotations

from datetime import datetime, timezone

import pytest

from baymax.core.adapters.protocol import ToolContext
from baymax.core.contracts import ActionLogEntry, ErrorType, ToolCallResult, ToolCallStep
from baymax.real_tools.clipboard import ClipboardNotLocalError, ClipboardRead, ClipboardWrite
from baymax.real_tools.config import ClipboardConfig
from baymax.real_tools.transport import CommandResult

from .fakes import FakeRunner, timeout

CTX = ToolContext(trace_id="t")
LOCAL = ClipboardConfig(service_host="127.0.0.1")
SECRET_CLIP = "SECRET-CLIPBOARD-CONTENT"


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.5", "example.com", ""])
def test_refuses_to_construct_when_not_localhost(host):
    runner = FakeRunner()
    with pytest.raises(ClipboardNotLocalError):
        ClipboardRead(runner, ClipboardConfig(service_host=host))
    with pytest.raises(ClipboardNotLocalError):
        ClipboardWrite(runner, ClipboardConfig(service_host=host))


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_constructs_on_localhost(host):
    assert ClipboardRead(FakeRunner(), ClipboardConfig(service_host=host)).kind == "read"


async def test_read_runs_pbpaste_only():
    runner = FakeRunner(CommandResult(0, "hello"))
    result = await ClipboardRead(runner, LOCAL).execute({}, CTX)
    assert result.success and result.data == {"text": "hello"}
    assert runner.calls == [(["/usr/bin/pbpaste"], None)]


async def test_read_failure_and_timeout_hide_content():
    failed = await ClipboardRead(
        FakeRunner(CommandResult(1, SECRET_CLIP, SECRET_CLIP)), LOCAL
    ).execute({}, CTX)
    assert failed.error_type == ErrorType.TOOL_EXECUTION_ERROR and SECRET_CLIP not in repr(failed)
    slow = await ClipboardRead(FakeRunner(timeout()), LOCAL).execute({}, CTX)
    assert (slow.error_type, slow.retryable) == (ErrorType.TOOL_TIMEOUT, True)


async def test_read_rejects_arguments():
    result = await ClipboardRead(FakeRunner(), LOCAL).execute({"x": 1}, CTX)
    assert result.error_type == ErrorType.ARGUMENT_TYPE_ERROR


async def test_write_reads_first_then_copies_via_stdin():
    runner = FakeRunner(CommandResult(0, "old text"), CommandResult(0))
    result = await ClipboardWrite(runner, LOCAL).execute({"text": "new text"}, CTX)
    assert result.success and result.data == {"prior_text": "old text"}
    assert runner.calls == [(["/usr/bin/pbpaste"], None), (["/usr/bin/pbcopy"], "new text")]


async def test_write_undo_restores_previous_text():
    runner = FakeRunner(CommandResult(0, "old text"), CommandResult(0), CommandResult(0))
    tool = ClipboardWrite(runner, LOCAL)
    result = await tool.execute({"text": "new text"}, CTX)
    now = datetime.now(timezone.utc)
    done = ActionLogEntry(
        step=ToolCallStep(tool="clipboard.write", arguments={"text": "new text"}),
        result=result,
        started_at=now,
        completed_at=now,
    )
    assert (await tool.undo(done)).success
    assert runner.calls[2] == (["/usr/bin/pbcopy"], "old text")


async def test_write_undo_without_prior_fails_cleanly():
    tool = ClipboardWrite(FakeRunner(), LOCAL)
    now = datetime.now(timezone.utc)
    entry = ActionLogEntry(
        step=ToolCallStep(tool="clipboard.write", arguments={"text": "x"}),
        result=ToolCallResult(success=True, tool="clipboard.write"),
        started_at=now,
        completed_at=now,
    )
    out = await tool.undo(entry)
    assert not out.success


async def test_write_failures_do_not_leak_text():
    bad_copy = FakeRunner(CommandResult(0, SECRET_CLIP), CommandResult(1, "", SECRET_CLIP))
    result = await ClipboardWrite(bad_copy, LOCAL).execute({"text": SECRET_CLIP}, CTX)
    assert not result.success and SECRET_CLIP not in repr(result)
    slow = await ClipboardWrite(FakeRunner(timeout()), LOCAL).execute({"text": SECRET_CLIP}, CTX)
    assert slow.error_type == ErrorType.TOOL_TIMEOUT and SECRET_CLIP not in repr(slow)


def test_flags():
    write = ClipboardWrite(FakeRunner(), LOCAL)
    assert (write.kind, write.reversible, write.idempotent, write.requires_verification) == (
        "write",
        True,
        False,
        False,
    )
