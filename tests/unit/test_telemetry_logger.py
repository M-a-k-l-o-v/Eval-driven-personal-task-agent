"""Tests for baymax.telemetry.logger."""

from __future__ import annotations

import io
import json

import pytest

from baymax.telemetry.logger import CostAccumulator, TelemetryLogger, _redact


def test_redact_strips_sensitive_fields():
    raw = {
        "user": "alice",
        "api_key": "secret123",
        "nested": {"authorization": "Bearer xyz", "ok": "fine"},
        "list_field": [{"token": "abc"}, "plain"],
    }
    out = _redact(raw)
    assert out["user"] == "alice"
    assert out["api_key"] == "***REDACTED***"
    assert out["nested"]["authorization"] == "***REDACTED***"
    assert out["nested"]["ok"] == "fine"
    assert out["list_field"][0]["token"] == "***REDACTED***"
    assert out["list_field"][1] == "plain"


def test_cost_accumulator_aggregates():
    cost = CostAccumulator()
    cost.add_llm(input_tokens=100, output_tokens=20, usd=0.001)
    cost.add_llm(input_tokens=50, output_tokens=10, usd=0.0005)
    cost.add_tool_call()
    cost.add_tool_call()
    assert cost.input_tokens == 150
    assert cost.output_tokens == 30
    assert cost.tool_call_count == 2
    assert abs(cost.usd - 0.0015) < 1e-9


def test_telemetry_trace_writes_events_and_summary():
    buffer = io.StringIO()
    logger = TelemetryLogger(output_stream=buffer)
    with logger.trace("test_root", extra_field="hello") as trace:
        trace.task_id = "run_42.1.0"
        logger.event(trace, "step_one", value=1)
        trace.cost.add_llm(input_tokens=10, output_tokens=5, usd=0.0001)
    output_lines = [json.loads(line) for line in buffer.getvalue().strip().split("\n")]
    # We expect: root started, step_one, root completed, trace_summary
    assert len(output_lines) >= 3
    events = [r["event"] for r in output_lines]
    assert "test_root" in events
    assert "step_one" in events
    assert "trace_summary" in events
    summary = next(r for r in output_lines if r["event"] == "trace_summary")
    assert summary["task_id"] == "run_42.1.0"
    assert summary["input_tokens"] == 10
    assert summary["cost_usd"] == 0.0001


def test_telemetry_redacts_sensitive_event_fields():
    buffer = io.StringIO()
    logger = TelemetryLogger(output_stream=buffer)
    with logger.trace("test_root") as trace:
        logger.event(trace, "secret_event", api_key="should-not-appear")
    output = buffer.getvalue()
    assert "should-not-appear" not in output
    assert "***REDACTED***" in output


# ----- content redaction (tool-contract/2, real tool adapters) -----


def test_content_fields_are_replaced_by_marker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BAYMAX_TRACE_FULL_CONTENT", raising=False)
    raw = {
        "tool": "gmail.create_draft",
        "arguments": {"recipient": "sam@example.com", "subject": "Lunch", "body": "see you at 1"},
        "data": {"prior_text": "old clipboard", "prior": {"title": "Dentist"}},
        "step_index": 2,
    }
    out = _redact(raw)
    assert out["tool"] == "gmail.create_draft"
    assert out["step_index"] == 2
    for key in ("recipient", "subject", "body"):
        assert out["arguments"][key].startswith("<content len=")
    assert out["data"]["prior_text"].startswith("<content len=")
    assert out["data"]["prior"] == "<content type=dict>"
    dumped = json.dumps(out)
    for secret in ("sam@example.com", "Lunch", "see you at 1", "old clipboard", "Dentist"):
        assert secret not in dumped


def test_same_value_gives_same_marker() -> None:
    a = _redact({"body": "hello"}, full_content=False)
    b = _redact({"body": "hello"}, full_content=False)
    c = _redact({"body": "hellp"}, full_content=False)
    assert a == b
    assert a != c


def test_email_addresses_masked_in_any_string() -> None:
    out = _redact({"error": "no contact for sam@example.com"}, full_content=False)
    assert out["error"] == "no contact for <email>"


def test_token_counts_are_not_redacted() -> None:
    out = _redact({"input_tokens": 120, "output_tokens": 40, "access_token": "x"})
    assert out["input_tokens"] == 120
    assert out["output_tokens"] == 40
    assert out["access_token"] == "***REDACTED***"


def test_debug_flag_keeps_content_but_never_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BAYMAX_TRACE_FULL_CONTENT", "1")
    out = _redact({"body": "see you at 1", "refresh_token": "abc", "to": "sam@example.com"})
    assert out["body"] == "see you at 1"
    assert out["to"] == "sam@example.com"
    assert out["refresh_token"] == "***REDACTED***"


def test_logger_output_has_no_content(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BAYMAX_TRACE_FULL_CONTENT", raising=False)
    stream = io.StringIO()
    logger = TelemetryLogger(output_stream=stream)
    with logger.trace("handle_request") as t:
        logger.event(t, "clarification_requested", question="Which Sam, sam@example.com?")
    assert "sam@example.com" not in stream.getvalue()
    assert "Which Sam" not in stream.getvalue()
