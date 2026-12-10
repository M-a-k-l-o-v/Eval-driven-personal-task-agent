"""BAYMAX_TOOL_BACKEND: `fake` keeps the old path; `real` runs through AdapterDispatcher.

No network, Keychain or clipboard: the real tool adapters get fake transports.
"""

from __future__ import annotations

import io

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from baymax.core.adapters.protocol import confirmation_digest
from baymax.core.contracts import AgentResponse, ToolCallStep
from baymax.core.exceptions import BackendConfigError
from baymax.core.meta_tools import META_TOOLS_V1_VERSION, META_TOOLS_V2_VERSION
from baymax.core.tools.registry import TOOL_CONTRACT_V2, get_contract
from baymax.real_tools import RealToolsConfig, build_tool_adapters
from baymax.real_tools.config import GmailConfig, NotionConfig
from baymax.service.api import AppState, _register_exception_handlers, create_app, health, invoke
from baymax.service.inference import InterpretResult, PlanRequest, PlanResult
from baymax.service.tool_backend import RealToolBackend, tool_backend_from_env
from baymax.telemetry.logger import TelemetryLogger
from tests.fakes.backend import FakeBackend, make_plan_result
from tests.unit.real_tools.fakes import DictStore, FakeAuth, FakeRunner, FakeTransport, resp

AGENT_RESPONSE_KEYS = set(AgentResponse.model_fields)
LIST_ARGS = {"time_min": "2030-01-15T10:00:00+00:00", "time_max": "2030-01-16T10:00:00+00:00"}


class RecordingBackend(FakeBackend):
    def __init__(self, plan: PlanResult) -> None:
        super().__init__(
            plan_side_effects=[plan],
            interpret_side_effects=[InterpretResult(response_text="done")],
        )
        self.plan_requests: list[PlanRequest] = []

    async def plan_task(self, request: PlanRequest) -> PlanResult:
        self.plan_requests.append(request)
        return await super().plan_task(request)


def _app(backend: FakeBackend, real_tools: RealToolBackend | None = None) -> FastAPI:
    app = FastAPI()
    state = AppState(
        inference=backend,
        telemetry=TelemetryLogger(output_stream=io.StringIO()),
        real_tools=real_tools,
    )
    state.warmed_up = True
    app.state.baymax = state
    app.get("/health")(health)
    app.post("/invoke")(invoke)
    _register_exception_handlers(app)
    return app


def _real(transport: FakeTransport) -> RealToolBackend:
    config = RealToolsConfig(
        notion=NotionConfig(data_source_id="ds-1"), gmail=GmailConfig(sender="me@example.com")
    )
    adapters = build_tool_adapters(
        config,
        transport=transport,
        credentials=DictStore({"notion_token": "SECRET-NOTION"}),
        runner=FakeRunner(),
        google_auth=FakeAuth(),
    )
    return RealToolBackend(adapters, get_contract("2"))


def _plan(*steps: ToolCallStep) -> PlanResult:
    return make_plan_result(plan=list(steps))


# ---- selecting the backend --------------------------------------------------------


@pytest.mark.parametrize("env", [{}, {"BAYMAX_TOOL_BACKEND": ""}, {"BAYMAX_TOOL_BACKEND": "fake"}])
def test_unset_or_fake_selects_fake(env: dict[str, str]) -> None:
    assert tool_backend_from_env(env) == "fake"


def test_real_selects_real() -> None:
    assert tool_backend_from_env({"BAYMAX_TOOL_BACKEND": "real"}) == "real"


@pytest.mark.parametrize("value", ["Real", "live", "fakes"])
def test_unknown_value_is_a_clear_config_error(value: str) -> None:
    with pytest.raises(BackendConfigError, match="BAYMAX_TOOL_BACKEND") as info:
        tool_backend_from_env({"BAYMAX_TOOL_BACKEND": value})
    assert repr(value) in str(info.value)


def test_unknown_value_fails_service_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BAYMAX_TOOL_BACKEND", "bogus")
    with pytest.raises(BackendConfigError, match="BAYMAX_TOOL_BACKEND"):
        with TestClient(create_app()):
            pass


def test_real_backend_from_env_maps_bad_config_to_config_error() -> None:
    with pytest.raises(BackendConfigError, match="Gmail"):
        RealToolBackend.from_env({"BAYMAX_GMAIL_SENDER": "nope"})


def test_real_backend_from_env_builds_without_io() -> None:
    real = RealToolBackend.from_env({"BAYMAX_NOTION_DATA_SOURCE_ID": "ds-1"})
    assert "notion.create_task" in real.tool_adapters
    assert real.meta_tools_version == META_TOOLS_V2_VERSION


# ---- fake path unchanged ----------------------------------------------------------


def test_fake_path_uses_client_schemas_meta_tools_v1_and_plain_agent_response() -> None:
    backend = RecordingBackend(
        _plan(ToolCallStep(tool="clipboard.write", arguments={"text": "hi"}))
    )
    schemas = {"clipboard.write": {"type": "object"}}
    with TestClient(_app(backend)) as client:
        r = client.post(
            "/invoke",
            json={
                "user_input": "copy hi",
                "available_tools": ["clipboard.write"],
                "tool_schemas": schemas,
                "initial_state": {"clipboard": {"text": ""}},
            },
        )
    assert r.status_code == 200
    assert set(r.json()) == AGENT_RESPONSE_KEYS
    assert r.json()["decision_type"] == "act"
    (request,) = backend.plan_requests
    assert request.meta_tools_version == META_TOOLS_V1_VERSION
    assert request.tool_schemas == schemas


# ---- real path ----------------------------------------------------------------------


def test_real_path_routes_through_adapter_dispatcher_with_v2_schemas() -> None:
    transport = FakeTransport(resp(200, {"items": []}))
    backend = RecordingBackend(
        _plan(ToolCallStep(tool="calendar.list_events", arguments=LIST_ARGS))
    )
    with TestClient(_app(backend, _real(transport))) as client:
        r = client.post(
            "/invoke",
            json={"user_input": "what's on tomorrow", "available_tools": ["calendar.list_events"]},
        )
    assert r.status_code == 200
    body = r.json()
    assert body["decision_type"] == "act"
    assert body["confirmation_reason"] is None and body["confirmation_digest"] is None
    (sent,) = transport.requests
    assert sent.method == "GET" and "/calendars/primary/events" in sent.url
    (request,) = backend.plan_requests
    assert request.meta_tools_version == META_TOOLS_V2_VERSION
    assert request.tool_schemas == {
        "calendar.list_events": TOOL_CONTRACT_V2["calendar.list_events"]
    }


def test_real_path_gated_step_is_clarification_with_reason_and_digest() -> None:
    transport = FakeTransport()  # any request would fail the test
    args = {"event_id": "ev1"}
    backend = RecordingBackend(_plan(ToolCallStep(tool="calendar.delete_event", arguments=args)))
    with TestClient(_app(backend, _real(transport))) as client:
        r = client.post(
            "/invoke",
            json={"user_input": "delete it", "available_tools": ["calendar.delete_event"]},
        )
    body = r.json()
    assert r.status_code == 200
    assert body["decision_type"] == "clarify"
    assert body["tool_calls"] == []
    assert body["confirmation_digest"] == confirmation_digest("calendar.delete_event", args)
    assert body["confirmation_reason"] and body["confirmation_reason"] in body["message"]
    assert transport.requests == []


def test_real_path_runs_gated_step_with_matching_confirmation_token() -> None:
    transport = FakeTransport(resp(204))
    args = {"event_id": "ev1"}
    backend = RecordingBackend(_plan(ToolCallStep(tool="calendar.delete_event", arguments=args)))
    with TestClient(_app(backend, _real(transport))) as client:
        r = client.post(
            "/invoke",
            json={
                "user_input": "delete it",
                "available_tools": ["calendar.delete_event"],
                "confirmation_token": confirmation_digest("calendar.delete_event", args),
            },
        )
    assert r.json()["decision_type"] == "act"
    assert [req.method for req in transport.requests] == ["DELETE"]


def test_real_path_never_retries_a_failed_non_idempotent_write() -> None:
    transport = FakeTransport(resp(500, {"code": "internal_server_error"}))
    backend = RecordingBackend(
        _plan(ToolCallStep(tool="notion.create_task", arguments={"title": "x"}))
    )
    with TestClient(_app(backend, _real(transport))) as client:
        r = client.post(
            "/invoke", json={"user_input": "add x", "available_tools": ["notion.create_task"]}
        )
    assert r.json()["decision_type"] == "refuse"
    assert len(transport.requests) == 1


@pytest.mark.parametrize(
    ("extra", "detail"),
    [
        ({"initial_state": {"clipboard": "x"}}, "initial_state"),
        ({"tool_schemas": {"calendar.list_events": {}}}, "tool_schemas"),
        ({"available_tools": ["gmail.send_email"]}, "gmail.send_email"),
        ({"available_tools": ["made.up"]}, "made.up"),
    ],
)
def test_real_path_rejects_fake_only_or_unavailable_inputs(extra: dict, detail: str) -> None:
    transport = FakeTransport()
    backend = RecordingBackend(_plan())
    payload = {"user_input": "hi", "available_tools": ["calendar.list_events"], **extra}
    with TestClient(_app(backend, _real(transport))) as client:
        r = client.post("/invoke", json=payload)
    assert r.status_code == 400
    assert detail in r.json()["detail"]
    assert backend.plan_requests == [] and transport.requests == []


def test_openai_tool_definitions_carry_the_requested_meta_tools_text() -> None:
    from baymax.core.meta_tools import meta_tool_specs
    from baymax.service.inference import _META_TOOLS, _build_openai_tool_definitions

    assert _build_openai_tool_definitions([], {}) == _META_TOOLS
    v2 = _build_openai_tool_definitions([], {}, META_TOOLS_V2_VERSION)
    assert [d["function"] for d in v2] == meta_tool_specs(META_TOOLS_V2_VERSION)
