from __future__ import annotations

from datetime import datetime, timezone

import pytest

from baymax.core.adapters.protocol import ToolContext
from baymax.core.contracts import ActionLogEntry, ErrorType, ToolCallResult, ToolCallStep
from baymax.real_tools.config import NotionConfig
from baymax.real_tools.notion import NotionCreateTask, NotionQueryTasks, NotionUpdateTask

from .fakes import DictStore, FakeTransport, resp, timeout

CTX = ToolContext(trace_id="t")
TOKEN = "ntn_SECRET_TOKEN"
CONFIG = NotionConfig(
    data_source_id="ds-1",
    title_property="Task",
    status_property="State",
    due_date_property="Due",
    status_map={"open": "To do", "done": "Complete"},
)
HEADERS = {
    "Authorization": f"Bearer {TOKEN}",
    "Notion-Version": "2025-09-03",
    "Accept": "application/json",
    "Content-Type": "application/json",
}


def make(cls, *queued, token: str | None = TOKEN):
    t = FakeTransport(*queued)
    store = DictStore({"notion_token": token} if token else {})
    return cls(t, store, CONFIG), t


def entry(tool: str, args: dict, result: ToolCallResult) -> ActionLogEntry:
    now = datetime.now(timezone.utc)
    return ActionLogEntry(
        step=ToolCallStep(tool=tool, arguments=args),
        result=result,
        started_at=now,
        completed_at=now,
    )


async def test_create_request_exact_and_external_id():
    tool, t = make(NotionCreateTask, resp(200, {"id": "page-1"}))
    result = await tool.execute(
        {"title": "Pay rent", "due_date": "2026-12-20", "status": "done"}, CTX
    )
    assert (
        result.success and result.external_id == "page-1" and result.data == {"task_id": "page-1"}
    )
    (r,) = t.requests
    assert (r.method, r.url) == ("POST", "https://api.notion.com/v1/pages")
    assert r.headers == HEADERS
    assert r.json == {
        "parent": {"type": "data_source_id", "data_source_id": "ds-1"},
        "properties": {
            "Task": {"title": [{"text": {"content": "Pay rent"}}]},
            "Due": {"date": {"start": "2026-12-20"}},
            "State": {"status": {"name": "Complete"}},
        },
    }


async def test_create_title_only_omits_optional_properties_and_flags():
    tool, t = make(NotionCreateTask, resp(200, {"id": "p"}))
    await tool.execute({"title": "x"}, CTX)
    assert list(t.requests[0].json["properties"]) == ["Task"]
    assert (tool.kind, tool.reversible, tool.idempotent) == ("write", True, False)


async def test_select_property_type_uses_select_key():
    cfg = NotionConfig(data_source_id="ds", status_property_type="select")
    t = FakeTransport(resp(200, {"id": "p"}))
    await NotionCreateTask(t, DictStore({"notion_token": TOKEN}), cfg).execute(
        {"title": "x", "status": "open"}, CTX
    )
    assert t.requests[0].json["properties"]["Status"] == {"select": {"name": "Not started"}}


async def test_database_id_is_not_accepted_from_model():
    tool, t = make(NotionCreateTask)
    result = await tool.execute({"title": "x", "data_source_id": "other"}, CTX)
    assert result.error_type == ErrorType.ARGUMENT_TYPE_ERROR and t.requests == []


@pytest.mark.parametrize(
    ("response", "etype", "retryable", "retry_after"),
    [
        (resp(401, {"code": "unauthorized"}), ErrorType.AUTH_ERROR, False, None),
        (resp(403, {"code": "restricted_resource"}), ErrorType.AUTH_ERROR, False, None),
        (resp(404, {"code": "object_not_found"}), ErrorType.NOT_FOUND, False, None),
        (resp(409, {"code": "conflict_error"}), ErrorType.CONFLICT, False, None),
        (resp(429, {"code": "rate_limited"}, retry_after="3"), ErrorType.RATE_LIMITED, True, 3.0),
        (resp(500, {"code": "internal_server_error"}), ErrorType.TOOL_EXECUTION_ERROR, True, None),
    ],
)
async def test_http_errors_map_without_provider_message(response, etype, retryable, retry_after):
    body = dict(response.json)
    body["message"] = "SECRET title leaked by provider"
    tool, _ = make(NotionCreateTask, type(response)(response.status, response.headers, body))
    result = await tool.execute({"title": "x"}, CTX)
    assert (result.error_type, result.retryable, result.retry_after_s) == (
        etype,
        retryable,
        retry_after,
    )
    assert "SECRET" not in repr(result) and TOKEN not in repr(result)
    assert not tool.idempotent  # so should_retry is False even for a retryable 5xx


async def test_create_timeout_and_missing_credential():
    tool, _ = make(NotionCreateTask, timeout())
    assert (await tool.execute({"title": "x"}, CTX)).error_type == ErrorType.TOOL_TIMEOUT
    tool, t = make(NotionCreateTask, token=None)
    result = await tool.execute({"title": "x"}, CTX)
    assert result.error_type == ErrorType.AUTH_ERROR and t.requests == []


async def test_create_undo_trashes_page_with_in_trash():
    tool, t = make(NotionCreateTask, resp(200, {}), resp(404))
    done = entry(
        "notion.create_task",
        {"title": "x"},
        ToolCallResult(success=True, tool="x", external_id="p/1"),
    )
    assert (await tool.undo(done)).success
    r = t.requests[0]
    assert (r.method, r.url, r.json) == (
        "PATCH",
        "https://api.notion.com/v1/pages/p%2F1",
        {"in_trash": True},
    )
    assert "archived" not in repr([r.json for r in t.requests])
    failed = await tool.undo(done)
    assert not failed.success and failed.error == "notion returned HTTP 404"


PAGE = {
    "id": "p1",
    "parent": {"type": "data_source_id", "data_source_id": "ds-1"},
    "properties": {
        "Task": {"title": [{"plain_text": "Old "}, {"plain_text": "title"}]},
        "State": {"status": {"name": "To do"}},
        "Due": {"date": {"start": "2026-12-01"}},
    },
}


async def test_update_reads_prior_then_patches_and_undo_restores():
    tool, t = make(NotionUpdateTask, resp(200, PAGE), resp(200, {}), resp(200, {}))
    args = {"task_id": "p1", "status": "done", "due_date": "2026-12-25"}
    result = await tool.execute(args, CTX)
    assert result.success and result.external_id == "p1"
    get, patch = t.requests
    assert (get.method, get.url) == ("GET", "https://api.notion.com/v1/pages/p1")
    assert (patch.method, patch.url) == ("PATCH", "https://api.notion.com/v1/pages/p1")
    assert patch.json == {
        "properties": {
            "State": {"status": {"name": "Complete"}},
            "Due": {"date": {"start": "2026-12-25"}},
        }
    }
    assert result.data["prior"] == {"status": "To do", "due_date": "2026-12-01"}

    assert (await tool.undo(entry("notion.update_task", args, result))).success
    assert t.requests[2].json == {
        "properties": {
            "State": {"status": {"name": "To do"}},
            "Due": {"date": {"start": "2026-12-01"}},
        }
    }


async def test_update_undo_clears_a_due_date_that_was_unset():
    page = {**PAGE, "properties": {**PAGE["properties"], "Due": {"date": None}}}
    tool, t = make(NotionUpdateTask, resp(200, page), resp(200, {}), resp(200, {}))
    args = {"task_id": "p1", "due_date": "2026-12-25"}
    result = await tool.execute(args, CTX)
    await tool.undo(entry("notion.update_task", args, result))
    assert t.requests[2].json == {"properties": {"Due": {"date": None}}}


async def test_update_title_prior_is_joined_plain_text():
    tool, _ = make(NotionUpdateTask, resp(200, PAGE), resp(200, {}))
    result = await tool.execute({"task_id": "p1", "title": "New"}, CTX)
    assert result.data["prior"] == {"title": "Old title"}


async def test_update_refuses_page_from_another_data_source():
    other = {**PAGE, "parent": {"type": "data_source_id", "data_source_id": "elsewhere"}}
    tool, t = make(NotionUpdateTask, resp(200, other))
    result = await tool.execute({"task_id": "p1", "title": "x"}, CTX)
    assert result.error_type == ErrorType.NOT_FOUND and len(t.requests) == 1


@pytest.mark.parametrize("status", [401, 403, 404, 409, 429, 500])
async def test_update_http_errors_on_read_stop_before_patch(status):
    tool, t = make(NotionUpdateTask, resp(status))
    result = await tool.execute({"task_id": "p1", "title": "x"}, CTX)
    assert not result.success and len(t.requests) == 1


async def test_update_timeout_on_patch_is_unknown_outcome_not_retried():
    tool, _ = make(NotionUpdateTask, resp(200, PAGE), timeout())
    result = await tool.execute({"task_id": "p1", "title": "x"}, CTX)
    assert result.error_type == ErrorType.TOOL_TIMEOUT and not tool.idempotent


async def test_query_filters_cap_and_mapping():
    results = [
        {
            "id": f"p{i}",
            "properties": {
                "Task": {"title": [{"plain_text": f"t{i}"}]},
                "State": {"status": {"name": "Complete" if i else "Weird"}},
                "Due": {"date": None},
            },
        }
        for i in range(25)
    ]
    tool, t = make(NotionQueryTasks, resp(200, {"results": results, "has_more": True}))
    result = await tool.execute(
        {"status": "open", "due_before": "2026-12-31", "title_contains": "rent"}, CTX
    )
    (r,) = t.requests
    assert (r.method, r.url) == ("POST", "https://api.notion.com/v1/data_sources/ds-1/query")
    assert r.json == {
        "page_size": 20,
        "filter": {
            "and": [
                {"property": "State", "status": {"equals": "To do"}},
                {"property": "Due", "date": {"before": "2026-12-31"}},
                {"property": "Task", "title": {"contains": "rent"}},
            ]
        },
    }
    tasks = result.data["tasks"]
    assert len(tasks) == 20 and result.data["truncated"] is True
    assert tasks[0] == {"id": "p0", "title": "t0", "status": "Weird", "due_date": None}
    assert tasks[1]["status"] == "done"
    assert tool.kind == "read"


async def test_query_without_filters_sends_no_filter():
    tool, t = make(NotionQueryTasks, resp(200, {"results": []}))
    await tool.execute({}, CTX)
    assert t.requests[0].json == {"page_size": 20}


@pytest.mark.parametrize("status", [401, 403, 404, 409, 429, 500])
async def test_query_http_errors(status):
    tool, _ = make(NotionQueryTasks, resp(status))
    result = await tool.execute({}, CTX)
    assert not result.success and result.retryable == (status in (429, 500))


async def test_query_timeout_is_retryable_read():
    tool, _ = make(NotionQueryTasks, timeout())
    result = await tool.execute({}, CTX)
    assert (result.error_type, result.retryable) == (ErrorType.TOOL_TIMEOUT, True)


async def test_notion_version_header_comes_from_config():
    cfg = NotionConfig(data_source_id="ds", api_version="2026-03-11")
    t = FakeTransport(resp(200, {"id": "p"}))
    await NotionCreateTask(t, DictStore({"notion_token": TOKEN}), cfg).execute({"title": "x"}, CTX)
    assert t.requests[0].headers["Notion-Version"] == "2026-03-11"
    assert NotionConfig(data_source_id="ds").api_version == "2025-09-03"
    with pytest.raises(ValueError):
        NotionConfig(data_source_id="ds", api_version="latest")
