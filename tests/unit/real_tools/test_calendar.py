from __future__ import annotations

import re
from datetime import datetime, timezone

import pytest

from baymax.core.adapters.protocol import ToolContext
from baymax.core.contracts import ActionLogEntry, ErrorType, ToolCallResult, ToolCallStep
from baymax.real_tools.calendar import (
    CalendarCreateEvent,
    CalendarDeleteEvent,
    CalendarListEvents,
    CalendarUpdateEvent,
    calendar_event_id,
)
from baymax.real_tools.config import CalendarConfig

from .fakes import SECRET_TOKEN, FakeAuth, FakeTransport, resp, timeout

CTX = ToolContext(trace_id="trace-1")
CONFIG = CalendarConfig(calendar_id="me@example.com")
EVENTS = "https://www.googleapis.com/calendar/v3/calendars/me%40example.com/events"
AUTH_HEADERS = {"Authorization": f"Bearer {SECRET_TOKEN}", "Accept": "application/json"}
CREATE_ARGS = {
    "title": "Dentist",
    "start": "2026-12-14T15:00:00+00:00",
    "time_zone": "Europe/London",
    "duration_minutes": 45,
}


def make(cls, *queued):
    t = FakeTransport(*queued)
    auth = FakeAuth()
    return cls(t, auth, CONFIG), t, auth


def entry(tool: str, args: dict, result: ToolCallResult) -> ActionLogEntry:
    now = datetime.now(timezone.utc)
    return ActionLogEntry(
        step=ToolCallStep(tool=tool, arguments=args),
        result=result,
        started_at=now,
        completed_at=now,
    )


# ---- event id ----------------------------------------------------------


def test_event_id_is_base32hex_lowercase_and_deterministic():
    eid = calendar_event_id("key")
    assert re.fullmatch(r"[a-v0-9]{5,1024}", eid)
    assert eid == calendar_event_id("key") != calendar_event_id("other")


# ---- create ------------------------------------------------------------


async def test_create_request_exact_and_success():
    tool, t, _ = make(CalendarCreateEvent, resp(200, {"id": "ignored"}))
    result = await tool.execute(dict(CREATE_ARGS), CTX)
    eid = result.external_id
    assert result.success and eid and re.fullmatch(r"[a-v0-9]{32}", eid)
    assert result.data == {"event_id": eid}
    (r,) = t.requests
    assert (r.method, r.url) == ("POST", f"{EVENTS}?sendUpdates=none")
    assert r.headers == {**AUTH_HEADERS, "Content-Type": "application/json"}
    assert r.json == {
        "id": eid,
        "summary": "Dentist",
        "start": {"dateTime": "2026-12-14T15:00:00+00:00", "timeZone": "Europe/London"},
        "end": {"dateTime": "2026-12-14T15:45:00+00:00", "timeZone": "Europe/London"},
    }
    assert "attendees" not in r.json


async def test_create_flags():
    tool, _, _ = make(CalendarCreateEvent)
    assert (tool.kind, tool.reversible, tool.idempotent, tool.requires_verification) == (
        "write",
        True,
        True,
        False,
    )


async def test_retried_insert_reuses_the_same_event_id_and_409_is_success():
    tool, t, _ = make(
        CalendarCreateEvent,
        timeout(),
        resp(409, {"error": {"status": "ALREADY_EXISTS"}}),
        resp(200, {"status": "confirmed"}),
    )
    first = await tool.execute(dict(CREATE_ARGS), CTX)
    assert first.error_type == ErrorType.TOOL_TIMEOUT and first.retryable
    second = await tool.execute(dict(CREATE_ARGS), CTX)  # what the dispatcher retry does
    assert second.success and second.already_existed is True
    assert second.data == {"event_id": second.external_id}
    ids = {r.json["id"] for r in t.requests if r.method == "POST"}
    assert len(ids) == 1 and second.external_id in ids
    assert t.requests[-1].method == "GET" and t.requests[-1].url == f"{EVENTS}/{second.external_id}"


async def test_fresh_insert_does_not_claim_already_existed():
    tool, _, _ = make(CalendarCreateEvent, resp(200, {}))
    result = await tool.execute(dict(CREATE_ARGS), CTX)
    assert result.success and result.already_existed is False


@pytest.mark.parametrize(
    "readback", [resp(200, {"status": "cancelled"}), resp(404), resp(410)], ids=str
)
async def test_409_on_burned_id_reinserts_with_salted_id_as_normal_create(readback):
    tool, t, _ = make(CalendarCreateEvent, resp(409), readback, resp(200, {}))
    result = await tool.execute(dict(CREATE_ARGS), CTX)
    first_post, get, second_post = t.requests
    primary = first_post.json["id"]
    assert (get.method, get.url) == ("GET", f"{EVENTS}/{primary}")
    assert second_post.method == "POST" and second_post.json["id"] == f"{primary}r1"
    assert {k: v for k, v in second_post.json.items() if k != "id"} == {
        k: v for k, v in first_post.json.items() if k != "id"
    }
    assert re.fullmatch(r"[a-v0-9]{5,1024}", second_post.json["id"])
    assert result.success and result.already_existed is False
    assert result.external_id == f"{primary}r1" and result.data == {"event_id": f"{primary}r1"}


async def test_retry_after_a_salted_insert_finds_the_salted_event():
    tool, t, _ = make(
        CalendarCreateEvent,
        resp(409),
        resp(200, {"status": "cancelled"}),  # primary id burned
        resp(409),
        resp(200, {"status": "confirmed"}),  # r1 is live: made by the earlier identical call
    )
    result = await tool.execute(dict(CREATE_ARGS), CTX)
    primary = t.requests[0].json["id"]
    assert result.success and result.already_existed is True
    assert result.external_id == f"{primary}r1"
    assert [r.method for r in t.requests] == ["POST", "GET", "POST", "GET"]


async def test_all_salted_ids_burned_is_conflict():
    burned = [resp(409), resp(410)] * 4
    tool, t, _ = make(CalendarCreateEvent, *burned)
    result = await tool.execute(dict(CREATE_ARGS), CTX)
    assert not result.success and result.error_type == ErrorType.CONFLICT
    assert result.already_existed is False
    assert len([r for r in t.requests if r.method == "POST"]) == 4  # primary + r1..r3


async def test_409_with_failed_readback_never_claims_already_existed():
    tool, t, _ = make(CalendarCreateEvent, resp(409), resp(500))
    result = await tool.execute(dict(CREATE_ARGS), CTX)
    assert not result.success and result.already_existed is False
    assert result.error_type == ErrorType.TOOL_EXECUTION_ERROR
    assert len(t.requests) == 2  # no second insert after an unknown read-back


async def test_undo_of_already_existed_event_does_not_delete_it():
    tool, t, _ = make(CalendarCreateEvent)
    found = entry(
        "calendar.create_event",
        CREATE_ARGS,
        ToolCallResult(success=True, tool="x", external_id="abc", already_existed=True),
    )
    out = await tool.undo(found)
    assert not out.success and "not deleted" in (out.error or "")
    assert t.requests == []


async def test_event_id_does_not_depend_on_the_trace_id():
    """Owner decision 1: the key is (tool name, canonical arguments) only."""
    tool, t, _ = make(CalendarCreateEvent, resp(200, {}), resp(200, {}))
    await tool.execute(dict(CREATE_ARGS), ToolContext(trace_id="request-a"))
    reordered = dict(reversed(list(CREATE_ARGS.items())))
    await tool.execute(reordered, ToolContext(trace_id="request-b"))
    assert t.requests[0].json["id"] == t.requests[1].json["id"]


async def test_different_args_get_different_ids():
    tool, t, _ = make(CalendarCreateEvent, resp(200, {}), resp(200, {}))
    await tool.execute(dict(CREATE_ARGS), CTX)
    await tool.execute({**CREATE_ARGS, "title": "Other"}, CTX)
    assert t.requests[0].json["id"] != t.requests[1].json["id"]


@pytest.mark.parametrize(
    ("response", "etype", "retryable", "retry_after"),
    [
        (resp(401), ErrorType.AUTH_ERROR, False, None),
        (resp(403, {"error": {"status": "PERMISSION_DENIED"}}), ErrorType.AUTH_ERROR, False, None),
        (
            resp(403, {"error": {"errors": [{"reason": "rateLimitExceeded"}]}}),
            ErrorType.RATE_LIMITED,
            True,
            None,
        ),
        (resp(404), ErrorType.NOT_FOUND, False, None),
        (resp(429, None, retry_after="12"), ErrorType.RATE_LIMITED, True, 12.0),
        (resp(500), ErrorType.TOOL_EXECUTION_ERROR, True, None),
    ],
)
async def test_http_errors_map(response, etype, retryable, retry_after):
    tool, _, auth = make(CalendarCreateEvent, response)
    result = await tool.execute(dict(CREATE_ARGS), CTX)
    assert not result.success
    assert (result.error_type, result.retryable, result.retry_after_s) == (
        etype,
        retryable,
        retry_after,
    )
    assert SECRET_TOKEN not in repr(result)
    assert auth.invalidated == (1 if response.status == 401 else 0)


async def test_timeout_maps():
    tool, _, _ = make(CalendarCreateEvent, timeout())
    result = await tool.execute(dict(CREATE_ARGS), CTX)
    assert (result.error_type, result.retryable) == (ErrorType.TOOL_TIMEOUT, True)


async def test_create_bad_zone_and_bad_args_make_no_request():
    tool, t, _ = make(CalendarCreateEvent)
    bad_zone = await tool.execute({**CREATE_ARGS, "time_zone": "Mars/Base"}, CTX)
    no_offset = await tool.execute({**CREATE_ARGS, "start": "2026-12-14T15:00:00"}, CTX)
    assert bad_zone.error_type == no_offset.error_type == ErrorType.ARGUMENT_TYPE_ERROR
    assert t.requests == []


async def test_create_undo_deletes_and_treats_gone_as_done():
    tool, t, _ = make(CalendarCreateEvent, resp(204), resp(410))
    done = entry(
        "calendar.create_event",
        CREATE_ARGS,
        ToolCallResult(success=True, tool="x", external_id="abc"),
    )
    assert (await tool.undo(done)).success
    assert (t.requests[0].method, t.requests[0].url) == ("DELETE", f"{EVENTS}/abc?sendUpdates=none")
    assert (await tool.undo(done)).success  # 410: already deleted


async def test_create_undo_failure_reports_status_only():
    tool, _, _ = make(CalendarCreateEvent, resp(500))
    done = entry(
        "calendar.create_event",
        CREATE_ARGS,
        ToolCallResult(success=True, tool="x", external_id="abc"),
    )
    out = await tool.undo(done)
    assert not out.success and out.error == "google calendar returned HTTP 500"


# ---- update ------------------------------------------------------------

PRIOR_EVENT = {
    "id": "ev1",
    "summary": "Old title",
    "start": {"dateTime": "2026-12-14T10:00:00+00:00", "timeZone": "Europe/London"},
    "end": {"dateTime": "2026-12-14T11:30:00+00:00", "timeZone": "Europe/London"},
}


async def test_update_title_only_patches_only_title_and_records_prior():
    tool, t, _ = make(CalendarUpdateEvent, resp(200, PRIOR_EVENT), resp(200, {}))
    result = await tool.execute({"event_id": "ev1", "title": "New"}, CTX)
    assert result.success and result.external_id == "ev1"
    get, patch = t.requests
    assert (get.method, get.url, get.json) == ("GET", f"{EVENTS}/ev1", None)
    assert (patch.method, patch.url) == ("PATCH", f"{EVENTS}/ev1?sendUpdates=none")
    assert patch.json == {"summary": "New"}
    assert result.data["prior"] == {"summary": "Old title"}


async def test_update_start_keeps_prior_duration():
    tool, t, _ = make(CalendarUpdateEvent, resp(200, PRIOR_EVENT), resp(200, {}))
    result = await tool.execute(
        {"event_id": "ev1", "start": "2026-12-15T09:00:00+00:00", "time_zone": "Europe/London"}, CTX
    )
    assert t.requests[1].json == {
        "start": {"dateTime": "2026-12-15T09:00:00+00:00", "timeZone": "Europe/London"},
        "end": {"dateTime": "2026-12-15T10:30:00+00:00", "timeZone": "Europe/London"},
    }
    assert result.data["prior"] == {"start": PRIOR_EVENT["start"], "end": PRIOR_EVENT["end"]}


async def test_update_duration_only_extends_from_existing_start():
    tool, t, _ = make(CalendarUpdateEvent, resp(200, PRIOR_EVENT), resp(200, {}))
    await tool.execute({"event_id": "ev1", "duration_minutes": 30}, CTX)
    assert t.requests[1].json["end"] == {
        "dateTime": "2026-12-14T10:30:00+00:00",
        "timeZone": "Europe/London",
    }


async def test_update_undo_patches_prior_back():
    tool, t, _ = make(CalendarUpdateEvent, resp(200, PRIOR_EVENT), resp(200, {}), resp(200, {}))
    result = await tool.execute({"event_id": "ev1", "title": "New"}, CTX)
    out = await tool.undo(
        entry("calendar.update_event", {"event_id": "ev1", "title": "New"}, result)
    )
    assert out.success
    assert (t.requests[2].method, t.requests[2].json) == ("PATCH", {"summary": "Old title"})


async def test_update_missing_event_and_no_fields():
    tool, t, _ = make(CalendarUpdateEvent, resp(404))
    assert (
        await tool.execute({"event_id": "nope", "title": "x"}, CTX)
    ).error_type == ErrorType.NOT_FOUND
    assert len(t.requests) == 1  # no PATCH after a failed read
    empty = await tool.execute({"event_id": "ev1"}, CTX)
    assert empty.error_type == ErrorType.ARGUMENT_TYPE_ERROR


async def test_update_start_without_zone_uses_user_zone():
    tool, t, _ = make(CalendarUpdateEvent, resp(200, PRIOR_EVENT), resp(200, {}))
    ctx = ToolContext(trace_id="t", user_time_zone="America/New_York")
    result = await tool.execute({"event_id": "ev1", "start": "2026-12-15T09:00:00-05:00"}, ctx)
    assert result.success
    assert t.requests[1].json["start"] == {
        "dateTime": "2026-12-15T09:00:00-05:00",
        "timeZone": "America/New_York",
    }


async def test_update_start_with_no_zone_anywhere_is_rejected_before_any_request():
    tool, t, _ = make(CalendarUpdateEvent)
    result = await tool.execute({"event_id": "e", "start": "2026-12-15T09:00:00+00:00"}, CTX)
    assert result.error_type == ErrorType.ARGUMENT_TYPE_ERROR and t.requests == []


async def test_update_duration_only_needs_no_zone():
    tool, t, _ = make(CalendarUpdateEvent, resp(200, PRIOR_EVENT), resp(200, {}))
    result = await tool.execute({"event_id": "ev1", "duration_minutes": 15}, CTX)
    assert result.success
    assert t.requests[1].json["start"]["timeZone"] == "Europe/London"  # the event's own zone


# ---- time zone resolution (owner decision 3) --------------------------

NO_ZONE_ARGS = {k: v for k, v in CREATE_ARGS.items() if k != "time_zone"}


@pytest.mark.parametrize(
    ("args", "user_zone", "default_zone", "expected"),
    [
        (CREATE_ARGS, "Asia/Tokyo", "America/Chicago", "Europe/London"),  # explicit wins
        (NO_ZONE_ARGS, "Asia/Tokyo", "America/Chicago", "Asia/Tokyo"),  # then the user's
        (NO_ZONE_ARGS, None, "America/Chicago", "America/Chicago"),  # then config
    ],
)
async def test_create_time_zone_resolution_order(args, user_zone, default_zone, expected):
    t = FakeTransport(resp(200, {}))
    config = CalendarConfig(calendar_id="me@example.com", default_time_zone=default_zone)
    tool = CalendarCreateEvent(t, FakeAuth(), config)
    result = await tool.execute(dict(args), ToolContext(trace_id="t", user_time_zone=user_zone))
    assert result.success
    body = t.requests[0].json
    assert body["start"]["timeZone"] == body["end"]["timeZone"] == expected


async def test_create_with_no_zone_anywhere_is_argument_error():
    tool, t, _ = make(CalendarCreateEvent)
    result = await tool.execute(dict(NO_ZONE_ARGS), CTX)
    assert result.error_type == ErrorType.ARGUMENT_TYPE_ERROR and t.requests == []
    assert "time_zone" in (result.error or "")


@pytest.mark.parametrize("bad", ["Mars/Base", "BST", "UTC+1", "../etc/passwd", ""])
async def test_unknown_zone_from_args_or_context_is_argument_error(bad):
    tool, t, _ = make(CalendarCreateEvent)
    from_args = await tool.execute({**CREATE_ARGS, "time_zone": bad}, CTX)
    from_ctx = await tool.execute(
        dict(NO_ZONE_ARGS), ToolContext(trace_id="t", user_time_zone=bad or "Nowhere/Zone")
    )
    assert from_args.error_type == from_ctx.error_type == ErrorType.ARGUMENT_TYPE_ERROR
    assert t.requests == []
    if bad:
        assert bad not in (from_args.error or "")  # the value is never echoed


def test_config_rejects_unknown_default_zone():
    with pytest.raises(ValueError):
        CalendarConfig(default_time_zone="Mars/Base")
    assert CalendarConfig(default_time_zone="Europe/London").default_time_zone == "Europe/London"


async def test_update_409_and_timeout():
    tool, _, _ = make(CalendarUpdateEvent, resp(200, PRIOR_EVENT), resp(409))
    assert (
        await tool.execute({"event_id": "ev1", "title": "x"}, CTX)
    ).error_type == ErrorType.CONFLICT
    tool, _, _ = make(CalendarUpdateEvent, resp(200, PRIOR_EVENT), timeout())
    result = await tool.execute({"event_id": "ev1", "title": "x"}, CTX)
    assert result.error_type == ErrorType.TOOL_TIMEOUT
    assert not tool.idempotent  # a timed-out PATCH is never auto-retried


# ---- list --------------------------------------------------------------

LIST_ARGS = {"time_min": "2026-12-14T00:00:00+00:00", "time_max": "2026-12-21T00:00:00+00:00"}


async def test_list_url_and_mapping_and_cap():
    items = [
        {
            "id": f"e{i}",
            "summary": f"t{i}",
            "start": {"dateTime": "S"},
            "end": {"date": "2026-12-20"},
        }
        for i in range(25)
    ]
    tool, t, _ = make(CalendarListEvents, resp(200, {"items": items, "nextPageToken": "x"}))
    result = await tool.execute({**LIST_ARGS, "query": "den tist"}, CTX)
    (r,) = t.requests
    assert r.method == "GET" and r.json is None
    assert r.url == (
        f"{EVENTS}?timeMin=2026-12-14T00%3A00%3A00%2B00%3A00&timeMax=2026-12-21T00%3A00%3A00%2B00%3A00"
        "&singleEvents=true&orderBy=startTime&maxResults=20&q=den+tist"
    )
    assert len(result.data["events"]) == 20 and result.data["truncated"] is True
    assert result.data["events"][0] == {
        "id": "e0",
        "title": "t0",
        "start": "S",
        "end": "2026-12-20",
    }
    assert tool.kind == "read"


async def test_list_window_limits_make_no_request():
    tool, t, _ = make(CalendarListEvents)
    too_long = await tool.execute(
        {"time_min": "2026-12-01T00:00:00+00:00", "time_max": "2027-01-05T00:00:00+00:00"}, CTX
    )
    backwards = await tool.execute(
        {"time_min": LIST_ARGS["time_max"], "time_max": LIST_ARGS["time_min"]}, CTX
    )
    assert too_long.error_type == backwards.error_type == ErrorType.ARGUMENT_TYPE_ERROR
    assert t.requests == []
    ok_31 = make(CalendarListEvents, resp(200, {"items": []}))[0]
    exactly = await ok_31.execute(
        {"time_min": "2026-12-01T00:00:00+00:00", "time_max": "2027-01-01T00:00:00+00:00"}, CTX
    )
    assert exactly.success


@pytest.mark.parametrize("status", [401, 403, 404, 429, 500])
async def test_list_http_errors(status):
    tool, _, _ = make(CalendarListEvents, resp(status))
    result = await tool.execute(dict(LIST_ARGS), CTX)
    assert not result.success and result.error_type is not None
    assert result.retryable == (status in (429, 500))


async def test_list_timeout_retryable_read():
    tool, _, _ = make(CalendarListEvents, timeout())
    result = await tool.execute(dict(LIST_ARGS), CTX)
    assert (result.error_type, result.retryable) == (ErrorType.TOOL_TIMEOUT, True)


async def test_calendar_id_comes_from_config_not_args():
    tool, t, _ = make(CalendarListEvents, resp(200, {"items": []}))
    other = await tool.execute({**LIST_ARGS, "calendar_id": "evil@x.com"}, CTX)
    assert other.error_type == ErrorType.ARGUMENT_TYPE_ERROR and t.requests == []


# ---- delete (owner decision 9) -------------------------------------------


async def test_delete_event_flags_always_gated_and_not_reversible():
    tool, _, _ = make(CalendarDeleteEvent)
    assert (tool.kind, tool.reversible, tool.requires_verification, tool.deletes) == (
        "write",
        False,
        True,
        True,
    )
    assert not tool.idempotent
    assert tool.summarize({"event_id": "ev1"}) == "Delete calendar event ev1"


async def test_delete_event_request_and_result():
    tool, t, _ = make(CalendarDeleteEvent, resp(204))
    result = await tool.execute({"event_id": "ev/1"}, CTX)
    assert result.success and result.external_id == "ev/1"
    assert result.data == {"event_id": "ev/1"}
    (r,) = t.requests
    assert (r.method, r.url, r.json) == ("DELETE", f"{EVENTS}/ev%2F1?sendUpdates=none", None)


async def test_delete_event_gone_is_success_and_missing_is_not_found():
    tool, _, _ = make(CalendarDeleteEvent, resp(410), resp(404))
    gone = await tool.execute({"event_id": "ev1"}, CTX)
    assert gone.success and gone.data["already_deleted"] is True
    missing = await tool.execute({"event_id": "nope"}, CTX)
    assert missing.error_type == ErrorType.NOT_FOUND


async def test_delete_event_rejects_empty_id_without_request():
    tool, t, _ = make(CalendarDeleteEvent)
    result = await tool.execute({"event_id": ""}, CTX)
    assert result.error_type == ErrorType.ARGUMENT_TYPE_ERROR and t.requests == []
