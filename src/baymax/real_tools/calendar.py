"""Google Calendar tool adapters (events.insert / patch / delete / list).

Facts relied on (verify against Google Calendar API v3 docs, not checked offline):
- a client-chosen event `id` must use base32hex characters (a-v, 0-9), length 5-1024;
  inserting an existing id returns 409, which is what makes insert deduplicable;
- an id of a deleted event stays reserved, so 409 can also mean "cancelled event";
- DELETE of an already-deleted event returns 410 Gone.
"""

from __future__ import annotations

import base64
import hashlib
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from baymax.core.adapters.protocol import ToolContext
from baymax.core.contracts import ActionLogEntry, ErrorType, ToolCallResult
from baymax.real_tools.base import (
    GoogleClient,
    RealToolAdapter,
    ToolFailure,
    argument_failure,
    path_segment,
    request_idempotency_key,
)
from baymax.real_tools.config import CalendarConfig
from baymax.real_tools.credentials import AccessTokenProvider
from baymax.real_tools.transport import HttpTransport

CALENDAR_BASE = "https://www.googleapis.com/calendar/v3"
PROVIDER = "google calendar"
MAX_LIST_RESULTS = 20
MAX_WINDOW = timedelta(days=31)
_NO_NOTIFY = {"sendUpdates": "none"}


def calendar_event_id(idempotency_key: str) -> str:
    """Event id from the idempotency key: base32hex, lowercase, 32 chars (allowed: 5-1024)."""
    digest = hashlib.sha256(idempotency_key.encode()).digest()
    return base64.b32hexencode(digest).decode().lower().rstrip("=")[:32]


def _check_zone(name: str) -> None:
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        raise argument_failure("time_zone is not a known IANA zone") from None


def _parse(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise argument_failure("not an RFC 3339 date-time") from None
    if parsed.tzinfo is None:
        raise argument_failure("date-time needs a UTC offset")
    return parsed


class _CalendarAdapter(RealToolAdapter):
    def __init__(
        self,
        name: str,
        transport: HttpTransport,
        auth: AccessTokenProvider,
        config: CalendarConfig,
        *,
        timeout_s: float = 10.0,
        idempotent: bool = False,
    ) -> None:
        super().__init__(name, timeout_s=timeout_s, idempotent=idempotent)
        self._google = GoogleClient(transport, auth)
        self._calendar = path_segment(config.calendar_id)

    @property
    def _events_url(self) -> str:
        return f"{CALENDAR_BASE}/calendars/{self._calendar}/events"

    def _event_url(self, event_id: str) -> str:
        return f"{self._events_url}/{path_segment(event_id)}"


class CalendarCreateEvent(_CalendarAdapter):
    """`calendar.create_event`: insert with a client-chosen id, so a retry deduplicates."""

    def __init__(
        self,
        transport: HttpTransport,
        auth: AccessTokenProvider,
        config: CalendarConfig,
        *,
        timeout_s: float = 15.0,
    ) -> None:
        super().__init__(
            "calendar.create_event", transport, auth, config, timeout_s=timeout_s, idempotent=True
        )

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        start = _parse(args["start"])
        zone = args["time_zone"]
        _check_zone(zone)
        end = start + timedelta(minutes=args["duration_minutes"])
        event_id = calendar_event_id(request_idempotency_key(ctx, self.name, args))
        body = {
            "id": event_id,
            "summary": args["title"],
            "start": {"dateTime": args["start"], "timeZone": zone},
            "end": {"dateTime": end.isoformat(), "timeZone": zone},
        }
        resp = await self._google.call("POST", self._events_url, query=_NO_NOTIFY, body=body)
        if resp.status == 409:
            # Same id already exists: our own earlier insert, unless that event was deleted.
            existing = await self._google.call("GET", self._event_url(event_id))
            if existing.status == 200 and _status_of(existing.json) != "cancelled":
                return self._ok({"event_id": event_id, "deduplicated": True}, event_id)
            raise ToolFailure("event id already used by a deleted event", ErrorType.CONFLICT)
        self._google.check(PROVIDER, resp, ok=(200, 201))
        return self._ok({"event_id": event_id}, event_id)

    async def _undo(self, entry: ActionLogEntry) -> None:
        event_id = entry.result.external_id
        if not event_id:
            raise ToolFailure("no event id to delete", ErrorType.ARGUMENT_TYPE_ERROR)
        resp = await self._google.call("DELETE", self._event_url(event_id), query=_NO_NOTIFY)
        # 404/410: already gone, which is the state undo wants.
        self._google.check(PROVIDER, resp, ok=(200, 204, 404, 410))


class CalendarUpdateEvent(_CalendarAdapter):
    """`calendar.update_event`: GET prior state, then PATCH only the given fields."""

    def __init__(
        self,
        transport: HttpTransport,
        auth: AccessTokenProvider,
        config: CalendarConfig,
        *,
        timeout_s: float = 20.0,
    ) -> None:
        super().__init__("calendar.update_event", transport, auth, config, timeout_s=timeout_s)

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        event_id: str = args["event_id"]
        if not any(k in args for k in ("title", "start", "time_zone", "duration_minutes")):
            raise argument_failure("no fields to update")
        if "time_zone" in args:
            _check_zone(args["time_zone"])
        url = self._event_url(event_id)
        got = await self._google.call("GET", url)
        self._google.check(PROVIDER, got)
        prior = got.json if isinstance(got.json, dict) else {}

        patch: dict[str, Any] = {}
        before: dict[str, Any] = {}
        if "title" in args:
            patch["summary"] = args["title"]
            before["summary"] = prior.get("summary")
        if "start" in args or "duration_minutes" in args:
            patch["start"], patch["end"] = self._new_times(args, prior)
            before["start"], before["end"] = prior.get("start"), prior.get("end")
        resp = await self._google.call("PATCH", url, query=_NO_NOTIFY, body=patch)
        self._google.check(PROVIDER, resp)
        return self._ok({"event_id": event_id, "prior": before}, event_id)

    @staticmethod
    def _new_times(args: dict[str, Any], prior: dict[str, Any]) -> tuple[dict, dict]:
        old_start = prior.get("start") or {}
        old_end = prior.get("end") or {}
        zone = args.get("time_zone") or old_start.get("timeZone") or old_end.get("timeZone")
        if "start" in args:
            start = _parse(args["start"])
            start_text = args["start"]
        else:
            if "dateTime" not in old_start:
                raise argument_failure("event is all-day; give start and time_zone")
            start = _parse(old_start["dateTime"])
            start_text = old_start["dateTime"]
        if "duration_minutes" in args:
            minutes = args["duration_minutes"]
        elif "dateTime" in old_start and "dateTime" in old_end:
            minutes = int(
                (_parse(old_end["dateTime"]) - _parse(old_start["dateTime"])).total_seconds() // 60
            )
        else:
            raise argument_failure("event is all-day; give duration_minutes")
        end = start + timedelta(minutes=minutes)
        new_start: dict[str, Any] = {"dateTime": start_text}
        new_end: dict[str, Any] = {"dateTime": end.isoformat()}
        if zone:
            new_start["timeZone"] = zone
            new_end["timeZone"] = zone
        return new_start, new_end

    async def _undo(self, entry: ActionLogEntry) -> None:
        event_id = entry.result.external_id
        prior = entry.result.data.get("prior")
        if not event_id or not isinstance(prior, dict):
            raise ToolFailure("no prior state to restore", ErrorType.ARGUMENT_TYPE_ERROR)
        if not prior:
            return
        resp = await self._google.call(
            "PATCH", self._event_url(event_id), query=_NO_NOTIFY, body=prior
        )
        self._google.check(PROVIDER, resp)


class CalendarListEvents(_CalendarAdapter):
    """`calendar.list_events`: read, capped at 20 results and a 31-day window."""

    def __init__(
        self,
        transport: HttpTransport,
        auth: AccessTokenProvider,
        config: CalendarConfig,
        *,
        timeout_s: float = 10.0,
    ) -> None:
        super().__init__("calendar.list_events", transport, auth, config, timeout_s=timeout_s)

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        time_min, time_max = _parse(args["time_min"]), _parse(args["time_max"])
        if time_max <= time_min:
            raise argument_failure("time_max must be after time_min")
        if time_max - time_min > MAX_WINDOW:
            raise argument_failure("window is longer than 31 days")
        query: list[tuple[str, str]] = [
            ("timeMin", args["time_min"]),
            ("timeMax", args["time_max"]),
            ("singleEvents", "true"),
            ("orderBy", "startTime"),
            ("maxResults", str(MAX_LIST_RESULTS)),
        ]
        if args.get("query"):
            query.append(("q", args["query"]))
        resp = await self._google.call("GET", self._events_url, query=query)
        self._google.check(PROVIDER, resp)
        body = resp.json if isinstance(resp.json, dict) else {}
        items = [i for i in body.get("items", []) if isinstance(i, dict)]
        events = [
            {
                "id": item.get("id"),
                "title": item.get("summary", ""),
                "start": _when(item.get("start")),
                "end": _when(item.get("end")),
            }
            for item in items[:MAX_LIST_RESULTS]
        ]
        truncated = bool(body.get("nextPageToken")) or len(items) > MAX_LIST_RESULTS
        return self._ok({"events": events, "truncated": truncated})


def _when(value: Any) -> str | None:
    if isinstance(value, dict):
        return value.get("dateTime") or value.get("date")
    return None


def _status_of(body: Any) -> str | None:
    return body.get("status") if isinstance(body, dict) else None
