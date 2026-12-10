from __future__ import annotations

import base64
from datetime import datetime, timezone
from email import message_from_bytes, policy

import pytest

from baymax.core.adapters.protocol import ToolContext
from baymax.core.contracts import ActionLogEntry, ErrorType, ToolCallResult, ToolCallStep
from baymax.real_tools.config import GmailConfig
from baymax.real_tools.gmail import (
    GmailCreateDraft,
    GmailDeleteDraft,
    GmailFindContact,
    GmailSendEmail,
)

from .fakes import SECRET_TOKEN, FakeAuth, FakeTransport, resp, timeout

CTX = ToolContext(trace_id="t")
CONFIG = GmailConfig(sender="me@example.com")
AUTH_HEADERS = {"Authorization": f"Bearer {SECRET_TOKEN}", "Accept": "application/json"}
BODY = "Hello Sam, SECRET-BODY-TEXT"
ARGS = {"recipient": "sam@example.com", "body": BODY, "subject": "Lunch"}
GMAIL = "https://gmail.googleapis.com/gmail/v1/users/me"


def make(cls, *queued):
    t = FakeTransport(*queued)
    return cls(t, FakeAuth(), CONFIG), t


def decode(raw: str):
    return message_from_bytes(base64.urlsafe_b64decode(raw), policy=policy.default)


def entry(result: ToolCallResult) -> ActionLogEntry:
    now = datetime.now(timezone.utc)
    return ActionLogEntry(
        step=ToolCallStep(tool="gmail.create_draft", arguments=ARGS),
        result=result,
        started_at=now,
        completed_at=now,
    )


async def test_create_draft_request_and_message():
    tool, t = make(GmailCreateDraft, resp(200, {"id": "r-1", "message": {"id": "m"}}))
    result = await tool.execute(dict(ARGS), CTX)
    assert result.success and result.external_id == "r-1" and result.data == {"draft_id": "r-1"}
    (r,) = t.requests
    assert (r.method, r.url) == ("POST", f"{GMAIL}/drafts")
    assert r.headers == {**AUTH_HEADERS, "Content-Type": "application/json"}
    assert set(r.json) == {"message"} and set(r.json["message"]) == {"raw"}
    msg = decode(r.json["message"]["raw"])
    assert (msg["To"], msg["From"], msg["Subject"]) == (
        "sam@example.com",
        "me@example.com",
        "Lunch",
    )
    assert msg.get_content().strip() == BODY
    assert "=" not in r.json["message"]["raw"].rstrip("=")  # urlsafe alphabet only
    assert (tool.kind, tool.reversible, tool.idempotent) == ("write", True, False)


async def test_create_draft_reply_threads_with_original_message_id():
    thread = {
        "messages": [
            {"payload": {"headers": [{"name": "Message-ID", "value": "<old@x>"}]}},
            {
                "payload": {
                    "headers": [
                        {"name": "Message-Id", "value": "<last@x>"},
                        {"name": "References", "value": "<old@x>"},
                        {"name": "Subject", "value": "Plans"},
                    ]
                }
            },
        ]
    }
    tool, t = make(GmailCreateDraft, resp(200, thread), resp(200, {"id": "d"}))
    args = {"recipient": "sam@example.com", "body": BODY, "thread_id": "th/1"}
    result = await tool.execute(args, CTX)
    assert result.success
    get, post = t.requests
    assert (get.method, get.url) == (
        "GET",
        f"{GMAIL}/threads/th%2F1?format=metadata&metadataHeaders=Message-ID"
        "&metadataHeaders=Subject&metadataHeaders=References",
    )
    assert post.json["message"]["threadId"] == "th/1"
    msg = decode(post.json["message"]["raw"])
    assert msg["In-Reply-To"] == "<last@x>"
    assert msg["References"] == "<old@x> <last@x>"
    assert msg["Subject"] == "Re: Plans"
    assert "format=full" not in get.url and "format=raw" not in get.url  # never the body


async def test_reply_without_message_id_fails_before_creating():
    thread = {"messages": [{"payload": {"headers": []}}]}
    tool, t = make(GmailCreateDraft, resp(200, thread))
    result = await tool.execute({**ARGS, "thread_id": "th"}, CTX)
    assert result.error_type == ErrorType.TOOL_EXECUTION_ERROR and len(t.requests) == 1


async def test_thread_not_found():
    tool, _ = make(GmailCreateDraft, resp(404))
    result = await tool.execute({**ARGS, "thread_id": "th"}, CTX)
    assert result.error_type == ErrorType.NOT_FOUND


@pytest.mark.parametrize("bad", ["not-an-email", "a@b", "a b@c.com", "x@y.com\nBcc: z@z.com", ""])
async def test_recipient_must_be_valid_email(bad):
    tool, t = make(GmailCreateDraft)
    result = await tool.execute({**ARGS, "recipient": bad}, CTX)
    assert result.error_type == ErrorType.ARGUMENT_TYPE_ERROR and t.requests == []


async def test_subject_with_line_break_rejected_without_echo():
    tool, t = make(GmailCreateDraft)
    result = await tool.execute({**ARGS, "subject": "hi\nBcc: evil@x.com"}, CTX)
    assert result.error_type == ErrorType.ARGUMENT_TYPE_ERROR
    assert "evil" not in repr(result) and t.requests == []


@pytest.mark.parametrize(
    ("response", "etype", "retryable", "retry_after"),
    [
        (resp(401), ErrorType.AUTH_ERROR, False, None),
        (resp(403, {"error": {"status": "PERMISSION_DENIED"}}), ErrorType.AUTH_ERROR, False, None),
        (resp(404), ErrorType.NOT_FOUND, False, None),
        (resp(409), ErrorType.CONFLICT, False, None),
        (resp(429, None, retry_after="9"), ErrorType.RATE_LIMITED, True, 9.0),
        (resp(500), ErrorType.TOOL_EXECUTION_ERROR, True, None),
    ],
)
async def test_create_draft_http_errors_hide_content(response, etype, retryable, retry_after):
    tool, _ = make(GmailCreateDraft, response)
    result = await tool.execute(dict(ARGS), CTX)
    assert (result.error_type, result.retryable, result.retry_after_s) == (
        etype,
        retryable,
        retry_after,
    )
    text = repr(result)
    assert "SECRET-BODY-TEXT" not in text and SECRET_TOKEN not in text and "sam@" not in text


async def test_create_draft_timeout_not_retried_by_dispatcher():
    tool, _ = make(GmailCreateDraft, timeout())
    result = await tool.execute(dict(ARGS), CTX)
    assert result.error_type == ErrorType.TOOL_TIMEOUT and not tool.idempotent


async def test_undo_deletes_draft_and_missing_is_done():
    tool, t = make(GmailCreateDraft, resp(204), resp(404), resp(500))
    done = entry(ToolCallResult(success=True, tool="x", external_id="r-1"))
    assert (await tool.undo(done)).success
    assert (t.requests[0].method, t.requests[0].url) == ("DELETE", f"{GMAIL}/drafts/r-1")
    assert (await tool.undo(done)).success
    failed = await tool.undo(done)
    assert not failed.success and failed.error == "gmail returned HTTP 500"


# ---- find_contact -----------------------------------------------------

PEOPLE = "https://people.googleapis.com/v1/people:searchContacts"


def _person(name: str, *emails: str) -> dict:
    return {
        "person": {
            "names": [{"displayName": name}],
            "emailAddresses": [{"value": e} for e in emails],
        }
    }


async def test_find_contact_warmup_then_search_and_page_size_30():
    people = [_person(f"Sam {i}", f"s{i}@x.com") for i in range(4)]
    people.append(_person("Dup", "S0@x.com", "a@y.com", "b@y.com"))
    tool, t = make(
        GmailFindContact, resp(200, {}), resp(200, {"results": people}), resp(200, {"results": []})
    )
    result = await tool.execute({"name": "Sam"}, CTX)
    warm, search = t.requests
    assert warm.url == f"{PEOPLE}?query=&readMask=names"
    assert search.url == f"{PEOPLE}?query=Sam&readMask=names%2CemailAddresses&pageSize=30"
    assert all(r.method == "GET" and r.headers == AUTH_HEADERS for r in t.requests)
    emails = [c["email"] for c in result.data["candidates"]]
    assert emails == ["s0@x.com", "s1@x.com", "s2@x.com", "s3@x.com", "a@y.com", "b@y.com"]
    assert result.data["more_names"] == [] and result.data["total"] == 6
    second = await tool.execute({"name": "Nobody"}, CTX)
    assert len(t.requests) == 3  # warm-up only once per tool adapter instance
    assert second.data == {"candidates": [], "more_names": [], "total": 0}
    assert tool.kind == "read"


async def test_find_contact_caps_at_10_and_lists_the_rest_by_name_only():
    people = [_person(f"Sam {i}", f"s{i}@x.com") for i in range(13)]
    people.append(_person("Sam 12", "other12@x.com"))  # same name twice: listed once
    people.append(_person("", "nameless@x.com"))  # no name: counted, not listed
    tool, _ = make(GmailFindContact, resp(200, {}), resp(200, {"results": people}))
    result = await tool.execute({"name": "Sam"}, CTX)
    candidates = result.data["candidates"]
    assert len(candidates) == 10
    assert candidates[0] == {"name": "Sam 0", "email": "s0@x.com"}
    assert result.data["more_names"] == ["Sam 10", "Sam 11", "Sam 12"]
    assert result.data["total"] == 15
    assert "s10@x.com" not in repr(result.data["more_names"])  # names only, no detail


@pytest.mark.parametrize("status", [401, 403, 404, 429, 500])
async def test_find_contact_http_errors(status):
    tool, _ = make(GmailFindContact, resp(status))
    result = await tool.execute({"name": "Sam"}, CTX)
    assert not result.success and result.retryable == (status in (429, 500))


async def test_find_contact_timeout_is_retryable_read():
    tool, _ = make(GmailFindContact, timeout())
    result = await tool.execute({"name": "Sam"}, CTX)
    assert (result.error_type, result.retryable) == (ErrorType.TOOL_TIMEOUT, True)


# ---- send_email (disabled) --------------------------------------------


async def test_send_email_is_disabled_and_never_touches_transport():
    tool, t = make(GmailSendEmail)
    result = await tool.execute({"recipient": "sam@example.com", "body": BODY}, CTX)
    assert not result.success and result.error_type == ErrorType.PLAN_VALIDATION_ERROR
    assert result.error == "gmail.send_email is not enabled"
    assert t.requests == [] and tool.enabled is False
    assert (tool.kind, tool.reversible, tool.requires_verification) == ("write", False, True)
    assert "SECRET-BODY-TEXT" not in repr(result)


# ---- delete_draft (owner decision 9) --------------------------------------


async def test_delete_draft_request_flags_and_errors():
    tool, t = make(GmailDeleteDraft, resp(204), resp(404))
    assert (tool.kind, tool.reversible, tool.requires_verification, tool.deletes) == (
        "write",
        False,
        True,
        True,
    )
    result = await tool.execute({"draft_id": "r/1"}, CTX)
    assert result.success and result.external_id == "r/1" and result.data == {"draft_id": "r/1"}
    assert (t.requests[0].method, t.requests[0].url) == ("DELETE", f"{GMAIL}/drafts/r%2F1")
    missing = await tool.execute({"draft_id": "gone"}, CTX)
    assert missing.error_type == ErrorType.NOT_FOUND
    assert tool.summarize({"draft_id": "r-1"}) == "Delete email draft r-1 permanently"
