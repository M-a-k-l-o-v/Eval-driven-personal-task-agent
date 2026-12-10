"""Gmail tool adapters: drafts and contact lookup. Sending is implemented but disabled.

Facts relied on (verify against Gmail API / People API docs, not checked offline):
- `POST users/me/drafts` takes `{"message": {"raw": <base64url RFC 2822>, "threadId": ...}}`
  and returns the draft `id`; `DELETE users/me/drafts/{id}` returns 204;
- `GET users/me/threads/{id}?format=metadata&metadataHeaders=...` returns `messages[]`
  each with `payload.headers[]`, and is allowed under the `gmail.metadata` scope (headers
  only, never bodies; owner decision 5). The model gives a thread id, so the original
  message is the last message of that thread, read with `format=metadata` and
  `metadataHeaders=Message-ID,Subject,References` (one repeated query parameter each);
- Gmail threads a reply only if `threadId` is set, `In-Reply-To`/`References` match and the
  subject matches;
- `GET people:searchContacts` needs a warm-up request with an empty query before the first
  real search, and the `contacts.readonly` scope; its `pageSize` maximum is 30.

Bodies, subjects and addresses are never put into error strings.
"""

from __future__ import annotations

import base64
from email.message import EmailMessage
from typing import Any

from baymax.core.adapters.protocol import ToolContext
from baymax.core.contracts import ActionLogEntry, ErrorType, ToolCallResult
from baymax.real_tools.base import (
    GoogleClient,
    RealToolAdapter,
    ToolFailure,
    argument_failure,
    path_segment,
)
from baymax.real_tools.config import EMAIL_RE, GmailConfig
from baymax.real_tools.credentials import AccessTokenProvider
from baymax.real_tools.transport import HttpTransport

GMAIL_BASE = "https://gmail.googleapis.com/gmail/v1/users/me"
PEOPLE_BASE = "https://people.googleapis.com/v1"
PROVIDER = "gmail"
PEOPLE_PROVIDER = "google people"
# Owner decision 4: up to 10 candidates with name + email; the rest of what the provider
# returned is listed by name only (`more_names`). People API searchContacts allows
# pageSize up to 30, so request 30.
MAX_CANDIDATES = 10
CONTACT_PAGE_SIZE = 30


def _header(headers: Any, name: str) -> str | None:
    wanted = name.lower()
    for item in headers or []:
        if isinstance(item, dict) and str(item.get("name", "")).lower() == wanted:
            value = item.get("value")
            return value if isinstance(value, str) else None
    return None


class GmailCreateDraft(RealToolAdapter):
    def __init__(
        self,
        transport: HttpTransport,
        auth: AccessTokenProvider,
        config: GmailConfig,
        *,
        timeout_s: float = 20.0,
    ) -> None:
        super().__init__("gmail.create_draft", timeout_s=timeout_s, idempotent=False)
        self._google = GoogleClient(transport, auth)
        self._config = config

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        recipient: str = args["recipient"]
        if not EMAIL_RE.match(recipient):
            raise argument_failure("recipient is not a valid email address")
        subject: str | None = args.get("subject")
        thread_id: str | None = args.get("thread_id")
        reply_headers: dict[str, str] = {}
        if thread_id:
            original_id, original_refs, original_subject = await self._original(thread_id)
            reply_headers["In-Reply-To"] = original_id
            reply_headers["References"] = f"{original_refs} {original_id}".strip()
            if subject is None and original_subject:
                subject = (
                    original_subject
                    if original_subject.lower().startswith("re:")
                    else f"Re: {original_subject}"
                )
        raw = self._build_raw(recipient, subject or "", args["body"], reply_headers)
        message: dict[str, Any] = {"raw": raw}
        if thread_id:
            message["threadId"] = thread_id
        resp = await self._google.call("POST", f"{GMAIL_BASE}/drafts", body={"message": message})
        self._google.check(PROVIDER, resp, ok=(200, 201))
        draft_id = resp.json.get("id") if isinstance(resp.json, dict) else None
        if not isinstance(draft_id, str):
            raise ToolFailure("gmail returned no draft id", ErrorType.TOOL_EXECUTION_ERROR)
        return self._ok({"draft_id": draft_id}, draft_id)

    async def _original(self, thread_id: str) -> tuple[str, str, str | None]:
        """(Message-ID, References, Subject) of the last message in the thread."""
        # Headers only (gmail.metadata scope): never the message body.
        query = [
            ("format", "metadata"),
            ("metadataHeaders", "Message-ID"),
            ("metadataHeaders", "Subject"),
            ("metadataHeaders", "References"),
        ]
        resp = await self._google.call(
            "GET", f"{GMAIL_BASE}/threads/{path_segment(thread_id)}", query=query
        )
        self._google.check(PROVIDER, resp)
        messages = resp.json.get("messages") if isinstance(resp.json, dict) else None
        if not isinstance(messages, list) or not messages or not isinstance(messages[-1], dict):
            raise ToolFailure("thread has no messages", ErrorType.NOT_FOUND)
        headers = (messages[-1].get("payload") or {}).get("headers")
        message_id = _header(headers, "Message-ID")
        if not message_id:
            raise ToolFailure("original message has no Message-ID", ErrorType.TOOL_EXECUTION_ERROR)
        return message_id, _header(headers, "References") or "", _header(headers, "Subject")

    def _build_raw(self, recipient: str, subject: str, body: str, extra: dict[str, str]) -> str:
        msg = EmailMessage()
        try:
            msg["To"] = recipient
            msg["From"] = self._config.sender
            msg["Subject"] = subject
            for name, value in extra.items():
                msg[name] = value
        except ValueError:  # header injection attempt (CR/LF); value is not echoed
            raise argument_failure("a header value contains a line break") from None
        msg.set_content(body)
        return base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")

    async def _undo(self, entry: ActionLogEntry) -> None:
        draft_id = entry.result.external_id
        if not draft_id:
            raise ToolFailure("no draft id to delete", ErrorType.ARGUMENT_TYPE_ERROR)
        resp = await self._google.call("DELETE", f"{GMAIL_BASE}/drafts/{path_segment(draft_id)}")
        # 404: the draft is already gone, which is the state undo wants.
        self._google.check(PROVIDER, resp, ok=(200, 204, 404))


class GmailDeleteDraft(RealToolAdapter):
    """`gmail.delete_draft`: permanent delete (no trash), so not reversible; always gated."""

    confirmation_reason = (
        "Deleting a Gmail draft is permanent through the API, so the draft can't be recovered."
    )

    def __init__(
        self,
        transport: HttpTransport,
        auth: AccessTokenProvider,
        config: GmailConfig,
        *,
        timeout_s: float = 15.0,
    ) -> None:
        super().__init__("gmail.delete_draft", timeout_s=timeout_s, idempotent=False)
        self._google = GoogleClient(transport, auth)

    def summarize(self, args: dict[str, Any]) -> str:
        return f"Delete email draft {args.get('draft_id', '?')} permanently"

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        draft_id: str = args["draft_id"]
        resp = await self._google.call("DELETE", f"{GMAIL_BASE}/drafts/{path_segment(draft_id)}")
        self._google.check(PROVIDER, resp, ok=(200, 204))
        return self._ok({"draft_id": draft_id}, draft_id)


class GmailFindContact(RealToolAdapter):
    def __init__(
        self,
        transport: HttpTransport,
        auth: AccessTokenProvider,
        config: GmailConfig,
        *,
        timeout_s: float = 15.0,
    ) -> None:
        super().__init__("gmail.find_contact", timeout_s=timeout_s)
        self._google = GoogleClient(transport, auth)
        self._warmed_up = False

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        url = f"{PEOPLE_BASE}/people:searchContacts"
        if not self._warmed_up:
            warm = await self._google.call("GET", url, query=[("query", ""), ("readMask", "names")])
            self._google.check(PEOPLE_PROVIDER, warm)
            self._warmed_up = True
        query = [
            ("query", args["name"]),
            ("readMask", "names,emailAddresses"),
            ("pageSize", str(CONTACT_PAGE_SIZE)),
        ]
        resp = await self._google.call("GET", url, query=query)
        self._google.check(PEOPLE_PROVIDER, resp)
        results = resp.json.get("results") if isinstance(resp.json, dict) else None
        entries: list[dict[str, str]] = []  # one per distinct email address
        seen: set[str] = set()
        for result in results or []:
            person = result.get("person") if isinstance(result, dict) else None
            if not isinstance(person, dict):
                continue
            names = person.get("names") or []
            name = names[0].get("displayName", "") if names and isinstance(names[0], dict) else ""
            for address in person.get("emailAddresses") or []:
                email = address.get("value") if isinstance(address, dict) else None
                if isinstance(email, str) and email.lower() not in seen:
                    seen.add(email.lower())
                    entries.append({"name": name, "email": email})
        more_names: list[str] = []
        for item in entries[MAX_CANDIDATES:]:
            if item["name"] and item["name"] not in more_names:
                more_names.append(item["name"])
        return self._ok(
            {
                "candidates": entries[:MAX_CANDIDATES],
                # Names only, no addresses: enough to ask the user which one they meant.
                "more_names": more_names,
                "total": len(entries),
            }
        )


class GmailSendEmail(RealToolAdapter):
    """`gmail.send_email`: implemented as a class, DISABLED (D2: drafts only).

    `execute` returns a not-enabled error without touching the transport. Enabling it needs
    a registry change (`enabled=True`) plus a real send body and the confirmation gate.
    """

    def __init__(
        self,
        transport: HttpTransport,
        auth: AccessTokenProvider,
        config: GmailConfig,
        *,
        timeout_s: float = 20.0,
    ) -> None:
        super().__init__("gmail.send_email", timeout_s=timeout_s, idempotent=False)
        self._transport = transport
        self._auth = auth
        self._config = config

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        # Unreachable while the registry has enabled=False; fail closed if that changes
        # before a send body exists.
        raise ToolFailure("gmail.send_email is not implemented", ErrorType.PLAN_VALIDATION_ERROR)
