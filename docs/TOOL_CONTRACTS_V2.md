# BAYMAX tool contracts v2 — fake to real (IMPLEMENTED)

Status: **Implemented** (PR #20, 10 Dec 2026). Decisions by Marv; reasoning in
[ADR 0013](decisions/0013-tool-contract-v2.md), [ADR 0014](decisions/0014-tool-execution-semantics.md)
and [ADR 0015](decisions/0015-tool-auth-and-privacy.md). Originally drafted 27 Nov 2026 against
main @ 69673a8. Sections 1-4 are kept as the gap analysis that led to the decisions; section 5
records what was decided. Where sections 1-4 and section 5 disagree, section 5 wins.

## 0. Principle: one contract, two implementations

Each tool has ONE contract: name, argument schema, result shape, error semantics,
reversibility, timeout. Two classes implement it:

- `RealXAdapter`: calls the provider API. Used by the live service.
- `FakeXAdapter`: in-memory test double. Used by the eval and CI.

The fake must accept exactly the arguments the real one accepts, and fail in the same
ways. If the two drift, the eval stops measuring what the live service does.
Contract tests run the same cases against both (real ones behind a `HAVE_LIVE_APIS=1` flag).

## 1. Cross-cutting gaps in the current contracts

| # | Gap on main today | Why it matters with real tools | Proposal (as drafted) |
|---|---|---|---|
| C1 | Dispatcher calls sync methods via `getattr(adapter, method)(**args)`; no adapter interface | Real adapters do network I/O; no place to declare reversibility, timeout or schema | A `ToolAdapter` protocol per tool: `name`, `schema`, `reversible`, `requires_verification`, `timeout_s`, `async execute(args, ctx) -> ToolCallResult`, `async undo(entry)` (if reversible). Registry maps name to adapter. |
| C2 | `ToolCallResult.error` is a free string | Recovery loop can't tell "retry" from "abort" from "re-auth" | Add `error_type: ErrorType | None`, `retryable: bool`, `external_id: str | None`. Add `ErrorType.RATE_LIMITED`, `NOT_FOUND`, `CONFLICT`. |
| C3 | Idempotency key is described in a comment but not implemented | A retried create on a real API makes a duplicate event/task/email | **Never auto-retry a non-idempotent write.** Retry only reads, and writes the provider can deduplicate. **Decided (see §5):** use a client-chosen event id for Calendar inserts (as far as I know Calendar accepts one, making insert idempotent); Notion and Gmail have no equivalent, so no retry. |
| C4 | ADR 0009 `reversible` / `undo_action` / verification gate: none of it exists in code | `gmail.send_email` can't be undone | Build the gate before real Gmail send is enabled: send returns `requires_confirmation` and a summary; a second explicit user confirmation executes it. Until then, real Gmail = drafts only. |
| C5 | Times are free strings: `start_date`, `start_time`, `due_date`; no format, no timezone | Google Calendar needs an RFC 3339 datetime plus a time zone; ambiguous strings put events at the wrong hour | `start`: RFC 3339 with offset, `time_zone`: IANA (default from `context.user_time_zone`), `duration_minutes` kept; `due_date`: `YYYY-MM-DD`. **Changes the training format, so it needs the retrain.** |
| C6 | `update_*` needs an id, but no tool can find one | In the fake world ids come from scenario state; in the real world the model has no way to learn them | Add read tools (section 3), or allow updates only on ids returned earlier in the same request. **Decided (see §5).** |
| C7 | No HTTP-to-error mapping | | 401 → `AUTH_ERROR`, no retry. 403 → `AUTH_ERROR` (scope) or `RATE_LIMITED` (quota). 404 → `NOT_FOUND`. 409/412 → `CONFLICT`. 429 → `RATE_LIMITED`, retryable for reads, honour `Retry-After`. 5xx → `TOOL_EXECUTION_ERROR`, retryable for reads only (C3). Timeout → `TOOL_TIMEOUT`. |
| C8 | No per-tool timeouts (DEFERRED.md said: add when real adapters arrive) | | `timeout_s` on each adapter; dispatcher enforces with `asyncio.wait_for`. |
| C9 | ADR 0002: credentials from env vars | Google needs OAuth with refresh tokens, not a static key | Notion: internal integration token (env is fine). Google: OAuth installed-app flow, refresh token in the macOS Keychain, not env or repo. Minimum scopes. **Decided (§5)** scopes; Gmail send is a sensitive scope. |
| C10 | ADR 0010 redacts by KEY name only (`auth*`, `token*`...) | Real traces will contain email bodies, clipboard text, contact addresses | Add content redaction: `body`, `text`, `recipient`, message snippets are hashed or truncated in traces by default; full content only with a local debug flag. |
| C11 | Nothing says what is config vs model argument | Model must never choose a Notion database or a calendar | Config only: Notion data source id, Notion property-name mapping, Google calendar id, sender address. Never in the tool schema. |
| C12 | `refuse_request` tells the model to refuse "unsupported read/list/search" | Wrong once read tools exist | Rewrite the meta-tool text in the same change that adds read tools; it goes into the new training data. |
| C13 | `RequestType.DELETE` exists; no delete tools | Dead enum value | **Decided (see §5):** add delete tools (reversibility problem) or drop DELETE. |
| C14 | Real clipboard = the machine running the service | The service and the user must be on the same Mac; clipboard often holds secrets | Clipboard adapter only enabled when bound to localhost; `clipboard.read` output goes through C10 redaction. |

## 2. Existing 8 tools: semantics against the real APIs

| Tool | Real call | Semantic changes needed | Reversible |
|---|---|---|---|
| `calendar.create_event` | Calendar `events.insert` | C5 time fields; optional `attendees` NOT added (sends invitations, a side effect on other people). Returns `event_id`. | Yes, delete by id |
| `calendar.update_event` | `events.patch` | C5; patch semantics (only provided fields change); `event_id` must come from C6. Undo = patch back the prior values, so read the event before patching. | Yes, with prior state |
| `notion.create_task` | Notion create page under a data source | `status` `open`/`done` maps to the database's own status option names via config (C11). `due_date` ISO date. Returns `task_id`. Note: the 2025-09-03 API version moved databases to data sources and page parents; target that version. | Yes, archive page |
| `notion.update_task` | Notion update page properties | Same mapping; `task_id` from C6. | Yes, with prior state |
| `gmail.create_draft` | `drafts.create` (raw RFC 2822, base64url) | `recipient` must be an email address in the schema too (`format: email`), not only in the fake. `thread_id` alone doesn't thread a reply: the adapter must also set `In-Reply-To`/`References` from the original message. | Yes, delete draft |
| `gmail.send_email` | `messages.send` | Behind the C4 gate. **Decided (see §5):** keep a direct send at all, or only "send an existing draft by id". Draft-then-send is safer and matches DEFERRED.md's multi-phase plan. | **No** |
| `clipboard.read` | `pbpaste` (macOS) | C14. | n/a (read) |
| `clipboard.write` | `pbcopy` | Undo = restore previous text, so read first. | Yes |

Recipient names: the fake has `gmail_contacts` state but no tool resolves a name to an
address. With real Gmail, "email Sarah" needs either a contacts lookup tool or a
clarification. **Decided (§5)** (see `gmail.find_contact` below).

## 3. Proposed read tools (only if you choose read tools in C6)

> Historical proposal as drafted on 27 Nov. The shipped set is the 23 tools in [TOOLS_V2.md](TOOLS_V2.md); `gmail.search_messages` was not added (see D4 below).

Keep the surface small: each new tool is new training data and new eval scenarios.

| Tool | Args | Returns | Limits |
|---|---|---|---|
| `calendar.list_events` | `time_min`, `time_max` (RFC 3339, required), `query` (optional) | id, title, start, end | Max 20 results; window max 31 days |
| `notion.query_tasks` | `status` (optional), `due_before` (optional ISO date), `title_contains` (optional) | id, title, status, due_date | Max 20 |
| `gmail.find_contact` | `name` (required) | name, email candidates | Max 5; multiple matches → model should clarify |
| `gmail.search_messages` | `query` (Gmail search syntax), `max_results` ≤ 10 | id, thread_id, sender, subject, date (NO body) | Bodies excluded by default (C10) |

## 4. What this changes for each person

- **Marv (per OWNERSHIP.md #17):** tool contract, the protocol (C1-C3, C7-C8), real tool adapters, contract tests, verification gate (C4), auth (C9), redaction (C10). Fake tool adapters stay with Ronin and must pass the contract tests.
- **Ronin (training + eval):** new training data for the new schemas and refusal text (C5, C12, section 3); new scenarios for read tools and the new time format; a new model id. Under the author split he writes the scenarios; the training-data generation prompt can be written by either of you as long as its author hasn't seen the scenarios.
- **Both:** every existing result (73/150, gpt-4o-mini 0.52) was on the old contract. They stay as v1 results and are not compared directly with v2.

## 5. Decisions (resolved 9-10 Dec 2026)

| # | Decision | Outcome |
|---|---|---|
| D1 | Retry policy (C3) | Never auto-retry non-idempotent writes. A timed-out write is an unknown outcome. Calendar inserts use an id hashed from tool + arguments (no trace id); 409 triggers a read-back; a live event returns `already_existed: true`, a deleted one gets a salted id. |
| D2 | Gmail send (C4) | Drafts only; `gmail.send_email` disabled. Confirmation token bound to the exact tool + arguments (`confirmation_digest`); gated results carry a user-facing `confirmation_reason`. |
| D3 | Time format (C5) | RFC 3339 `start` with offset; `time_zone` optional (stored user zone by default, sent only when the user names another); ISO `due_date`. Extra schema constraints kept. |
| D4 | Ids / reads (C6) | Read tools added. Full Notion tool set (search, get page, get content, create/update page, append, trash/restore, comments, tasks). `gmail.find_contact`: 10 with detail + remaining names + total. `gmail.search_messages` not added. |
| D5 | Auth (C9) | Keychain for Google refresh token, client id and secret. Scopes: `calendar.events.owned`, `gmail.compose`, `gmail.metadata`, `contacts.readonly`. OAuth app stays in Testing (weekly re-consent). |
| D6 | Deletes (C13) | Delete tools allowed (`calendar.delete_event`, `notion.trash_page`, `gmail.delete_draft`), always gated; a gated result is a clarification. `RequestType.DELETE` kept; `trash_*` classified as DELETE. |
| D7 | Names to emails | `gmail.find_contact`. |
| D8 | Release order | Follows Ronin's decision on the project's end state. |
| C10 | Trace privacy | Content redaction by key + email masking in `telemetry/logger.py`; `BAYMAX_TRACE_FULL_CONTENT=1` for local debugging. |
| — | Notion API | `2025-09-03`; trash via `in_trash`. |
| — | Multi-turn | Needed so a confirmation can reach the agent: issue #21 asks Ronin to un-defer it. |
