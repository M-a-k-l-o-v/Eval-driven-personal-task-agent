# ADR 0014 — Tool execution semantics: retry, idempotency, confirmation, undo

**Status**: Accepted and implemented (PR #20)
**Date**: 2026-12-10
**Author**: Marv (decisions); text drafted with Claude from the 27 Nov – 10 Dec design discussion
**Related**: [ADR 0001](0001-agent-loop-pattern.md), [ADR 0009](0009-abort-and-rollback.md), [ADR 0013](0013-tool-contract-v2.md), `src/baymax/core/adapters/`

---

## Context

Fake tools return in microseconds and never fail half-way. Real APIs time out, rate-limit, and sometimes apply a write and then fail to answer. ADR 0009 defined reversibility and a verification gate on paper; none of it existed in code.

## Decision

1. **Retry only what is safe to repeat.** A tool adapter declares `kind` (read/write/send) and `idempotent`. `should_retry` retries reads, and writes the provider can deduplicate, with capped exponential backoff and `Retry-After`. Non-idempotent writes are never auto-retried. `retryable` on a result means only "the failure was transient".
2. **A timeout on a write is an unknown outcome**, not a failure: no retry; it is reported as unknown, and on abort it is flagged, not undone.
3. **Calendar inserts are idempotent.** The event id is a hash of tool name and canonical arguments (no trace id). On 409 "duplicate" the tool adapter reads the event back: if it is live, the result is a success with `already_existed: true` so the reply can tell the user; if it was deleted, a salted id is used. `already_existed` is never claimed without the read-back.
4. **Confirmation gate.** Irreversible tools and every delete/trash tool need confirmation. The gate returns `requires_confirmation`, a `confirmation_summary`, a user-facing `confirmation_reason` (for example: Notion comments can't be deleted on API 2025-09-03, so a posted comment can't be undone) and a `confirmation_digest` bound to the exact tool and arguments. The dispatcher executes only when the token equals that digest. The agent turns a gated result into a CLARIFICATION response.
5. **Undo on abort.** Completed reversible steps are undone in reverse order; irreversible and unknown-outcome steps are reported honestly.
6. **Errors.** HTTP status maps to `ErrorType` (401/403 auth, 403-quota and 429 rate-limited, 404 not found, 409/412 conflict, 5xx execution error, timeout). Results carry `error_type`, `retryable`, `retry_after_s`, `external_id`, `tool_contract_version`. Per-tool `timeout_s` is enforced by the dispatcher.

## Reasoning

A retried create on a real API makes a second event, task or email; whether a retry is allowed depends on what the operation is, not on who owns the retry loop. A timeout means "we don't know what happened", so the only honest options are to read back or to say so. Binding the confirmation to the exact call stops one "yes" from approving a different delete, and giving the reason lets the model explain to the user why it is asking.

## Alternatives considered

- **Retry every transient failure**: rejected; duplicates on non-idempotent writes.
- **Trace id in the idempotency key**: rejected by Marv; the same request with the same arguments is either accidental or a check that it exists, and both should not create a second event.
- **Presence-only confirmation token**: rejected; any token would open any gated call.
- **Block deletes entirely**: rejected (ADR 0013).

## Consequences

- Gated tools cannot run until the user's confirmation can reach the agent (issue #21).
- The digest ties a confirmation to one call but is not a secret; it does not prove who confirmed. Acceptable for a single-user local service.
- Undo of an "already existed" event deletes nothing and reports that it could not prove it made the event.
