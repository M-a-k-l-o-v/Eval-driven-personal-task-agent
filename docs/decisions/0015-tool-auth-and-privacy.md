# ADR 0015 — Real-tool auth and trace privacy

**Status**: Accepted and implemented (PR #20)
**Date**: 2026-12-10
**Author**: Marv (decisions); text drafted with Claude from the 27 Nov – 10 Dec design discussion
**Related**: [ADR 0002](0002-tool-call-schema.md) §6, [ADR 0010](0010-telemetry.md), [ADR 0013](0013-tool-contract-v2.md), `src/baymax/real_tools/credentials.py`, `src/baymax/telemetry/logger.py`

---

## Context

ADR 0002 put credentials in environment variables and ADR 0010 redacted traces by key name (`token`, `password`...). Real tools need Google OAuth refresh tokens, and real traces would contain email bodies, recipients, clipboard text and Notion content.

## Decision

1. **Credentials.** Notion uses an internal integration token. Google uses an installed-app OAuth flow; the refresh token, client id and client secret live in the macOS Keychain, never in env vars or the repo.
2. **Google scopes (minimum set)**: `calendar.events.owned`, `gmail.compose`, `gmail.metadata` (headers only, for threaded replies), `contacts.readonly`. Drafts-only Gmail is enforced in BAYMAX code (`gmail.send_email` disabled), not by the scope, because `gmail.compose` can also send.
3. **OAuth app status**: stays in Google "Testing" for now. Testing-status authorizations expire after 7 days, so re-consent is weekly; accepted for personal use.
4. **Notion API version** `2025-09-03`, set in config; trash uses `in_trash`, never the deprecated `archived`.
5. **Content redaction in traces.** Besides credential keys, content keys (`body`, `text`, `recipient`, `subject`, `title`, `prior_text`, `content`, `question`, `name`, ...) are replaced by a marker with length and an 8-hex sha256 prefix, and email addresses are masked in any string. `BAYMAX_TRACE_FULL_CONTENT=1` keeps content for local debugging; credentials stay redacted regardless. Integer token counts are no longer redacted.
6. **Clipboard** tool adapters run only when the service is bound to localhost.

## Reasoning

A refresh token is a long-lived credential to someone's mail and calendar, so it belongs in the OS secret store, not in a shell environment. The narrowest scopes that still do the job limit the damage of a leak; `gmail.metadata` is enough to thread a reply without reading bodies. Traces are written to disk and shared for debugging, so personal content must be stripped by default; the hash prefix keeps traces comparable without storing the value.

## Alternatives considered

- **Env vars for Google credentials**: rejected; long-lived secrets in the environment leak into shells, logs and child processes.
- **`gmail.readonly` for threading**: rejected; broader than needed (reads bodies).
- **Publish the OAuth app**: deferred; restricted Gmail scopes trigger Google's verification process.
- **No content redaction**: rejected; traces would hold private mail and notes.

## Consequences

- Weekly Google re-consent while in Testing.
- Content keys are an allow-list; a new tool with content under a new key name must add it to `_CONTENT_KEYS`.
- The 8-hex hash of a short, guessable value can be brute-forced; it is for comparison, not secrecy.
