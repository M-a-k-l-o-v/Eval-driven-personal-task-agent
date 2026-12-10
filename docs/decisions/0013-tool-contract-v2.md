# ADR 0013 — Tool contract v2 (real tools)

**Status**: Accepted and implemented (PR #20)
**Date**: 2026-12-10
**Author**: Marv (decisions); text drafted with Claude from the 27 Nov – 10 Dec design discussion
**Related**: [ADR 0002](0002-tool-call-schema.md), [ADR 0009](0009-abort-and-rollback.md), [ADR 0014](0014-tool-execution-semantics.md), [ADR 0015](0015-tool-auth-and-privacy.md), [docs/TOOL_CONTRACTS_V2.md](../TOOL_CONTRACTS_V2.md), [docs/TOOLS_V2.md](../TOOLS_V2.md), [docs/OWNERSHIP.md](../OWNERSHIP.md)

---

## Context

BAYMAX moved from in-memory fake tools to real Notion, Google Calendar, Gmail and clipboard. The v1 contract (`FAKE_TOOL_SCHEMAS`) was written for fakes: free-string dates, no way to find ids, no read tools, refusal text that forbids reads, and its schemas lived inside Ronin's eval package. Real APIs need exact times with zones, ids from somewhere, and a contract that both the real and the fake tools obey.

## Decision

1. **One contract, two implementations.** Each tool has one contract (name, schema, result shape, errors, reversibility, timeout). A real tool adapter and a fake tool adapter implement it; one contract-test suite runs against both.
2. **Versioned, neutral registry.** Schemas live in `src/baymax/core/tools/registry.py`. `tool-contract/1` is frozen and byte-identical to the dict that produced the 73/150 result; `tool-contract/2` is the real-tools contract. `eval/` and `models/` import from the registry. Meta-tool text is versioned the same way (`meta-tools/1`, `meta-tools/2`).
3. **Time.** `start` is RFC 3339 with an offset. `time_zone` is optional: the tool adapter uses the user's named zone, else the stored user zone, else config. The model only sends a zone when the user names a different one. `due_date` is `YYYY-MM-DD`.
4. **Reads and the full tool surface.** Read tools are in (`calendar.list_events`, `notion.query_tasks`, `gmail.find_contact`). Notion gets its full utility set (search, get page, get content, create/update page, append, trash/restore, comments, tasks), because BAYMAX treats Notion as a whole system, not a task list. `find_contact` returns up to 10 candidates with detail, the remaining names only, and a total.
5. **Deletes are allowed, always confirmed.** `calendar.delete_event`, `notion.trash_page`, `gmail.delete_draft` exist and always require confirmation (ADR 0014). `RequestType.DELETE` stays.
6. **Config is never a model argument.** Notion data source id, property mapping, default parent, calendar id and sender come from config.
7. **Schema constraints kept**: non-empty titles/bodies/names, pattern checks on dates, `format: email` on recipients. Each blocks a value that is never valid.

## Reasoning

A user may want to read, change or delete anything in the tools BAYMAX touches, so blocking reads or deletes made the agent refuse legitimate requests; the safety question belongs in confirmation, not in the tool list. Freezing v1 keeps every existing result reproducible while v2 is trained and scored as a new model id. Moving the schemas out of `eval/` removed a dependency of the runtime on the eval harness. The optional time zone follows how people speak: they rarely name their own zone, and a wrong zone silently puts events at the wrong hour.

## Alternatives considered

- **Keep v1 and bolt on real APIs**: rejected; free-string times and missing ids make real calls ambiguous.
- **Same-request ids only, no read tools**: rejected; "move my 3pm meeting" would be unanswerable.
- **Minimal Notion (tasks only)**: rejected by Marv; Notion pages are not only task lists.
- **No delete tools**: rejected by Marv; the user may legitimately want deletes, so they are gated instead.
- **Required `time_zone` on every call**: rejected; redundant for most requests, and the stored default covers it.

## Consequences

- Every v1 result stays a v1 result; v2 needs new training data, new scenarios and a new model id (Ronin), and comparisons are not made across contracts.
- The fake tool adapters must be moved to v2 (Ronin) before the v2 contract tests pass; until then they are strict expected failures.
- More tools means more training examples and more scenarios per tool.
- Confirmation of gated tools needs a way back from the user: tracked in issue #21 (un-defer multi-turn).
