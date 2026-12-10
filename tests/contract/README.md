# Tool contract tests

One suite, run against every thing that executes BAYMAX tool calls. Owner: Marv; reviewer: Ronin
(`docs/OWNERSHIP.md`).

**Rule 3: these tests are written from the tool schemas
(`src/baymax/core/tools/registry.py`) and the contract documents (`docs/TOOLS.md`,
`docs/TOOLS_V2.md`, TOOL_CONTRACTS_V2) only.** Do not open, grep or copy from `scenarios/**` or
`results/**`. State this in the PR body of every change here.

## Subjects (`impl`)

| `impl` | What runs | Today |
|---|---|---|
| `fake-v1` | Ronin's fake tool adapters, judged against `tool-contract/1` | must pass |
| `fake-v2` | the same fakes, judged against `tool-contract/2` | strict xfail: "fakes not yet on tool-contract/2" |
| `live-v2` | real tool adapters, judged against `tool-contract/2` | skipped unless `HAVE_LIVE_APIS=1` |

A failing `fake-v1` case is a bug in the fake (rule 2), not in the test. When Ronin moves the fakes
to `tool-contract/2`, the `fake-v2` xfails turn into XPASS and fail the suite: delete the matching
entries in `conftest.py` (`FAKE_V2_GAP_REASONS`, `FAKE_V2_ALREADY_CONFORMANT`) in the same release.

`HAVE_LIVE_APIS=1` makes `live-v2` cases create and undo real records in real accounts.
Use a throwaway Notion data source, calendar and mailbox. Nothing touches the network otherwise.

## Layout

- `harness.py`: `Subject` protocol, `FakeSubject`, `LiveSubject`, and schema-derived samples.
- `conftest.py`: `@contract_case(...)` expands a test into one case per (impl, tool).
- `test_arguments.py`: required, type, enum, extra-field, format, minimum, dependentRequired, window limit.
- `test_results.py`: result shape, error types, idempotency, undo, confirmation gate.
- `test_registry_hygiene.py`: registry <-> docs, no config-only values in schemas, tool flags.

## Adding a tool to the suite

1. Add the tool to `TOOL_CONTRACT_Vn` and `TOOL_INFO_Vn` in the registry, and regenerate
   `docs/TOOLS*.md` with `scripts/gen_tools_md.py`. The hygiene tests fail until all three agree.
2. If it takes a new kind of argument, teach `sample_value` (harness) a valid sample, and
   `bad_values` / `wrong_type_values` (test_arguments) its invalid ones. The self-check test
   `test_samples_validate_and_bad_values_do_not` verifies the samples against the schema.
3. If an `update` tool targets a record, name its id `<thing>_id` and make sure the namespace has a
   `create` tool: the harness seeds a record with it.
4. If creates return an id in v1, add the `data` key to `V1_ID_KEY`. If the provider can dedupe
   the create, add it to `DEDUPLICABLE_TOOLS` (TOOL_CONTRACTS_V2 C3). Fakes: add a state key in
   `_FAKE_STATE_KEY` so records can be counted.
5. Run the suite. New `fake-v2` cases need a reason in `FAKE_V2_GAP_REASONS`.

## Adding a tool adapter implementation (a new subject)

Implement the `Subject` protocol in `harness.py` (or, for real tool adapters, expose
`baymax.real_tools.build_tool_adapters()` returning `ToolAdapter` objects; `LiveSubject` wraps
them in `AdapterDispatcher`). Add an `Impl` to `IMPLS`.

## Not covered

- Result `data` shapes of read tools (the contract names fields but not keys), and the
  20-result / 10-candidate caps: no seeded-data cases yet.
- Clipboard undo restores the previous text: needs the `clipboard.read` result shape.
