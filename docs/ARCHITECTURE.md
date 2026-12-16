# ARCHITECTURE

**Status: code-derived DRAFT, 2026-12-16, written against `main` @ `fe79aba`.**

This page describes what the code does today. It was drafted from the source, not from memory, and
every behaviour below can be checked in the file named next to it. It replaces the earlier
scaffold of TODO prompts.

What this page is not: the owners' design reasoning. The *why* lives in the ADRs
([§13](#13-decisions-log-adrs)), and this page links to them instead of restating them. Marv and Ronin
should read their own sections, correct anything wrong, and add reasoning where they want it on
the record (OWNERSHIP PR rule 6: you must be able to explain it line by line). Where the code and
an ADR disagree, [§12](#12-known-gaps-between-design-and-code) says so.

---

## 1. System overview

BAYMAX takes one text request ("create a task to submit the physics homework by Friday"), asks a
language model to turn it into a plan of tool calls, checks the plan, runs the calls against
calendar, Notion, Gmail and clipboard tools, and returns one of three decisions: **act**, **clarify**
or **refuse**. It runs as a small HTTP service (`POST /invoke`), and the same agent core drives
both the live service and the offline eval.

Two things make it more than a wrapper around a model API:

- the model is swappable behind one interface (a hosted OpenAI model or a local Qwen + LoRA on
  Apple Silicon), and the agent never branches on which one it is;
- the tools are swappable behind one contract (in-memory fakes for eval, real APIs for the
  service), and the same schemas feed the prompt, the training data and the contract tests.

```mermaid
flowchart LR
    C[Client] -->|POST /invoke| API[service/api.py]
    API --> A[core/agent.py<br/>plan, validate, execute, interpret]
    A -->|plan_task / interpret_results| B{{InferenceBackend}}
    B --> O[OpenAIBackend]
    B --> M[MLXBackend<br/>Qwen + LoRA]
    A --> V[core/validator.py]
    A -->|ToolCallStep| D{{dispatcher}}
    D --> F[FakeAdapterDispatcher<br/>in-memory fakes]
    D --> R[AdapterDispatcher<br/>real tool adapters]
    R --> X[Notion / Google Calendar / Gmail / clipboard]
    A -.-> T[telemetry/logger.py<br/>JSON-line traces]
    M -.-> G[core/registry.py<br/>models/models.json]
```

`GET /health` is 503 `{"ready": false, "reason": "warming_up"}` until the backend has run its
warmup, then 200 with the backend and model id (`service/api.py`).

---

## 2. Component boundaries

Owners are from [OWNERSHIP.md](OWNERSHIP.md).

| Package | What it owns | Owner |
|---|---|---|
| `service/api.py` | FastAPI app, lifespan startup, `/invoke`, `/health`, error mapping | Marv |
| `service/inference.py` | `InferenceBackend` interface, `OpenAIBackend`, shared retry helper | Marv |
| `service/mlx_backend.py` | `MLXBackend` (local Qwen + LoRA), warmup, prompt and output handling | Marv |
| `service/tool_backend.py` | `BAYMAX_TOOL_BACKEND` switch and the real-tool dispatcher wiring | Marv |
| `core/agent.py`, `contracts.py`, `validator.py` | The agent loop, boundary and internal types, plan validation | Marv |
| `core/tools/registry.py`, `core/meta_tools.py` | Tool schemas (`tool-contract/1`, `/2`), meta-tool text (`meta-tools/1`, `/2`) | Marv (contract), both approve changes |
| `core/adapters/` | Tool adapter protocol, `AdapterDispatcher`, HTTP-status → error map | Marv |
| `real_tools/` | Real Notion / Calendar / Gmail / clipboard tool adapters, credentials, config, transport | Marv |
| `core/registry.py` | Model registry loader (`models/models.json`) | Marv reads, Ronin writes |
| `telemetry/logger.py` | JSON-line traces, cost rollup, redaction | Marv |
| `tools/` (`fake_*.py`) | In-memory fake tool adapters | Ronin |
| `eval/` | Scenario loader, runner, scorer, local-model runners, CLI | Ronin |
| `models/`, `scripts/`, `configs/` | Data prep, SFT/DPO training, training configs | Ronin |
| `tests/contract/` | One contract-test suite run against fake and real tool adapters | Marv |

`core/` does not import from `eval/` (the boundary types in `contracts.py` are deliberately
duplicated from Ronin's scorer; a test keeps the two in sync).

---

## 3. Request lifecycle

One request through `Agent.handle_request` (`core/agent.py`):

1. **Task file.** A `TaskFile` is created with `task_id = <run_id>.1.0` (`run_id` is the client's or
   an auto-generated `run_<8 hex>`). `request_type` and `request_complexity` start as placeholders.
2. **Plan** (`inference.plan_task`). One model call returns either a plan of `ToolCallStep`s, a
   clarification question, or a refusal reason. Token counts and cost go on the trace.
3. **Short-circuits.** A refusal ends the request as `task_refusal` / `refused`. An unclear
   intent ends it as `clarification` / `clarification_pending` with
   `error_type = ambiguous_request`. Both emit zero tool calls.
4. **Validate** (`Validator.validate_task_file`). Every planned tool must be in `available_tools`,
   and the plan may not exceed `max_plan_steps` (10). A failure ends the request as a `task_refusal`
   with `error_type = plan_validation`, before anything runs.
5. **Execute.** Steps run in order. Each is sent to the dispatcher. A failed step is retried up to
   `max_retries_per_step` times (default 1; the real-tool path sets 0 and lets the dispatcher own
   retries). A step that is still failing ends the request with `error_type = tool_execution`.
6. **Confirmation gate.** If the dispatcher refuses to run a call because it needs confirmation, the
   request ends as a `clarification` asking the user to confirm. The call is not logged as attempted.
7. **Interpret** (`inference.interpret_results`). A second model call turns the action log into a
   short user-facing message.
8. **Respond.** `TaskFile.to_agent_response()` builds the boundary `AgentResponse`.

Telemetry events are written at each step ([§9](#9-telemetry)).

### Worked example

"Create a task to submit the physics homework by Friday", with the fake tool backend:

1. `/invoke` builds `FakeAdapterDispatcher(initial_state=…)` and an `Agent` (both per request).
2. The backend plans `[notion.create_task {title, due_date}]`.
3. The validator accepts it (tool is available, one step ≤ 10).
4. The dispatcher runs the fake; the result goes into the action log.
5. The model writes a one-line confirmation; the response is
   `{tool_calls: [notion.create_task …], message: "…", decision_type: "act"}`.

### The plan is made once

The loop plans before it executes, and nothing carries one step's output into the next step's
arguments. A request like "read what I just copied and put it in a calendar event" therefore
depends on the model writing the clipboard text into the plan before it has read the clipboard.
This is the plan-and-execute pattern of [ADR 0001](decisions/0001-agent-loop-pattern.md) working as
designed; multi-turn, which would let the model plan again after a result, is deferred (issue #21).

---

## 4. Core contracts

### 4.1 Boundary: `AgentResponse` (`core/contracts.py`)

What leaves the agent, and what Ronin's scorer reads:

| Field | Meaning |
|---|---|
| `tool_calls` | Calls that were **actually attempted** (from the action log), not the plan |
| `message` | Response, clarification question, or refusal reason |
| `decision_type` | `act` (task done), `clarify` (clarification), `refuse` (refusal) or `None` |
| `parse_error` | Reserved for unparseable model output. Nothing in `src` sets it yet ([§12](#12-known-gaps-between-design-and-code)) |

### 4.2 Internal: `TaskFile`

The agent's working record: identity, request, `available_tools`, `plan`, `action_log`, response,
`completion_status` (`complete`, `clarification_pending`, `aborted`, `failed`, `refused`),
`response_type` and `error_type`. It is never serialised across the boundary.

### 4.3 Tool contract (`core/tools/registry.py`)

The registry is the single source of truth for model-facing tool schemas. `eval/` and `models/`
import from it.

| Version | Tools | Status |
|---|---|---|
| `tool-contract/1` | 8 (calendar create/update, notion create/update task, gmail draft/send, clipboard read/write) | **Frozen.** Exact copy of the closeout `FAKE_TOOL_SCHEMAS`; the 73/150 results are on this |
| `tool-contract/2` | 23 (adds read tools, Notion pages, deletes, `gmail.find_contact`; RFC 3339 times) | Accepted ([ADR 0013](decisions/0013-tool-contract-v2.md)); real adapters implement it |

[TOOLS.md](TOOLS.md) and [TOOLS_V2.md](TOOLS_V2.md) are generated from the registry
(`scripts/gen_tools_md.py`; `--check` fails if they go stale). Changing a schema needs both
owners' approval. Two **meta-tools**, `request_clarification(question)` and `refuse_request(reason)`,
are how a model says "clarify" or "refuse"; their text is versioned (`meta-tools/1`, `/2`) because it is
injected into training data.

### 4.4 Tool results (`ToolCallResult`)

`success`, `tool`, `error`, `data`, plus the `tool-contract/2` additions (all optional, so fake
results stay valid): `error_type`, `retryable`, `retry_after_s`, `external_id`, `already_existed`,
and the confirmation fields (`requires_confirmation`, `confirmation_summary`,
`confirmation_reason`, `confirmation_digest`).

`ErrorType` values: `auth_error`, `argument_type`, `plan_validation`, `tool_execution`,
`tool_timeout`, `inference_timeout`, `backend_error`, `rate_limited`, `not_found`, `conflict`, and
the model-reported `ambiguous_request`. Intent errors (right tool, wrong choice) are not runtime
errors; only the scorer can see them.

### 4.5 Scenario format (Ronin; `eval/schemas/scenario.schema.json`)

Required: `id`, `category`, `difficulty`, `description`, `user_input`, `current_time`,
`available_tools`, `initial_state`, `expected_behavior`, `success_criteria`; optional `tags`.
Scoring is deterministic ([SCORING.md](SCORING.md), [ADR 0003](decisions/0003-scenario-format.md)).

### 4.6 Model registry (`core/registry.py`, `models/models.json`)

Required per entry: `id`, `base`, `adapter_path`, `trained_at`, `config_hash`; optional
`checkpoint_format`, `mlx_compatible`, `mlx_artifact_path`, `git_commit`. Entries are immutable:
retraining creates a new id. Benchmark scores live in `results/`, never in the registry.
`MLXBackend` reads one entry at construction and refuses one with `mlx_compatible: false`. The
registry currently holds one entry, `gpt-4o-mini` ([ADR 0012](decisions/0012-model-registry.md)).

---

## 5. Inference backends

`InferenceBackend` (`service/inference.py`) has two abstract methods, `plan_task` and
`interpret_results`, plus `warmup()`. One class per transport, selected by `BAYMAX_BACKEND`
(`openai` default, or `mlx`). The agent never reads `provider`, `max_context` or `cost_model`;
they are for telemetry only.

| | `OpenAIBackend` | `MLXBackend` |
|---|---|---|
| Model | any OpenAI model via `BAYMAX_MODEL_ID` (default `gpt-4o-mini`) | Qwen2.5 + optional LoRA, from the registry entry |
| Planning | chat completion with the tools and meta-tools as native function definitions, `temperature=0` | one prompt, `max_tokens=512`, output parsed from text |
| Retry | up to 3 attempts, 1 s base, ×2, ±25% jitter, retriable errors only (`_call_llm`) | none: errors are deterministic and raise `BackendError` |
| Warmup | none | a real generation on `service/warmup/warmup_scenario.json` to compile Metal kernels |
| Cost | per token from a pricing table | amortised (no per-call cost) |

A `BackendError` is not caught by the agent. It reaches the API layer and becomes HTTP 500 with
`{error: "backend_error", kind, backend, message, attempts}`; the stack trace stays in the trace
file. A failed warmup (`WarmupFailure`) stops the service before it accepts requests.

---

## 6. Tool execution

`BAYMAX_TOOL_BACKEND` is read once at startup: `fake` (default) or `real`. An unknown value stops
the service.

### 6.1 Fake (default)

`FakeAdapterDispatcher(initial_state=…)` routes by namespace (`calendar.*`, `notion.*`, `gmail.*`,
`clipboard.*`) to Ronin's in-memory fakes. State is rebuilt from the request's `initial_state` on
every call; a bad `initial_state` is HTTP 400. The client may send its own `tool_schemas`.

### 6.2 Real (`BAYMAX_TOOL_BACKEND=real`)

The service uses `tool-contract/2` and `meta-tools/2` itself. The request is rejected with 400 if
it carries `initial_state` or `tool_schemas`, or asks for a tool with no adapter. `AdapterDispatcher`
(`core/adapters/dispatcher.py`) then, per call:

1. looks up the tool adapter by name;
2. **gate**: irreversible writes and every delete/trash tool need a confirmation token equal to
   `confirmation_digest(tool, canonical args)` of that exact call; otherwise the call is not run
   and the result carries `requires_confirmation`;
3. runs it under `asyncio.wait_for` with the adapter's own `timeout_s` (it varies by adapter), bounded by the
   request deadline;
4. **retries** only if the failure is transient *and* repeating is safe: reads, or writes the
   provider can deduplicate. A non-idempotent write is never retried (3 attempts, 0.5 s base, ×2,
   30 s cap);
5. records every executed attempt in the action log.

Each real adapter (`real_tools/base.py`) validates arguments against its `tool-contract/2` JSON
Schema and converts every failure into a `ToolCallResult`, so no exception escapes to the
dispatcher. Error text carries only the provider, HTTP status and a short code, never message
bodies, draft text, clipboard text or tokens. HTTP statuses map to `ErrorType` in
`core/adapters/http_errors.py` (for example 429 → `rate_limited`, 404 → `not_found`).

Retry, idempotency, confirmation and undo semantics: [ADR 0014](decisions/0014-tool-execution-semantics.md).

### 6.3 Confirmation across requests

The gate ends a request as a clarification. The reply to `/invoke` then carries
`confirmation_reason` and `confirmation_digest`; the client sends the digest back as
`confirmation_token` on a later request once the user says yes. The digest binds a "yes" to one
call, but it is not a secret and does not prove who said yes. Because the service is stateless
across requests, the client must carry the conversation ([§7](#7-state-management)).

---

## 7. State management

- **The agent is stateless across requests.** An `Agent` is built per `/invoke`; state lives on that
  request's `TaskFile` and trace ([ADR 0007](decisions/0007-state-store.md): in-memory only for v1).
- **Fake path:** world state exists only for the length of one request, seeded from `initial_state`.
- **Real path:** state is the provider's (Notion, Calendar, Gmail, the clipboard). BAYMAX keeps none.
- **No session or long-term memory.** Multi-turn is deferred; issue #21 asks to un-defer it so a
  confirmation can reach the agent.
- **On disk:** traces (`BAYMAX_TELEMETRY_PATH`, default `traces.jsonl`, append-only) and the model
  registry. Eval results are written to `results/`; model weights and generated training data are gitignored.

---

## 8. Failure modes

What the code does today. "Decision" is what the boundary `AgentResponse` reports.

| Failure | Where caught | Classification | Response / decision | Recovery |
|---|---|---|---|---|
| Model asks for clarification | `plan_task` result | `ambiguous_request` | message = question; `clarify` | User answers; client re-sends |
| Model refuses | `plan_task` result | none | message = reason; `refuse` | none |
| Model plans a tool not in `available_tools` | `Validator` | `plan_validation` | "Could not construct a valid plan: …"; `refuse` | none; nothing ran |
| Plan longer than 10 steps | `Validator` | `plan_validation` | same; `refuse` | none |
| Tool returns failure | agent loop | `tool_execution` after retries | "I tried to run X but it failed: …"; **`refuse`** | retry (fake path 1, real path via dispatcher); then stop |
| Tool needs confirmation | dispatcher gate | none (`requires_confirmation`) | confirmation question; `clarify` | client re-sends with the digest |
| Tool times out | `AdapterDispatcher` | `tool_timeout` | tool failure as above | retried only if safe |
| Rate limited (429) | `http_errors` | `rate_limited`, `retryable` | tool failure as above | retried only if safe, honouring `retry_after_s` |
| Auth expired / missing | real adapter | `auth_error` | tool failure as above | token cache invalidated; user must re-authorise |
| Malformed tool arguments | real adapter (JSON Schema) | `argument_type` | tool failure as above | none |
| Backend (LLM) error | `_call_llm` / MLX | `BackendError` | HTTP 500 | OpenAI retried 3×; MLX never |
| Warmup fails | lifespan | `WarmupFailure` | service does not start | fix and restart |
| Model emits unparseable text (MLX) | `_parse_plan_output` | none | treated as a **clarification** with the raw text | see [§12](#12-known-gaps-between-design-and-code) |

Two things to know: a terminal tool failure is reported as `decision_type="refuse"` (the agent
sets `task_refusal` for it), and the rollback path exists but is not called ([§12](#12-known-gaps-between-design-and-code)).

---

## 9. Telemetry

`TelemetryLogger` (`telemetry/logger.py`, [ADR 0010](decisions/0010-telemetry.md)) writes
one JSON object per line, to `BAYMAX_TELEMETRY_PATH` or stderr. Each request is one **trace**
(`trace_<12 hex>`, plus the `task_id`). Events the agent emits: `plan_task_started` / `completed`,
`request_refused`, `clarification_requested`, `validation_failed`, `tool_dispatch_started` /
`completed`, `confirmation_requested`, `step_failed_terminal`, `interpret_results_started`,
`request_completed_successfully`. A closing `trace_summary` carries duration, input/output tokens,
tool-call count, USD cost and event count. The format is custom JSON; OpenTelemetry is deferred
([ADR 0006](decisions/0006-trace-format.md)).

---

## 10. Security and privacy

- **Credentials.** The Google refresh token and OAuth client id/secret live in the macOS Keychain,
  never in env or the repo (`GoogleAccessTokenProvider` refuses an env-var store). The Notion
  integration token may be an env var. Errors name the key, never the value. Operator config
  (Notion data source, property map, calendar id, sender address) is chosen by the operator, never
  by the model, and never appears in a model-facing schema
  ([ADR 0015](decisions/0015-tool-auth-and-privacy.md)).
- **Scopes.** Calendar events the app owns, Gmail compose and metadata, and read-only contacts.
  Gmail's scopes are Google "restricted" scopes; an OAuth app in Testing status gets refresh tokens
  that expire after 7 days.
- **Traces.** Fields whose names look like credentials (`token`, `api_key`, `password`, `secret`,
  `authorization`) are always redacted. Personal-content fields (`body`, `text`, `subject`,
  `title`, `recipient`, `email`, and others) are replaced by a length and short hash marker, so two
  traces can be compared without storing the value. `BAYMAX_TRACE_FULL_CONTENT=1` keeps content for
  local debugging.
- **Destructive and irreversible actions** go through the confirmation gate ([§6.2](#62-real-baymax_tool_backendreal)).
- **Training data** was filtered for credential-emitting targets (see
  [TRAINING_DATA_AUDIT.md](TRAINING_DATA_AUDIT.md)). Whether the fine-tuned model could reproduce
  personal data has not been analysed, and it has not been trained on anyone's real mail or notes.
- **Scenario fixtures** are synthetic; none are real Notion or Gmail content.

---

## 11. Eval and training pipelines (Ronin's modules; for Ronin to review)

**Eval** (`eval/`, CLI `python -m baymax.eval.cli`, subcommands `run-scripted`, `run-agent-openai`,
`run-agent-lora`, `run-agent-local`): the scenario loader validates scenarios, the runner executes
each one through an agent or a local-model runner, and the scorer compares the `AgentResponse` to
the scenario's expected behaviour, recording `failure_reasons` such as `wrong_decision`,
`premature_tool_call`, `missing_clarification`, `missing_refusal`, `wrong_argument` and
`invalid_model_output`. The development suite is 150 scenarios (`scenarios/v1` 50 + `scenarios/v2`
100); `scenarios/template_shift_v1` is a separate probe. Results go to `results/`.

**Training** (`models/`, `scripts/`, `configs/`): external tool-use data (xLAM) and synthetic BAYMAX
control data are built, audited, filtered, mixed and serialised into name-first targets
(`scripts/build_*`, `filter_sft_dataset`, `mix_sft_datasets`, `prepare_sft_*`), validated, then
trained with `scripts/train_sft_lora.py` from a hashed config in `configs/sft/` (the trainer requires a
CUDA GPU). The output is a PEFT LoRA adapter plus a registry entry. To serve it locally,
`scripts/convert_lora_to_mlx.py` merges the adapter into the base model and converts it to MLX.
Experiment history: [experiments/README.md](experiments/README.md); numbers: [BENCHMARKING.md](BENCHMARKING.md).

---

## 12. Known gaps between design and code

These are the places where this page, an ADR or the README could be read as promising more than
the code does. They are facts about `main` @ `fe79aba`, not criticism.

1. **The MLX prompt is not the training prompt.** `_build_plan_prompt` is a short hand-written prompt
   that lists tool names only. The fine-tune was trained on a system prompt with meta-tools and full
   tool schemas, and the eval's `build_lora_scenario_messages` reproduces that. Until the service uses
   the same prompt, MLX serving is not measuring the model that was evaluated.
2. **The MLX output parser is lenient.** `_parse_plan_output` takes the first JSON array it finds, and
   turns any parse failure into a clarification. A malformed generation therefore looks like a
   model asking a question, and `parse_error` is never set. A strict output parser that returns a
   defined error is not written yet.
3. **No step-to-step data flow** ([§3](#the-plan-is-made-once)).
4. **Abort and undo are not wired.** `AdapterDispatcher.abort()` and the `undo` methods exist and are
   tested, but nothing in `src` calls them; the agent stops on a failed step without unwinding earlier
   ones ([ADR 0009](decisions/0009-abort-and-rollback.md) defers rollback execution).
5. **Argument schemas are not checked on the fake path.** `Validator.validate_tool_call` has a
   `tool_schemas` branch that is a `pass`. Real adapters do validate (JSON Schema); fake adapters rely
   on their own typed signatures.
6. **A failed tool run is reported as a refusal** at the boundary.
7. **Real adapters have never run against a live API.** They are tested against fake HTTP transports
   and a fake Keychain; live tests need `HAVE_LIVE_APIS=1`.
8. **The model has not been trained on `tool-contract/2`.** The fakes, training data and eval
   scenarios are still on `tool-contract/1`, so `BAYMAX_TOOL_BACKEND=real` has no model trained for it.
9. **The registry has one entry** (`gpt-4o-mini`). The fine-tuned model has no entry yet, and the
   `mlx_compatible` and `mlx_artifact_path` fields it needs are unset.
10. **ADR statuses lag the code.** Several ADRs implemented in code still read "Proposed"
    ([§13](#13-decisions-log-adrs)).

---

## 13. Decisions log (ADRs)

One file per decision in [`decisions/`](decisions/), using the [template](decisions/0000-template.md).

| ADR | Title | Status in file |
|---|---|---|
| [0001](decisions/0001-agent-loop-pattern.md) | Agent loop pattern | Confirmed |
| [0002](decisions/0002-tool-call-schema.md) | Tool-call schema and contract | Proposed |
| [0003](decisions/0003-scenario-format.md) | Scenario format and eval fixtures | Confirmed |
| [0004](decisions/0004-base-model-choice.md) | Base model choice and baseline ladder | Proposed |
| [0005](decisions/0005-inference-backend.md) | Inference backend (swappable abstraction) | Proposed |
| [0006](decisions/0006-trace-format.md) | Trace format | Proposed |
| [0007](decisions/0007-state-store.md) | State store | Deferred to v2 |
| [0008](decisions/0008-eval-judge-protocol.md) | Eval judge protocol | Accepted |
| [0009](decisions/0009-abort-and-rollback.md) | Abort and rollback | Proposed (rollback execution deferred) |
| [0010](decisions/0010-telemetry.md) | Telemetry | Proposed |
| [0011](decisions/0011-backend-interface-v2.md) | Backend interface v2 | Proposed |
| [0012](decisions/0012-model-registry.md) | Model registry | Proposed |
| [0013](decisions/0013-tool-contract-v2.md) | Tool contract v2 (real tools) | Accepted and implemented |
| [0014](decisions/0014-tool-execution-semantics.md) | Tool execution semantics | Accepted and implemented |
| [0015](decisions/0015-tool-auth-and-privacy.md) | Real-tool auth and trace privacy | Accepted and implemented |

---

## 14. Out of scope

See [PROJECT.md](PROJECT.md) §2 and [DEFERRED.md](DEFERRED.md): no daily-driver use, no streaming, no
multi-turn dialog, no persistent state store, no UI, no per-tool cost accounting, no LLM judge in the
default scorer.

### Performance

No latency budget or target has been set, and the earlier scaffold's suggested numbers were never
adopted. The code records what a budget would be built from: per-request `duration_ms`, token counts
and cost in each `trace_summary`. Latency and cost on the M1 are task 3.5 on the todo list.
