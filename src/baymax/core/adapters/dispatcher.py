"""Async dispatcher for real tool adapters (tool-contract/2).

Sits beside `FakeAdapterDispatcher` (unchanged). Responsibilities:

1. look up a tool adapter by tool name;
2. verification gate (D2, ADR 0009): irreversible writes and every delete/trash tool
   need a confirmation token equal to `confirmation_digest(tool, args)` of that exact
   call (owner decision 10);
3. per-call timeout via `asyncio.wait_for` (C8), bounded by the request deadline;
4. retry per D1 (`should_retry`) with capped exponential backoff;
5. record every executed attempt in the action log;
6. on abort, walk the action log in reverse and undo / flag (ADR 0009).

Orchestration decisions (when to abort) stay in the agent core; this class only
executes `abort()` when asked.
"""

from __future__ import annotations

import asyncio
import hmac
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

from baymax.core.adapters.protocol import (
    ToolAdapter,
    ToolContext,
    confirmation_digest,
    confirmation_reason,
    requires_verification_for,
    summarize_call,
)
from baymax.core.contracts import (
    TOOL_CONTRACT_VERSION,
    ActionLogEntry,
    ErrorType,
    ToolCallResult,
    ToolCallStep,
    UndoResult,
)

# Retry policy (style follows service/inference.py: module constants, no jitter
# here so tests are deterministic; add jitter if real rate limits need it).
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BASE_DELAY_S = 0.5
DEFAULT_FACTOR = 2.0
DEFAULT_MAX_DELAY_S = 30.0

SleepFn = Callable[[float], Awaitable[None]]
ClockFn = Callable[[], datetime]


def should_retry(
    tool_adapter: ToolAdapter,
    result: ToolCallResult,
    attempt: int,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> bool:
    """D1: pure retry decision. `attempt` is the 1-based attempt that just ran.

    Retry only if the failure is transient AND repeating the call is safe:
    reads, or writes the provider can deduplicate (`idempotent=True`).
    A non-idempotent write is never retried.
    """
    if result.success or not result.retryable:
        return False
    if attempt >= max_attempts:
        return False
    if tool_adapter.kind == "read":
        return True
    return tool_adapter.kind == "write" and tool_adapter.idempotent


def backoff_delay(
    attempt: int,
    result: ToolCallResult,
    *,
    base_delay_s: float = DEFAULT_BASE_DELAY_S,
    factor: float = DEFAULT_FACTOR,
    max_delay_s: float = DEFAULT_MAX_DELAY_S,
) -> float:
    """Capped exponential backoff; a provider Retry-After wins when longer."""
    exp = min(max_delay_s, base_delay_s * (factor ** (attempt - 1)))
    if result.retry_after_s is not None:
        return min(max_delay_s, max(exp, result.retry_after_s))
    return exp


@dataclass
class AbortReport:
    """What `abort()` did. The final user message must surface the last three."""

    undone: list[ActionLogEntry] = field(default_factory=list)
    undo_failed: list[tuple[ActionLogEntry, UndoResult]] = field(default_factory=list)
    # Succeeded, irreversible: the world changed and cannot be rolled back.
    uncommitted_side_effects: list[ActionLogEntry] = field(default_factory=list)
    # Timed-out writes: we do not know whether the provider applied them.
    unknown_outcome: list[ActionLogEntry] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not (self.undo_failed or self.uncommitted_side_effects or self.unknown_outcome)


class AdapterDispatcher:
    """Executes `ToolCallStep`s against registered tool adapters.

    One instance per request: it owns that request's action log. Also callable
    as `await dispatcher(step)` so it fits the agent's `ToolDispatcher` alias.
    """

    def __init__(
        self,
        tool_adapters: Iterable[ToolAdapter],
        context: ToolContext,
        *,
        sleep: SleepFn = asyncio.sleep,
        clock: ClockFn | None = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        base_delay_s: float = DEFAULT_BASE_DELAY_S,
        factor: float = DEFAULT_FACTOR,
        max_delay_s: float = DEFAULT_MAX_DELAY_S,
    ) -> None:
        self._tool_adapters: dict[str, ToolAdapter] = {}
        for tool_adapter in tool_adapters:
            self._register(tool_adapter)
        self.context = context
        self.action_log: list[ActionLogEntry] = []
        self._sleep = sleep
        self._clock: ClockFn = clock or (lambda: datetime.now(timezone.utc))
        self._max_attempts = max_attempts
        self._base_delay_s = base_delay_s
        self._factor = factor
        self._max_delay_s = max_delay_s
        self._undone: set[int] = set()  # ids of entries already undone (abort is idempotent)

    def _register(self, tool_adapter: ToolAdapter) -> None:
        if tool_adapter.name in self._tool_adapters:
            raise ValueError(f"duplicate tool adapter '{tool_adapter.name}'")
        # D2 invariant, enforced here so a hand-written tool adapter cannot skip the gate.
        needed = requires_verification_for(
            tool_adapter.kind,
            tool_adapter.reversible,
            deletes=getattr(tool_adapter, "deletes", False),
        )
        if needed and not tool_adapter.requires_verification:
            raise ValueError(
                f"tool adapter '{tool_adapter.name}' is an irreversible write or a delete "
                "and must set requires_verification=True"
            )
        self._tool_adapters[tool_adapter.name] = tool_adapter

    async def __call__(self, step: ToolCallStep) -> ToolCallResult:
        return await self.dispatch(step, self.context)

    async def dispatch(self, step: ToolCallStep, ctx: ToolContext) -> ToolCallResult:
        tool_adapter = self._tool_adapters.get(step.tool)
        if tool_adapter is None:
            return self._stamp(
                ToolCallResult(
                    success=False,
                    tool=step.tool,
                    error=f"no tool adapter registered for '{step.tool}'",
                    error_type=ErrorType.PLAN_VALIDATION_ERROR,
                )
            )

        # ----- D2 verification gate, bound to this exact call -----
        if tool_adapter.requires_verification:
            digest = confirmation_digest(step.tool, step.arguments)
            token = ctx.confirmation_token
            if not token or not hmac.compare_digest(token, digest):
                return self._stamp(
                    ToolCallResult(
                        success=False,
                        tool=step.tool,
                        error=(
                            "confirmation does not match this call"
                            if token
                            else "confirmation required before this action"
                        ),
                        requires_confirmation=True,
                        confirmation_summary=summarize_call(tool_adapter, step.arguments),
                        confirmation_reason=confirmation_reason(tool_adapter),
                        confirmation_digest=digest,
                    )
                )

        attempt = 0
        while True:
            attempt += 1
            started_at = self._clock()
            result = await self._execute_once(tool_adapter, step, ctx)
            self.action_log.append(
                ActionLogEntry(
                    step=step,
                    result=result,
                    started_at=started_at,
                    completed_at=self._clock(),
                    attempt_number=attempt,
                )
            )
            if not should_retry(tool_adapter, result, attempt, self._max_attempts):
                return result
            delay = backoff_delay(
                attempt,
                result,
                base_delay_s=self._base_delay_s,
                factor=self._factor,
                max_delay_s=self._max_delay_s,
            )
            remaining = self._remaining(ctx)
            if remaining is not None and delay >= remaining:
                return result  # no time left to wait and try again
            await self._sleep(delay)

    # ------------------------------------------------------------------ abort

    async def abort(self) -> AbortReport:
        """ADR 0009: walk the action log in reverse; undo or flag each write."""
        report = AbortReport()
        for entry in reversed(self.action_log):
            tool_adapter = self._tool_adapters.get(entry.step.tool)
            if tool_adapter is None or tool_adapter.kind == "read":
                continue
            if not entry.result.success:
                if entry.result.error_type == ErrorType.TOOL_TIMEOUT:
                    report.unknown_outcome.append(entry)
                continue
            if not tool_adapter.reversible:
                report.uncommitted_side_effects.append(entry)
                continue
            if id(entry) in self._undone:
                continue
            outcome = await self._undo_once(tool_adapter, entry)
            if outcome.success:
                self._undone.add(id(entry))
                report.undone.append(entry)
            else:
                report.undo_failed.append((entry, outcome))
        return report

    async def _undo_once(self, tool_adapter: ToolAdapter, entry: ActionLogEntry) -> UndoResult:
        try:
            return await asyncio.wait_for(tool_adapter.undo(entry), timeout=tool_adapter.timeout_s)
        except asyncio.TimeoutError:
            return UndoResult(success=False, tool=entry.step.tool, error="undo timed out")
        except Exception as exc:
            return UndoResult(
                success=False, tool=entry.step.tool, error=f"{type(exc).__name__}: {exc}"
            )

    # --------------------------------------------------------------- internals

    async def _execute_once(
        self, tool_adapter: ToolAdapter, step: ToolCallStep, ctx: ToolContext
    ) -> ToolCallResult:
        timeout = tool_adapter.timeout_s
        remaining = self._remaining(ctx)
        if remaining is not None:
            if remaining <= 0:
                return self._timeout_result(step.tool, "request deadline already passed")
            timeout = min(timeout, remaining)
        try:
            result = await asyncio.wait_for(
                tool_adapter.execute(dict(step.arguments), ctx), timeout=timeout
            )
        except asyncio.TimeoutError:
            return self._timeout_result(step.tool, f"timed out after {timeout:g}s")
        except Exception as exc:
            return self._stamp(
                ToolCallResult(
                    success=False,
                    tool=step.tool,
                    error=f"{type(exc).__name__}: {exc}",
                    error_type=ErrorType.TOOL_EXECUTION_ERROR,
                )
            )
        return self._stamp(result)

    def _timeout_result(self, tool: str, detail: str) -> ToolCallResult:
        return self._stamp(
            ToolCallResult(
                success=False,
                tool=tool,
                error=detail,
                error_type=ErrorType.TOOL_TIMEOUT,
                retryable=True,  # transient; should_retry still gates on kind/idempotent
            )
        )

    def _remaining(self, ctx: ToolContext) -> float | None:
        if ctx.deadline is None:
            return None
        return (ctx.deadline - self._clock()).total_seconds()

    @staticmethod
    def _stamp(result: ToolCallResult) -> ToolCallResult:
        return result.model_copy(update={"tool_contract_version": TOOL_CONTRACT_VERSION})


__all__ = [
    "AbortReport",
    "AdapterDispatcher",
    "backoff_delay",
    "should_retry",
]
