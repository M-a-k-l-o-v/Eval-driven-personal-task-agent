"""Which tool backend the service executes plan steps with: `BAYMAX_TOOL_BACKEND`.

- `fake` (default): Ronin's in-memory fake tool adapters through `FakeAdapterDispatcher`,
  with whatever schemas the client sends and meta-tools/1. Unchanged from before.
- `real`: the real tool adapters from `baymax.real_tools.build_tool_adapters()` through
  `AdapterDispatcher`, with tool-contract/2 schemas and meta-tools/2 text.

The value is read once at startup; an unknown value stops the service before it accepts
requests.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from baymax.core.adapters.dispatcher import AdapterDispatcher
from baymax.core.adapters.protocol import ToolAdapter, ToolContext
from baymax.core.contracts import ToolCallResult, ToolCallStep
from baymax.core.exceptions import BackendConfigError
from baymax.core.tools.registry import CONTRACT_V2_VERSION, ToolContract, get_contract

TOOL_BACKEND_ENV = "BAYMAX_TOOL_BACKEND"
ToolBackendName = Literal["fake", "real"]
TOOL_BACKENDS: tuple[ToolBackendName, ...] = ("fake", "real")
DEFAULT_TOOL_BACKEND: ToolBackendName = "fake"


def tool_backend_from_env(environ: Mapping[str, str] | None = None) -> ToolBackendName:
    """The configured tool backend. Unset or empty means `fake`.

    Raises BackendConfigError for any other value, so a typo cannot silently run the
    fakes (or the real tools).
    """
    env = environ if environ is not None else os.environ
    raw = env.get(TOOL_BACKEND_ENV, "").strip()
    if not raw:
        return DEFAULT_TOOL_BACKEND
    for name in TOOL_BACKENDS:
        if raw == name:
            return name
    raise BackendConfigError(
        backend="tool",
        missing=f"{TOOL_BACKEND_ENV} to be one of {list(TOOL_BACKENDS)} (got {raw!r})",
        hint=f"Set {TOOL_BACKEND_ENV}=fake (default) or {TOOL_BACKEND_ENV}=real.",
    )


@dataclass(frozen=True)
class RealToolBackend:
    """The real tool adapters (built once, shared across requests) and their contract."""

    tool_adapters: Mapping[str, ToolAdapter]
    contract: ToolContract

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> RealToolBackend:
        """Build every configured tool adapter. No network or Keychain access happens here."""
        from baymax.real_tools import RealToolsConfig, RealToolsConfigError, build_tool_adapters

        try:
            config = RealToolsConfig.from_env(environ)
        except RealToolsConfigError as exc:
            raise BackendConfigError(
                backend="tool", missing="valid real-tool config", hint=str(exc)
            )
        return cls(build_tool_adapters(config), get_contract(CONTRACT_V2_VERSION))

    @property
    def meta_tools_version(self) -> str:
        return self.contract.meta_tools_version

    def unavailable(self, tools: list[str]) -> list[str]:
        """Requested tools that have no tool adapter here (unknown, disabled or unconfigured)."""
        return [t for t in tools if t not in self.tool_adapters]

    def schemas_for(self, tools: list[str]) -> dict[str, dict[str, Any]]:
        """tool-contract/2 schemas of `tools` (model-facing; no config values)."""
        return {t: self.contract.schemas[t] for t in tools}

    def dispatcher(self, ctx: ToolContext) -> GateRecordingDispatcher:
        """A fresh per-request dispatcher (it owns that request's action log)."""
        return GateRecordingDispatcher(AdapterDispatcher(self.tool_adapters.values(), ctx))


class GateRecordingDispatcher:
    """Wraps `AdapterDispatcher`; remembers the last result the confirmation gate blocked.

    The agent turns a gated result into a CLARIFICATION, but `AgentResponse` has no field
    for its reason or digest. The service reads them from here and adds them to the reply.
    """

    def __init__(self, inner: AdapterDispatcher) -> None:
        self.inner = inner
        self.last_gated: ToolCallResult | None = None

    async def __call__(self, step: ToolCallStep) -> ToolCallResult:
        result = await self.inner(step)
        if result.requires_confirmation:
            self.last_gated = result
        return result
