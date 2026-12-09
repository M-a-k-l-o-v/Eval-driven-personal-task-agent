"""Clipboard tool adapters: `pbpaste` / `pbcopy` through an injected `CommandRunner`.

C14: the clipboard is the machine the service runs on. Construction is refused unless
the config says the service is bound to localhost. Clipboard text is never put into an
error string; `clipboard.write` keeps the previous text in `result.data["prior_text"]`
so `undo` can restore it (the trace redaction of that field is the telemetry work, C10).

Limitation: `pbpaste` returns only text. If the clipboard holds an image or files, the
"previous text" is empty and undo would clear the clipboard.
"""

from __future__ import annotations

from typing import Any

from baymax.core.adapters.protocol import ToolContext
from baymax.core.contracts import ActionLogEntry, ErrorType, ToolCallResult
from baymax.real_tools.base import RealToolAdapter, ToolFailure
from baymax.real_tools.config import ClipboardConfig
from baymax.real_tools.transport import CommandRunner

PBPASTE = "/usr/bin/pbpaste"
PBCOPY = "/usr/bin/pbcopy"


class ClipboardNotLocalError(ValueError):
    """The service is not bound to localhost, so its clipboard is not the user's."""


class _ClipboardAdapter(RealToolAdapter):
    def __init__(
        self, name: str, runner: CommandRunner, config: ClipboardConfig, *, timeout_s: float = 5.0
    ) -> None:
        if not config.is_localhost:
            raise ClipboardNotLocalError(
                "clipboard tools are only available when the service is bound to localhost"
            )
        super().__init__(name, timeout_s=timeout_s)
        self._runner = runner

    async def _paste(self) -> str:
        result = await self._runner.run([PBPASTE], timeout_s=self.timeout_s)
        if result.returncode != 0:
            raise ToolFailure(
                f"pbpaste failed (exit {result.returncode})", ErrorType.TOOL_EXECUTION_ERROR
            )
        return result.stdout

    async def _copy(self, text: str) -> None:
        result = await self._runner.run([PBCOPY], stdin=text, timeout_s=self.timeout_s)
        if result.returncode != 0:
            raise ToolFailure(
                f"pbcopy failed (exit {result.returncode})", ErrorType.TOOL_EXECUTION_ERROR
            )


class ClipboardRead(_ClipboardAdapter):
    def __init__(self, runner: CommandRunner, config: ClipboardConfig, *, timeout_s: float = 5.0):
        super().__init__("clipboard.read", runner, config, timeout_s=timeout_s)

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        return self._ok({"text": await self._paste()})


class ClipboardWrite(_ClipboardAdapter):
    def __init__(self, runner: CommandRunner, config: ClipboardConfig, *, timeout_s: float = 8.0):
        super().__init__("clipboard.write", runner, config, timeout_s=timeout_s)

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        prior = await self._paste()  # read first so undo can restore it
        await self._copy(args["text"])
        return self._ok({"prior_text": prior})

    async def _undo(self, entry: ActionLogEntry) -> None:
        prior = entry.result.data.get("prior_text")
        if not isinstance(prior, str):
            raise ToolFailure("no previous text to restore", ErrorType.ARGUMENT_TYPE_ERROR)
        await self._copy(prior)
