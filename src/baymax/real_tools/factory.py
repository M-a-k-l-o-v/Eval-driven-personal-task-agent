"""`build_tool_adapters`: every enabled tool-contract/2 tool adapter from one config.

Construction is lazy: building the tool adapters does no network, Keychain or clipboard
access. Credentials are read (and Google access tokens minted) on the first call that
needs them.
"""

from __future__ import annotations

from collections.abc import Callable

from baymax.core.adapters.protocol import ToolAdapter
from baymax.core.tools.registry import TOOL_INFO_V2
from baymax.real_tools.calendar import (
    CalendarCreateEvent,
    CalendarDeleteEvent,
    CalendarListEvents,
    CalendarUpdateEvent,
)
from baymax.real_tools.clipboard import ClipboardRead, ClipboardWrite
from baymax.real_tools.config import RealToolsConfig
from baymax.real_tools.credentials import (
    AccessTokenProvider,
    CredentialStore,
    GoogleAccessTokenProvider,
    KeychainCredentialStore,
)
from baymax.real_tools.gmail import (
    GmailCreateDraft,
    GmailDeleteDraft,
    GmailFindContact,
    GmailSendEmail,
)
from baymax.real_tools.notion import (
    NotionAddComment,
    NotionAppendContent,
    NotionCreatePage,
    NotionCreateTask,
    NotionGetPage,
    NotionGetPageContent,
    NotionListComments,
    NotionQueryTasks,
    NotionRestorePage,
    NotionSearch,
    NotionTrashPage,
    NotionUpdatePage,
    NotionUpdateTask,
)
from baymax.real_tools.transport import (
    CommandRunner,
    HttpTransport,
    SubprocessRunner,
    UrllibTransport,
)

_NOTION = (
    NotionCreateTask,
    NotionUpdateTask,
    NotionQueryTasks,
    NotionSearch,
    NotionGetPage,
    NotionGetPageContent,
    NotionCreatePage,
    NotionUpdatePage,
    NotionAppendContent,
    NotionTrashPage,
    NotionRestorePage,
    NotionAddComment,
    NotionListComments,
)
_CALENDAR = (CalendarCreateEvent, CalendarUpdateEvent, CalendarListEvents, CalendarDeleteEvent)
_GMAIL = (GmailFindContact, GmailCreateDraft, GmailDeleteDraft, GmailSendEmail)
_CLIPBOARD = (ClipboardRead, ClipboardWrite)


def build_tool_adapters(
    config: RealToolsConfig | None = None,
    *,
    transport: HttpTransport | None = None,
    credentials: CredentialStore | None = None,
    runner: CommandRunner | None = None,
    google_auth: AccessTokenProvider | None = None,
) -> dict[str, ToolAdapter]:
    """Every ENABLED tool adapter of tool-contract/2 whose namespace is configured.

    Args:
        config: defaults to `RealToolsConfig.from_env()`.
        transport: HTTP transport; defaults to `UrllibTransport()`.
        credentials: secret store; defaults to the macOS Keychain (`KeychainCredentialStore`).
        runner: command runner for the Keychain and the clipboard; defaults to
            `SubprocessRunner()`.
        google_auth: Google access-token provider; defaults to a
            `GoogleAccessTokenProvider` over `credentials`, shared by Calendar and Gmail.

    A namespace with no config (None) gets no tool adapters; so does the clipboard when
    the service is not bound to localhost (C14). Tools disabled in the registry
    (`ToolInfo.enabled=False`, e.g. `gmail.send_email`) are never built.
    """
    config = config if config is not None else RealToolsConfig.from_env()
    http: HttpTransport = transport if transport is not None else UrllibTransport()
    commands: CommandRunner = runner if runner is not None else SubprocessRunner()
    store: CredentialStore = (
        credentials
        if credentials is not None
        else KeychainCredentialStore(commands, service=config.keychain_service)
    )

    makers: list[Callable[[], ToolAdapter]] = []
    if config.notion is not None:
        notion = config.notion
        makers += [lambda cls=cls: cls(http, store, notion) for cls in _NOTION]
    if config.calendar is not None or config.gmail is not None:
        auth = google_auth if google_auth is not None else GoogleAccessTokenProvider(store, http)
        if config.calendar is not None:
            calendar = config.calendar
            makers += [lambda cls=cls: cls(http, auth, calendar) for cls in _CALENDAR]
        if config.gmail is not None:
            gmail = config.gmail
            makers += [lambda cls=cls: cls(http, auth, gmail) for cls in _GMAIL]
    if config.clipboard is not None and config.clipboard.is_localhost:
        clipboard = config.clipboard
        makers += [lambda cls=cls: cls(commands, clipboard) for cls in _CLIPBOARD]

    tool_adapters: dict[str, ToolAdapter] = {}
    for make in makers:
        tool_adapter = make()
        if not TOOL_INFO_V2[tool_adapter.name].enabled:
            continue
        if tool_adapter.name in tool_adapters:
            raise ValueError(f"duplicate tool adapter '{tool_adapter.name}'")
        tool_adapters[tool_adapter.name] = tool_adapter
    return tool_adapters
