"""`build_tool_adapters` and `RealToolsConfig.from_env`: right tool set, no I/O at construction."""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import pytest

from baymax.core.adapters.protocol import ToolAdapter
from baymax.core.tools.registry import TOOL_INFO_V2
from baymax.real_tools import RealToolsConfig, RealToolsConfigError, build_tool_adapters
from baymax.real_tools.config import (
    CalendarConfig,
    ClipboardConfig,
    GmailConfig,
    NotionConfig,
)
from baymax.real_tools.credentials import KeychainCredentialStore

from .fakes import FakeRunner, FakeTransport

ENABLED_V2 = {name for name, info in TOOL_INFO_V2.items() if info.enabled}

FULL = RealToolsConfig(
    notion=NotionConfig(data_source_id="ds-1"),
    calendar=CalendarConfig(calendar_id="primary", default_time_zone="Europe/London"),
    gmail=GmailConfig(sender="me@example.com"),
    clipboard=ClipboardConfig(service_host="127.0.0.1"),
)


class RecordingStore:
    def __init__(self) -> None:
        self.keys: list[str] = []

    async def get(self, key: str) -> str | None:
        self.keys.append(key)
        return None


def _build(config: RealToolsConfig = FULL, **kwargs) -> tuple[dict[str, ToolAdapter], tuple]:
    transport, runner, store = FakeTransport(), FakeRunner(), RecordingStore()
    built = build_tool_adapters(
        config, transport=transport, credentials=store, runner=runner, **kwargs
    )
    return built, (transport, runner, store)


def test_full_config_builds_every_enabled_v2_tool_and_nothing_else() -> None:
    built, _ = _build()
    assert set(built) == ENABLED_V2
    assert "gmail.send_email" not in built  # disabled in the registry
    for name, tool_adapter in built.items():
        assert tool_adapter.name == name
        assert tool_adapter.requires_verification == TOOL_INFO_V2[name].requires_verification


def test_construction_does_no_network_keychain_or_command_io() -> None:
    _, (transport, runner, store) = _build()
    assert transport.requests == []
    assert runner.calls == []
    assert store.keys == []


def test_default_credential_store_is_the_keychain_and_is_not_touched() -> None:
    runner = FakeRunner()  # raises on any command: the Keychain read would be one
    built = build_tool_adapters(FULL, transport=FakeTransport(), runner=runner)
    assert runner.calls == []
    notion = built["notion.create_task"]
    assert isinstance(getattr(notion, "_credentials"), KeychainCredentialStore)


def test_unconfigured_namespaces_get_no_tool_adapters() -> None:
    built, _ = _build(RealToolsConfig(notion=None, gmail=None))
    namespaces = {name.split(".", 1)[0] for name in built}
    assert namespaces == {"calendar", "clipboard"}


def test_clipboard_skipped_when_service_not_on_localhost() -> None:
    config = RealToolsConfig(clipboard=ClipboardConfig(service_host="0.0.0.0"))
    built, _ = _build(config)
    assert not any(name.startswith("clipboard.") for name in built)


def test_calendar_and_gmail_share_one_google_token_provider() -> None:
    built, _ = _build()
    auths = {
        id(getattr(getattr(built[name], "_google"), "_auth"))
        for name in ("calendar.create_event", "gmail.create_draft", "gmail.find_contact")
    }
    assert len(auths) == 1


# ---- RealToolsConfig.from_env -------------------------------------------------------


class RecordingEnv(Mapping[str, str]):
    def __init__(self, values: dict[str, str]) -> None:
        self._values = values
        self.read: list[str] = []

    def __getitem__(self, key: str) -> str:
        self.read.append(key)
        return self._values[key]

    def get(self, key, default=None):  # type: ignore[override]
        self.read.append(key)
        return self._values.get(key, default)

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)


def test_from_env_empty_gives_calendar_and_local_clipboard_only() -> None:
    config = RealToolsConfig.from_env({})
    assert config.notion is None and config.gmail is None
    assert config.calendar == CalendarConfig()
    assert config.clipboard is not None and config.clipboard.is_localhost
    assert config.keychain_service == "baymax"


def test_from_env_reads_non_secret_values() -> None:
    env = RecordingEnv(
        {
            "BAYMAX_NOTION_DATA_SOURCE_ID": "ds-9",
            "BAYMAX_NOTION_TITLE_PROPERTY": "Task",
            "BAYMAX_NOTION_STATUS_PROPERTY_TYPE": "select",
            "BAYMAX_NOTION_STATUS_DONE": "Complete",
            "BAYMAX_NOTION_DEFAULT_PARENT_PAGE_ID": "page-1",
            "BAYMAX_NOTION_PAGE_PROPERTIES": '{"Priority": "select"}',
            "BAYMAX_CALENDAR_ID": "work@example.com",
            "BAYMAX_DEFAULT_TIME_ZONE": "Europe/London",
            "BAYMAX_GMAIL_SENDER": "me@example.com",
            "BAYMAX_SERVICE_HOST": "localhost",
            "BAYMAX_KEYCHAIN_SERVICE": "baymax-dev",
            "BAYMAX_NOTION_TOKEN": "must-not-be-read",
        }
    )
    config = RealToolsConfig.from_env(env)
    assert config.notion is not None
    assert config.notion.data_source_id == "ds-9"
    assert config.notion.title_property == "Task"
    assert config.notion.status_property_type == "select"
    assert dict(config.notion.status_map) == {"open": "Not started", "done": "Complete"}
    assert config.notion.default_parent_page_id == "page-1"
    assert dict(config.notion.page_properties) == {"Priority": "select"}
    assert config.calendar == CalendarConfig("work@example.com", "Europe/London")
    assert config.gmail == GmailConfig(sender="me@example.com")
    assert config.clipboard == ClipboardConfig(service_host="localhost")
    assert config.keychain_service == "baymax-dev"
    assert not [k for k in env.read if "TOKEN" in k or "SECRET" in k]


@pytest.mark.parametrize(
    ("env", "names"),
    [
        ({"BAYMAX_DEFAULT_TIME_ZONE": "Not/AZone"}, "Calendar"),
        ({"BAYMAX_GMAIL_SENDER": "not-an-address"}, "Gmail"),
        (
            {"BAYMAX_NOTION_DATA_SOURCE_ID": "ds", "BAYMAX_NOTION_PAGE_PROPERTIES": "[1]"},
            "NOTION_PAGE_PROPERTIES",
        ),
        (
            {
                "BAYMAX_NOTION_DATA_SOURCE_ID": "ds",
                "BAYMAX_NOTION_PAGE_PROPERTIES": '{"X": "file"}',
            },
            "Notion",
        ),
    ],
)
def test_from_env_rejects_malformed_values(env: dict[str, str], names: str) -> None:
    with pytest.raises(RealToolsConfigError, match=names):
        RealToolsConfig.from_env(env)


def test_build_with_no_config_reads_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BAYMAX_GMAIL_SENDER", "me@example.com")
    monkeypatch.delenv("BAYMAX_NOTION_DATA_SOURCE_ID", raising=False)
    built = build_tool_adapters(transport=FakeTransport(), runner=FakeRunner())
    assert "gmail.create_draft" in built
    assert not any(name.startswith("notion.") for name in built)


def test_contract_harness_live_loader_gets_tool_adapters(monkeypatch: pytest.MonkeyPatch) -> None:
    """The HAVE_LIVE_APIS=1 path of tests/contract/harness.py, minus any live call."""
    from tests.contract.harness import load_live_tool_adapters

    monkeypatch.setenv("BAYMAX_NOTION_DATA_SOURCE_ID", "ds-1")
    monkeypatch.setenv("BAYMAX_GMAIL_SENDER", "me@example.com")
    monkeypatch.setenv("BAYMAX_SERVICE_HOST", "127.0.0.1")
    loaded = load_live_tool_adapters()
    assert all(isinstance(a, ToolAdapter) for a in loaded)
    assert {a.name for a in loaded} == ENABLED_V2
