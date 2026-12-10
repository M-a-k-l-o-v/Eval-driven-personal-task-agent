"""Tool-contract registry tests. Built from the tool schemas only, not from scenarios/results."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from baymax.core.contracts import TOOL_NAME_PATTERN
from baymax.core.meta_tools import meta_tool_specs
from baymax.core.tools.registry import (
    CONTRACT_V1_VERSION,
    CONTRACT_V2_VERSION,
    TOOL_CONTRACT_V1,
    TOOL_CONTRACT_V2,
    get_contract,
)

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
ALL_CONTRACTS = [("1", TOOL_CONTRACT_V1), ("2", TOOL_CONTRACT_V2)]


def _dump(obj: object) -> str:
    # No sort_keys: key order feeds the prompt/training format.
    return json.dumps(obj, indent=2) + "\n"


def test_v1_matches_snapshot_including_key_order() -> None:
    snapshot = (FIXTURES / "tool_contract_v1.json").read_text()
    assert _dump(TOOL_CONTRACT_V1) == snapshot


def test_v1_meta_tools_match_snapshot_and_default() -> None:
    snapshot = (FIXTURES / "meta_tools_v1.json").read_text()
    assert _dump(meta_tool_specs()) == snapshot
    assert _dump(get_contract("tool-contract/1").meta_tool_specs()) == snapshot


def test_fake_tool_schemas_is_v1_reexport() -> None:
    from baymax.eval.agent_runner import FAKE_TOOL_SCHEMAS

    assert _dump(FAKE_TOOL_SCHEMAS) == _dump(TOOL_CONTRACT_V1)


def test_version_strings() -> None:
    assert CONTRACT_V1_VERSION == "tool-contract/1"
    assert CONTRACT_V2_VERSION == "tool-contract/2"
    assert get_contract("tool-contract/2").version == "tool-contract/2"
    assert get_contract("1").version == "tool-contract/1"
    with pytest.raises(ValueError):
        get_contract("tool-contract/3")


def test_get_contract_returns_copies() -> None:
    contract = get_contract("2")
    contract.schemas["calendar.create_event"]["required"].append("x")
    assert "x" not in TOOL_CONTRACT_V2["calendar.create_event"]["required"]


@pytest.mark.parametrize(("version", "contract"), ALL_CONTRACTS)
def test_tool_names_are_lowercase_namespaced(version: str, contract: dict) -> None:
    for name in contract:
        assert re.fullmatch(TOOL_NAME_PATTERN, name), name


@pytest.mark.parametrize(("version", "contract"), ALL_CONTRACTS)
def test_required_fields_exist_in_properties(version: str, contract: dict) -> None:
    for name, schema in contract.items():
        assert set(schema.get("required", [])) <= set(schema["properties"]), name
        for key, deps in schema.get("dependentRequired", {}).items():
            assert key in schema["properties"], name
            assert set(deps) <= set(schema["properties"]), name


@pytest.mark.parametrize(("version", "contract"), ALL_CONTRACTS)
def test_schemas_are_valid_draft_2020_12_and_closed(version: str, contract: dict) -> None:
    for name, schema in contract.items():
        Draft202012Validator.check_schema(schema)
        assert schema["type"] == "object", name
        assert schema["additionalProperties"] is False, name


@pytest.mark.parametrize(("version", "contract"), ALL_CONTRACTS)
def test_info_covers_exactly_the_schemas(version: str, contract: dict) -> None:
    assert set(get_contract(version).info) == set(contract)


def test_v2_tool_set() -> None:
    assert set(TOOL_CONTRACT_V2) == {
        "calendar.create_event",
        "calendar.update_event",
        "calendar.list_events",
        "notion.create_task",
        "notion.update_task",
        "notion.query_tasks",
        "notion.search",
        "notion.get_page",
        "notion.get_page_content",
        "notion.create_page",
        "notion.update_page",
        "notion.append_content",
        "notion.trash_page",
        "notion.restore_page",
        "notion.add_comment",
        "notion.list_comments",
        "calendar.delete_event",
        "gmail.find_contact",
        "gmail.create_draft",
        "gmail.send_email",
        "gmail.delete_draft",
        "clipboard.read",
        "clipboard.write",
    }
    assert "gmail.search_messages" not in TOOL_CONTRACT_V2


def test_v2_delete_tools_are_always_gated() -> None:
    """Owner decision 9: every delete/trash tool requires verification, reversible or not."""
    info = get_contract("2").info
    deletes = {n for n, i in info.items() if i.kind == "delete"}
    assert {"calendar.delete_event", "gmail.delete_draft", "notion.trash_page"} <= deletes
    assert info["notion.trash_page"].reversible  # restorable, and still gated
    for name in TOOL_CONTRACT_V2:
        if "delete" in name or "trash" in name or "cancel" in name:
            assert name in deletes, name
    for name in deletes:
        assert info[name].requires_verification, name
        assert info[name].enabled, name


def test_v2_send_email_disabled_and_requires_verification() -> None:
    info = get_contract("2").info["gmail.send_email"]
    assert info.enabled is False
    assert info.requires_verification is True
    assert info.reversible is False
    assert "gmail.send_email" in TOOL_CONTRACT_V2
    assert "gmail.send_email" not in get_contract("2").enabled_tools()
    assert get_contract("1").info["gmail.send_email"].enabled is True


def test_v2_no_config_only_values_in_schemas() -> None:
    banned = {"calendar_id", "data_source_id", "database_id", "sender", "from", "property_map"}
    for name, schema in TOOL_CONTRACT_V2.items():
        assert not banned & set(schema["properties"]), name


def test_v2_update_tools_require_ids() -> None:
    assert TOOL_CONTRACT_V2["calendar.update_event"]["required"] == ["event_id"]
    assert TOOL_CONTRACT_V2["notion.update_task"]["required"] == ["task_id"]


def test_v2_recipient_is_email_format() -> None:
    for tool in ("gmail.create_draft", "gmail.send_email"):
        assert TOOL_CONTRACT_V2[tool]["properties"]["recipient"]["format"] == "email"


def test_v2_read_tool_shapes() -> None:
    assert TOOL_CONTRACT_V2["calendar.list_events"]["required"] == ["time_min", "time_max"]
    assert "required" not in TOOL_CONTRACT_V2["notion.query_tasks"]
    assert TOOL_CONTRACT_V2["gmail.find_contact"]["required"] == ["name"]
    assert get_contract("2").info["calendar.list_events"].kind == "read"


def _validator(tool: str) -> Draft202012Validator:
    return Draft202012Validator(TOOL_CONTRACT_V2[tool], format_checker=FormatChecker())


def test_v2_create_event_accepts_offset_datetime_and_rejects_naive() -> None:
    v = _validator("calendar.create_event")
    good = {
        "title": "Standup",
        "start": "2026-12-14T15:00:00+00:00",
        "time_zone": "Europe/London",
        "duration_minutes": 30,
    }
    assert not list(v.iter_errors(good))
    assert not list(v.iter_errors({**good, "start": "2026-12-14T15:00:00Z"}))
    assert list(v.iter_errors({**good, "start": "2026-12-14T15:00:00"}))
    assert list(v.iter_errors({**good, "start": "2026-12-14"}))
    assert list(v.iter_errors({**good, "duration_minutes": 0}))
    missing_tz = {k: val for k, val in good.items() if k != "time_zone"}
    assert not list(v.iter_errors(missing_tz))  # optional: defaults to the user's zone


def test_v2_update_event_start_without_time_zone_is_valid() -> None:
    v = _validator("calendar.update_event")
    assert not list(v.iter_errors({"event_id": "e1", "title": "x"}))
    assert not list(v.iter_errors({"event_id": "e1", "start": "2026-12-14T15:00:00+00:00"}))
    assert "dependentRequired" not in TOOL_CONTRACT_V2["calendar.update_event"]


def test_v2_due_date_is_iso_date() -> None:
    v = _validator("notion.create_task")
    assert not list(v.iter_errors({"title": "t", "due_date": "2026-12-14"}))
    assert list(v.iter_errors({"title": "t", "due_date": "14/12/2026"}))
    assert list(v.iter_errors({"title": "t", "due_date": "tomorrow"}))


def test_v2_draft_recipient_must_be_email() -> None:
    v = _validator("gmail.create_draft")
    assert not list(v.iter_errors({"recipient": "a@example.com", "body": "hi"}))
    assert list(v.iter_errors({"recipient": "Sarah", "body": "hi"}))


def test_meta_tool_versions_differ_only_in_refuse_text() -> None:
    v1 = get_contract("1").meta_tool_specs()
    v2 = get_contract("2").meta_tool_specs()
    assert get_contract("1").meta_tools_version == "meta-tools/1"
    assert get_contract("2").meta_tools_version == "meta-tools/2"
    assert v1[0] == v2[0]
    assert "unsupported read/list/search" in v1[1]["description"]
    assert "unsupported read/list/search" not in v2[1]["description"]
    assert "listed read tools" in v2[1]["description"]
    assert v1[1]["parameters"] == v2[1]["parameters"]
    with pytest.raises(ValueError):
        meta_tool_specs("meta-tools/9")


def test_v2_notion_page_tools_take_no_config_values() -> None:
    """Data source id, property mapping and default parent come from config (decision 8)."""
    for name, schema in TOOL_CONTRACT_V2.items():
        if name.startswith("notion."):
            props = set(schema["properties"])
            assert not props & {"data_source_id", "database_id", "parent", "property_map"}, name
    assert "parent_page_id" not in TOOL_CONTRACT_V2["notion.create_page"]["required"]


def test_v2_notion_limits() -> None:
    v = _validator("notion.get_page_content")
    assert not list(v.iter_errors({"page_id": "p", "max_blocks": 100}))
    assert list(v.iter_errors({"page_id": "p", "max_blocks": 101}))
    v = _validator("notion.append_content")
    assert not list(v.iter_errors({"page_id": "p", "content": ["a"] * 100}))
    assert list(v.iter_errors({"page_id": "p", "content": ["a"] * 101}))
    assert list(v.iter_errors({"page_id": "p", "content": []}))
    v = _validator("notion.search")
    assert list(v.iter_errors({"query": "x", "filter": "database"}))  # 2025-09-03 name
    v = _validator("notion.update_page")
    assert not list(v.iter_errors({"page_id": "p", "properties": {"Done": True, "Est": 3}}))
    assert list(v.iter_errors({"page_id": "p", "properties": {"Tags": ["a"]}}))
    info = get_contract("2").info
    assert info["notion.add_comment"].requires_verification  # irreversible on 2025-09-03
