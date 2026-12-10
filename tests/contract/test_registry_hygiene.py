"""Registry-level contract facts. No subject needed: these read the registry and the docs.

Covers: registry <-> docs agreement, no config-only values in model-facing schemas, and the
declared reversibility / gating of each tool (docs/OWNERSHIP.md rule 3: schemas and docs only).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from baymax.core.tools.registry import gate_required, get_contract

DOCS = Path(__file__).resolve().parents[2] / "docs"
DOC_FOR_VERSION = {"1": DOCS / "TOOLS.md", "2": DOCS / "TOOLS_V2.md"}
VERSIONS = ["1", "2"]

# TOOL_CONTRACTS_V2 C11: config only, never a model argument.
CONFIG_ONLY_PROPERTY_NAMES = {
    "data_source_id",
    "database_id",
    "notion_database_id",
    "calendar_id",
    "calendarid",
    "sender",
    "sender_address",
    "from",
    "from_address",
    "property_mapping",
    "property_map",
    "properties_mapping",
    "status_property",
    "title_property",
    "due_property",
}
# Values that would only appear in a schema if someone pasted config into it.
CONFIG_VALUE_PATTERNS = {
    "uuid": re.compile(r"[0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12}", re.I),
    "email address": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "google calendar host": re.compile(r"calendar\.google|googleapis|group\.calendar"),
    "notion host": re.compile(r"notion\.(so|site)"),
    "primary calendar id": re.compile(r"\bprimary\b", re.I),
}


def _documented_tools(version: str) -> set[str]:
    text = DOC_FOR_VERSION[version].read_text()
    return set(re.findall(r"^### `([a-z_]+\.[a-z_]+)`$", text, flags=re.M))


def _property_names(node: object) -> set[str]:
    """Every property name declared anywhere in a schema."""
    names: set[str] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "properties" and isinstance(value, dict):
                names.update(str(n) for n in value)
            names |= _property_names(value)
    elif isinstance(node, list):
        for item in node:
            names |= _property_names(item)
    return names


@pytest.mark.parametrize("version", VERSIONS)
def test_every_registry_tool_is_documented_and_every_documented_tool_exists(version: str) -> None:
    registry = set(get_contract(version).schemas)
    documented = _documented_tools(version)
    assert registry - documented == set(), (
        f"in registry, missing from docs: {registry - documented}"
    )
    assert documented - registry == set(), (
        f"in docs, missing from registry: {documented - registry}"
    )


@pytest.mark.parametrize("version", VERSIONS)
def test_every_tool_has_exactly_one_info_entry(version: str) -> None:
    contract = get_contract(version)
    assert set(contract.info) == set(contract.schemas)


@pytest.mark.parametrize("version", VERSIONS)
def test_no_config_only_value_in_any_schema(version: str) -> None:
    for tool, schema in get_contract(version).schemas.items():
        banned = {n.lower() for n in _property_names(schema)} & CONFIG_ONLY_PROPERTY_NAMES
        assert not banned, f"{tool}: config-only property in schema: {banned}"
        text = json.dumps(schema)
        for label, pattern in CONFIG_VALUE_PATTERNS.items():
            assert not pattern.search(text), f"{tool}: schema contains a {label}"


@pytest.mark.parametrize("version", VERSIONS)
def test_every_schema_is_closed_object(version: str) -> None:
    """The model may not pass arguments the contract does not name."""
    for tool, schema in get_contract(version).schemas.items():
        assert schema["type"] == "object", tool
        assert schema["additionalProperties"] is False, tool


@pytest.mark.parametrize("version", VERSIONS)
def test_creates_and_updates_are_reversible_and_send_is_not(version: str) -> None:
    for tool, info in get_contract(version).info.items():
        if info.kind in ("create", "update"):
            assert info.reversible, f"{tool}: {info.kind} tools must be undoable by `undo`"
        if info.kind == "send":
            assert not info.reversible, f"{tool}: a sent email cannot be unsent"


def test_v1_send_email_is_enabled() -> None:
    """v1 is frozen: the fakes send, and the closeout results rely on it."""
    assert get_contract("1").info["gmail.send_email"].enabled


def test_v2_send_email_is_disabled_and_requires_confirmation() -> None:
    contract = get_contract("2")
    info = contract.info["gmail.send_email"]
    assert info.enabled is False
    assert info.requires_verification is True
    assert info.reversible is False
    assert "gmail.send_email" not in contract.enabled_tools()


def test_v2_gated_tools_are_irreversible_writes_and_deletes() -> None:
    """D2: an irreversible write is gated. Owner decision 9: every delete/trash tool is gated
    regardless of reversibility. Nothing else needs the gate."""
    for tool, info in get_contract("2").info.items():
        expected = info.kind == "delete" or (info.kind != "read" and not info.reversible)
        assert info.requires_verification == expected, tool
        assert info.requires_verification == gate_required(info.kind, info.reversible), tool


def test_v2_delete_and_trash_verbs_are_delete_kind() -> None:
    for tool, info in get_contract("2").info.items():
        verb = tool.split(".", 1)[1]
        if verb.startswith(("delete", "trash")):
            assert info.kind == "delete", tool


def test_v2_time_zone_is_optional_everywhere() -> None:
    """Owner decision 3: the tool adapter falls back to the user's zone, then config."""
    for tool, schema in get_contract("2").schemas.items():
        assert "time_zone" not in schema.get("required", []), tool
        assert "dependentRequired" not in schema, tool
