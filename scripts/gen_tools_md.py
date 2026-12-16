"""Generate docs/TOOLS*.md from the schema registry.

Usage:
    uv run python scripts/gen_tools_md.py 1 > docs/TOOLS.md
    uv run python scripts/gen_tools_md.py 2 > docs/TOOLS_V2.md
    uv run python scripts/gen_tools_md.py 1 --check docs/TOOLS.md   # exit 1 if stale
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from baymax.core.tools.registry import ToolContract, get_contract

NAMESPACES = ("calendar", "notion", "gmail", "clipboard")

# Facts about the v1 fake tool adapters that are not part of the schemas. Static on purpose.
V1_NOTES = """## Notes on the v1 fake tool adapters

- `calendar.create_event` returns `data.event_id`, format `evt_fake_calendar_###`.
  `calendar.update_event` fails if `event_id` is not in state and re-validates the whole event.
- `notion.create_task` returns `data.task_id`, format `task_fake_notion_###`; `status` defaults
  to `open`. `notion.update_task` fails if `task_id` is not in state.
- `gmail.create_draft` returns `draft_fake_gmail_###` and does not add to `sent_emails`.
  `gmail.send_email` returns `email_fake_gmail_###` and does not add to `gmail_drafts`.
  The recipient must be an email address, enforced by the fake tool adapter, not the schema.
  In v1 every fake is reversible, so the ADR 0009 verification gate never triggers.
- Only `clipboard.read` reads state. Calendar, Notion and Gmail have no read, list, search,
  delete or cancel tools, so `refuse_request` (meta-tools/1) is specified to cover
  "unsupported read/list/search".
- State keys: `calendar_events`, `notion_tasks`, `gmail_contacts`, `gmail_messages`,
  `gmail_drafts`, `sent_emails`, `clipboard`.
- `Validator.validate_tool_call` does not enforce the schemas yet (the `tool_schemas` branch is
  a `pass`). Bad arguments are caught by the fake tool adapters' typed signatures and Pydantic
  models, which return `invalid arguments for <tool>` or `validation failed for <tool>`.
- Date and time formats for `start_date`, `start_time` and `due_date` are not specified in v1.
"""


def _kind(prop: dict[str, Any]) -> str:
    kind = prop.get("type", "any")
    return " or ".join(kind) if isinstance(kind, list) else str(kind)


def _type_str(prop: dict[str, Any]) -> str:
    parts = [_kind(prop)]
    if "enum" in prop:
        parts = ["one of " + ", ".join(f"`{v}`" for v in prop["enum"])]
    if isinstance(prop.get("items"), dict):
        items = prop["items"]
        item = f"array of {_kind(items)}"
        if "maxLength" in items:
            item += f" (max length {items['maxLength']} each)"
        parts = [item]
    if isinstance(prop.get("additionalProperties"), dict):
        parts = [f"object of {_kind(prop['additionalProperties'])} values"]
    if "minimum" in prop:
        parts.append(f">= {prop['minimum']}")
    if "maximum" in prop:
        parts.append(f"<= {prop['maximum']}")
    if "minLength" in prop:
        parts.append(f"min length {prop['minLength']}")
    if "maxLength" in prop:
        parts.append(f"max length {prop['maxLength']}")
    if "minItems" in prop:
        parts.append(f"{prop['minItems']} to {prop.get('maxItems', 'any')} items")
    if "format" in prop:
        parts.append(f"format `{prop['format']}`")
    if "description" in prop:
        parts.append(prop["description"])
    return ", ".join(parts)


def _tool_section(name: str, contract: ToolContract) -> list[str]:
    schema = contract.schemas[name]
    info = contract.info[name]
    flags = [f"kind: {info.kind}"]
    if not info.enabled:
        flags.append("DISABLED (`enabled=False`)")
    if info.requires_verification:
        flags.append("requires verification")
    if info.kind != "read":
        flags.append("reversible" if info.reversible else "NOT reversible")
    if info.limits:
        flags.append(info.limits)
    lines = [f"### `{name}`", "", info.summary, "", "Flags: " + "; ".join(flags) + ".", ""]
    props: dict[str, Any] = schema["properties"]
    if not props:
        lines += ["No arguments.", ""]
        return lines
    required = set(schema.get("required", []))
    lines += ["| Arg | Type | Required |", "|---|---|---|"]
    for arg, prop in props.items():
        lines.append(f"| {arg} | {_type_str(prop)} | {'yes' if arg in required else 'no'} |")
    lines.append("")
    for key, deps in schema.get("dependentRequired", {}).items():
        lines += [f"If `{key}` is given, also required: {', '.join(f'`{d}`' for d in deps)}.", ""]
    return lines


def render(version: str) -> str:
    contract = get_contract(version)
    num = contract.version.rsplit("/", 1)[1]
    draft = num == "2"
    title = f"# BAYMAX tool list ({contract.version}"
    title += ", accepted)" if draft else ", frozen, fake tool adapters)"
    out = [title, ""]
    if draft:
        out += [
            "> **Accepted** (ADR 0013) and implemented by the real tool adapters. The fake tool "
            "adapters, training data and eval scenarios are not on this contract yet. A schema "
            "change needs both owners' approval (docs/OWNERSHIP.md). Closeout results (73/150) "
            "were on `tool-contract/1`",
            "> and are never compared directly with results on this contract.",
            "",
        ]
    out += [
        "<!-- GENERATED by scripts/gen_tools_md.py. Do not edit by hand. -->",
        "",
        "Source of truth: `src/baymax/core/tools/registry.py` "
        f"(`TOOL_CONTRACT_V{num}`). This file is generated from it. If this file and the "
        "registry disagree, the registry wins; regenerate with `scripts/gen_tools_md.py`.",
        "",
        f"Meta-tool text version: `{contract.meta_tools_version}` "
        "(`src/baymax/core/meta_tools.py`).",
        "",
    ]
    if not draft:
        out += [
            "Tool contract v1 is frozen: its content and key order feed the prompt and training "
            "format. `FAKE_TOOL_SCHEMAS` in `src/baymax/eval/agent_runner.py` re-exports it.",
            "The fake tool adapters (`src/baymax/tools/`) are in-memory; no real API calls. "
            "Every call returns `FakeToolResult(success, tool, error, data)`.",
            "",
        ]
    names = list(contract.schemas)
    enabled = contract.enabled_tools()
    out += [
        "## Summary",
        "",
        "| Namespace | Tools |",
        "|---|---|",
    ]
    for ns in NAMESPACES:
        tools = [f"`{n}`" for n in names if n.startswith(ns + ".")]
        if tools:
            out.append(f"| {ns} | {', '.join(tools)} |")
    reads = [n for n in names if contract.info[n].kind == "read"]
    gated = [n for n in names if contract.info[n].requires_verification]
    out += [
        "",
        f"{len(names)} tools ({len(enabled)} enabled), plus 2 meta-tools. "
        f"Read tools: {', '.join(f'`{n}`' for n in reads)}.",
        "",
    ]
    if gated:
        out += [
            f"Gated (the user must confirm first): {', '.join(f'`{n}`' for n in gated)}.",
            "",
        ]
    for ns in NAMESPACES:
        group = [n for n in names if n.startswith(ns + ".")]
        if not group:
            continue
        out += [f"## {ns}", ""]
        for n in group:
            out += _tool_section(n, contract)
    if not draft:
        out += [V1_NOTES]
    out += ["## Meta-tools", "", "| Tool | Args | Description |", "|---|---|---|"]
    for spec in contract.meta_tool_specs():
        arg = next(iter(spec["parameters"]["properties"]))
        out.append(f"| `{spec['name']}` | {arg}: string (required) | {spec['description']} |")
    out.append("")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="contract version: 1, 2, or tool-contract/N")
    parser.add_argument("--check", metavar="FILE", help="compare against FILE instead of printing")
    args = parser.parse_args()
    text = render(args.version)
    if args.check:
        with open(args.check) as fh:
            if fh.read() != text:
                print(f"{args.check} is stale; regenerate it", file=sys.stderr)
                return 1
        return 0
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
