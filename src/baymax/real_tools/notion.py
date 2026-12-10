"""Notion tool adapters: tasks in the configured data source, and pages (tool-contract/2).

Model-facing arguments only. The task data source id, property mapping, default parent page
and API version come from `NotionConfig`.

VERIFIED against developers.notion.com (2026-12):
- trash / restore a page: `PATCH /v1/pages/{id}` with `{"in_trash": true}` / `{"in_trash":
  false}`. `archived` is a deprecated alias before 2026-03-11 and rejected from 2026-03-11,
  so it is never sent;
- search: `POST /v1/search`, filter `{"property": "object", "value": "page" | "data_source"}`
  (2025-09-03 replaced "database" with "data_source"); page and data source results both
  carry `url`; a data source's title is a top-level rich-text array;
- pages are created with parent `{"type": "data_source_id", "data_source_id": ...}`;
- `DELETE /v1/blocks/{id}` moves a block to the trash (used to undo `append_content`);
- `DELETE /v1/comments/{id}` is documented for Notion-Version 2026-03-11 only, so on
  2025-09-03 a comment cannot be removed: `notion.add_comment` is irreversible and gated.

NOT VERIFIED (written from memory; check before relying on them):
- `POST /v1/data_sources/{id}/query` body `{"page_size", "filter": {"and": [...]}}` and the
  status / select / date / title filter shapes;
- `GET /v1/pages/{id}`: `properties.<name>.type` is present on every property, the title
  property has type "title", and `parent.data_source_id` is set for pages in a data source;
- `POST /v1/pages` with parent `{"type": "page_id", "page_id": ...}`, `properties.title`, and
  `children` (paragraph blocks) in the same request;
- `PATCH /v1/pages/{id}` body `{"properties": {...}}` value shapes for rich_text, number,
  checkbox, select, status, date, url, email, phone_number;
- `GET /v1/blocks/{id}/children?page_size=N` (max 100) returns `results` + `has_more`, and a
  block's text is at `<block>.<type>.rich_text`;
- `PATCH /v1/blocks/{id}/children` body `{"children": [...]}` returns the new top-level
  blocks in `results` (their ids are what `append_content` undo deletes);
- `POST /v1/comments` body `{"parent": {"page_id": ...}, "rich_text": [...]}` returns the
  comment `id`; `GET /v1/comments?block_id=...&page_size=N` returns `results` + `has_more`;
- `page_size` maximum of 100 for search.

Notion has no deduplication key, so every write has `idempotent=False` (D1): the
dispatcher never auto-retries a Notion write.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime
from typing import Any
from urllib.parse import urlencode

from baymax.core.adapters.protocol import ToolContext
from baymax.core.contracts import ActionLogEntry, ErrorType, ToolCallResult
from baymax.real_tools.base import (
    RealToolAdapter,
    ToolFailure,
    argument_failure,
    http_failure,
    notion_error_code,
    path_segment,
)
from baymax.real_tools.config import NotionConfig
from baymax.real_tools.credentials import KEY_NOTION_TOKEN, CredentialStore, require_credential
from baymax.real_tools.transport import HttpResponse, HttpTransport

NOTION_BASE = "https://api.notion.com/v1"
PROVIDER = "notion"
MAX_QUERY_RESULTS = 20
MAX_SEARCH_RESULTS = 20
MAX_COMMENTS = 20
DEFAULT_MAX_BLOCKS = 50


class _NotionAdapter(RealToolAdapter):
    def __init__(
        self,
        name: str,
        transport: HttpTransport,
        credentials: CredentialStore,
        config: NotionConfig,
        *,
        timeout_s: float = 10.0,
    ) -> None:
        super().__init__(name, timeout_s=timeout_s, idempotent=False)
        self._transport = transport
        self._credentials = credentials
        self._config = config

    async def _call(self, method: str, path: str, body: Any = None) -> HttpResponse:
        token = await require_credential(self._credentials, KEY_NOTION_TOKEN)
        headers = {
            "Authorization": f"Bearer {token}",
            "Notion-Version": self._config.api_version,
            "Accept": "application/json",
        }
        if body is not None:
            headers["Content-Type"] = "application/json"
        return await self._transport.request(method, f"{NOTION_BASE}{path}", headers, body)

    async def _set_trashed(self, page_id: str, trashed: bool) -> None:
        """Trash or restore a page (`in_trash`, never the deprecated `archived`)."""
        resp = await self._call("PATCH", f"/pages/{path_segment(page_id)}", {"in_trash": trashed})
        self._check(resp)

    @staticmethod
    def _check(resp: HttpResponse) -> None:
        if resp.status != 200:
            raise http_failure(PROVIDER, resp, code=notion_error_code(resp))

    # -- property builders / readers ---------------------------------------

    def _title_prop(self, title: str) -> dict[str, Any]:
        content = [{"text": {"content": title}}] if title else []
        return {self._config.title_property: {"title": content}}

    def _status_prop(self, option_name: str | None) -> dict[str, Any]:
        kind = self._config.status_property_type
        value = {"name": option_name} if option_name is not None else None
        return {self._config.status_property: {kind: value}}

    def _due_prop(self, due: str | None) -> dict[str, Any]:
        value = {"start": due} if due is not None else None
        return {self._config.due_date_property: {"date": value}}

    def _read_task(self, page: Any) -> dict[str, Any]:
        """Normalise a page to {title, status (option name), due_date}."""
        props = page.get("properties", {}) if isinstance(page, dict) else {}
        cfg = self._config
        title_items = (props.get(cfg.title_property) or {}).get("title") or []
        title = "".join(str(i.get("plain_text", "")) for i in title_items if isinstance(i, dict))
        status_obj = (props.get(cfg.status_property) or {}).get(cfg.status_property_type)
        status = status_obj.get("name") if isinstance(status_obj, dict) else None
        date_obj = (props.get(cfg.due_date_property) or {}).get("date")
        due = date_obj.get("start") if isinstance(date_obj, dict) else None
        return {"title": title, "status": status, "due_date": due}

    def _model_status(self, option_name: str | None) -> str | None:
        for model_value, option in self._config.status_map.items():
            if option == option_name:
                return model_value
        return option_name  # unmapped option: report it as is


class NotionCreateTask(_NotionAdapter):
    def __init__(
        self,
        transport: HttpTransport,
        credentials: CredentialStore,
        config: NotionConfig,
        *,
        timeout_s: float = 10.0,
    ) -> None:
        super().__init__("notion.create_task", transport, credentials, config, timeout_s=timeout_s)

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        properties = self._title_prop(args["title"])
        if "due_date" in args:
            properties.update(self._due_prop(args["due_date"]))
        if "status" in args:
            properties.update(self._status_prop(self._config.status_map[args["status"]]))
        body = {
            "parent": {"type": "data_source_id", "data_source_id": self._config.data_source_id},
            "properties": properties,
        }
        resp = await self._call("POST", "/pages", body)
        self._check(resp)
        page_id = resp.json.get("id") if isinstance(resp.json, dict) else None
        if not isinstance(page_id, str):
            raise ToolFailure("notion returned no page id", ErrorType.TOOL_EXECUTION_ERROR)
        return self._ok({"task_id": page_id}, page_id)

    async def _undo(self, entry: ActionLogEntry) -> None:
        page_id = entry.result.external_id
        if not page_id:
            raise ToolFailure("no page id to trash", ErrorType.ARGUMENT_TYPE_ERROR)
        await self._set_trashed(page_id, True)


class NotionUpdateTask(_NotionAdapter):
    def __init__(
        self,
        transport: HttpTransport,
        credentials: CredentialStore,
        config: NotionConfig,
        *,
        timeout_s: float = 15.0,
    ) -> None:
        super().__init__("notion.update_task", transport, credentials, config, timeout_s=timeout_s)

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        task_id: str = args["task_id"]
        if not any(k in args for k in ("title", "status", "due_date")):
            raise ToolFailure("no fields to update", ErrorType.ARGUMENT_TYPE_ERROR)
        path = f"/pages/{path_segment(task_id)}"
        got = await self._call("GET", path)
        self._check(got)
        page = got.json if isinstance(got.json, dict) else {}
        parent = page.get("parent")
        if isinstance(parent, dict) and parent.get("data_source_id") not in (
            None,
            self._config.data_source_id,
        ):
            raise ToolFailure("task is not in the configured data source", ErrorType.NOT_FOUND)
        current = self._read_task(page)

        properties: dict[str, Any] = {}
        prior: dict[str, Any] = {}
        if "title" in args:
            properties.update(self._title_prop(args["title"]))
            prior["title"] = current["title"]
        if "status" in args:
            properties.update(self._status_prop(self._config.status_map[args["status"]]))
            prior["status"] = current["status"]
        if "due_date" in args:
            properties.update(self._due_prop(args["due_date"]))
            prior["due_date"] = current["due_date"]
        resp = await self._call("PATCH", path, {"properties": properties})
        self._check(resp)
        return self._ok({"task_id": task_id, "prior": prior}, task_id)

    async def _undo(self, entry: ActionLogEntry) -> None:
        task_id = entry.result.external_id
        prior = entry.result.data.get("prior")
        if not task_id or not isinstance(prior, dict):
            raise ToolFailure("no prior state to restore", ErrorType.ARGUMENT_TYPE_ERROR)
        properties: dict[str, Any] = {}
        if "title" in prior:
            properties.update(self._title_prop(prior["title"] or ""))
        if "status" in prior:
            properties.update(self._status_prop(prior["status"]))
        if "due_date" in prior:
            properties.update(self._due_prop(prior["due_date"]))
        if not properties:
            return
        resp = await self._call(
            "PATCH", f"/pages/{path_segment(task_id)}", {"properties": properties}
        )
        self._check(resp)


class NotionQueryTasks(_NotionAdapter):
    def __init__(
        self,
        transport: HttpTransport,
        credentials: CredentialStore,
        config: NotionConfig,
        *,
        timeout_s: float = 10.0,
    ) -> None:
        super().__init__("notion.query_tasks", transport, credentials, config, timeout_s=timeout_s)

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        cfg = self._config
        filters: list[dict[str, Any]] = []
        if "status" in args:
            option = cfg.status_map[args["status"]]
            filters.append(
                {
                    "property": cfg.status_property,
                    cfg.status_property_type: {"equals": option},
                }
            )
        if "due_before" in args:
            filters.append(
                {"property": cfg.due_date_property, "date": {"before": args["due_before"]}}
            )
        if args.get("title_contains"):
            filters.append(
                {"property": cfg.title_property, "title": {"contains": args["title_contains"]}}
            )
        body: dict[str, Any] = {"page_size": MAX_QUERY_RESULTS}
        if filters:
            body["filter"] = {"and": filters}
        resp = await self._call(
            "POST", f"/data_sources/{path_segment(cfg.data_source_id)}/query", body
        )
        self._check(resp)
        results = resp.json.get("results", []) if isinstance(resp.json, dict) else []
        pages = [p for p in results if isinstance(p, dict)]
        tasks = []
        for page in pages[:MAX_QUERY_RESULTS]:
            task = self._read_task(page)
            tasks.append(
                {
                    "id": page.get("id"),
                    "title": task["title"],
                    "status": self._model_status(task["status"]),
                    "due_date": task["due_date"],
                }
            )
        has_more = bool(resp.json.get("has_more")) if isinstance(resp.json, dict) else False
        return self._ok({"tasks": tasks, "truncated": has_more or len(pages) > MAX_QUERY_RESULTS})


# ---------------------------------------------------------------------------------------
# Pages (owner decision 8)
# ---------------------------------------------------------------------------------------


def plain_text(rich: Any) -> str:
    """Join the `plain_text` of a rich-text array."""
    if not isinstance(rich, list):
        return ""
    return "".join(str(i.get("plain_text", "")) for i in rich if isinstance(i, dict))


def plain_property_value(prop: Any) -> Any:
    """A Notion property object as a plain JSON value (str, number, bool, list or None)."""
    if not isinstance(prop, dict):
        return None
    kind = prop.get("type")
    value = prop.get(kind) if isinstance(kind, str) else None
    if kind in ("title", "rich_text"):
        return plain_text(value)
    if kind in ("number", "checkbox", "url", "email", "phone_number"):
        return value
    if kind in ("created_time", "last_edited_time"):
        return value if isinstance(value, str) else None
    if kind in ("select", "status"):
        return value.get("name") if isinstance(value, dict) else None
    if kind == "multi_select":
        return [o.get("name") for o in value or [] if isinstance(o, dict)]
    if kind == "date":
        if not isinstance(value, dict) or not value.get("start"):
            return None
        end = value.get("end")
        return f"{value['start']}/{end}" if end else value["start"]
    if kind in ("people", "created_by", "last_edited_by"):
        people = value if isinstance(value, list) else [value]
        names = [p.get("name") or p.get("id") for p in people if isinstance(p, dict)]
        return names if kind == "people" else (names[0] if names else None)
    if kind == "relation":
        return [r.get("id") for r in value or [] if isinstance(r, dict)]
    if kind == "formula" and isinstance(value, dict):
        inner = value.get("type")
        return value.get(inner) if isinstance(inner, str) else None
    if kind == "unique_id" and isinstance(value, dict):
        prefix, number = value.get("prefix"), value.get("number")
        return f"{prefix}-{number}" if prefix else number
    return None


def page_title(page: Any) -> tuple[str | None, str]:
    """(title property name, title text) of a page."""
    props = page.get("properties") if isinstance(page, dict) else None
    for name, prop in (props or {}).items():
        if isinstance(prop, dict) and prop.get("type") == "title":
            return name, plain_text(prop.get("title"))
    return None, ""


def _rich(text: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": {"content": text}}]


def paragraph_blocks(paragraphs: list[str]) -> list[dict[str, Any]]:
    return [
        {"object": "block", "type": "paragraph", "paragraph": {"rich_text": _rich(p)}}
        for p in paragraphs
    ]


def _check_date(value: str) -> None:
    for part in value.split("/", 1):
        try:
            date.fromisoformat(part)
        except ValueError:
            try:
                datetime.fromisoformat(part)
            except ValueError:
                raise argument_failure("a date property needs an ISO date") from None


def encode_property(kind: str, value: Any) -> dict[str, Any]:
    """A plain value as a Notion property value of `kind`. None clears it (used by undo)."""
    if kind == "checkbox":
        if not isinstance(value, bool):
            raise argument_failure("a checkbox property needs true or false")
        return {"checkbox": value}
    if kind == "number":
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise argument_failure("a number property needs a number")
        return {"number": value}
    if value is not None and not isinstance(value, str):
        raise argument_failure(f"a {kind} property needs text")
    if kind == "rich_text":
        return {"rich_text": _rich(value) if value else []}
    if kind in ("select", "status"):
        return {kind: {"name": value} if value else None}
    if kind == "date":
        if not value:
            return {"date": None}
        _check_date(value)
        start, _, end = value.partition("/")
        return {"date": {"start": start, "end": end} if end else {"start": start}}
    if kind in ("url", "email", "phone_number"):
        return {kind: value or None}
    raise argument_failure("property type is not supported")  # config validation prevents it


class _NotionPageAdapter(_NotionAdapter):
    """Page tools share the page path and the GET / trash helpers."""

    @staticmethod
    def _page_path(page_id: str) -> str:
        return f"/pages/{path_segment(page_id)}"

    async def _get_page(self, page_id: str) -> dict[str, Any]:
        resp = await self._call("GET", self._page_path(page_id))
        self._check(resp)
        return resp.json if isinstance(resp.json, dict) else {}

    @staticmethod
    def _results(resp: HttpResponse) -> tuple[list[dict[str, Any]], bool]:
        body = resp.json if isinstance(resp.json, dict) else {}
        results = [r for r in body.get("results") or [] if isinstance(r, dict)]
        return results, bool(body.get("has_more"))

    @staticmethod
    def _page_id_of(entry: ActionLogEntry) -> str:
        page_id = entry.result.external_id
        if not page_id:
            raise ToolFailure("no page id in the logged result", ErrorType.ARGUMENT_TYPE_ERROR)
        return page_id


class NotionSearch(_NotionPageAdapter):
    def __init__(
        self,
        transport: HttpTransport,
        credentials: CredentialStore,
        config: NotionConfig,
        *,
        timeout_s: float = 10.0,
    ) -> None:
        super().__init__("notion.search", transport, credentials, config, timeout_s=timeout_s)

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        body: dict[str, Any] = {"query": args["query"], "page_size": MAX_SEARCH_RESULTS}
        if "filter" in args:
            body["filter"] = {"property": "object", "value": args["filter"]}
        resp = await self._call("POST", "/search", body)
        self._check(resp)
        results, has_more = self._results(resp)
        found = []
        for item in results[:MAX_SEARCH_RESULTS]:
            kind = item.get("object")
            title = plain_text(item.get("title")) if kind == "data_source" else page_title(item)[1]
            found.append(
                {"id": item.get("id"), "title": title, "type": kind, "url": item.get("url")}
            )
        truncated = has_more or len(results) > MAX_SEARCH_RESULTS
        return self._ok({"results": found, "truncated": truncated})


class NotionGetPage(_NotionPageAdapter):
    def __init__(
        self,
        transport: HttpTransport,
        credentials: CredentialStore,
        config: NotionConfig,
        *,
        timeout_s: float = 10.0,
    ) -> None:
        super().__init__("notion.get_page", transport, credentials, config, timeout_s=timeout_s)

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        page = await self._get_page(args["page_id"])
        title_name, title = page_title(page)
        props = {
            name: plain_property_value(prop)
            for name, prop in (page.get("properties") or {}).items()
            if name != title_name
        }
        data = {
            "page_id": page.get("id", args["page_id"]),
            "title": title,
            "properties": props,
            "url": page.get("url"),
            "in_trash": bool(page.get("in_trash")),
        }
        return self._ok(data)


class NotionGetPageContent(_NotionPageAdapter):
    def __init__(
        self,
        transport: HttpTransport,
        credentials: CredentialStore,
        config: NotionConfig,
        *,
        timeout_s: float = 15.0,
    ) -> None:
        super().__init__(
            "notion.get_page_content", transport, credentials, config, timeout_s=timeout_s
        )

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        limit: int = args.get("max_blocks", DEFAULT_MAX_BLOCKS)
        query = urlencode({"page_size": limit})
        resp = await self._call("GET", f"/blocks/{path_segment(args['page_id'])}/children?{query}")
        self._check(resp)
        blocks, has_more = self._results(resp)
        lines = [_block_text(b) for b in blocks[:limit]]
        return self._ok(
            {
                "page_id": args["page_id"],
                "text": "\n".join(lines),
                "blocks": len(lines),
                "truncated": has_more or len(blocks) > limit,
            }
        )


_LIST_PREFIX = {"bulleted_list_item": "- ", "numbered_list_item": "1. ", "quote": "> "}


def _block_text(block: dict[str, Any]) -> str:
    """Plain text of one block (top level only; children are not fetched)."""
    kind = block.get("type")
    if not isinstance(kind, str):
        return ""
    value = block.get(kind)
    if not isinstance(value, dict):
        return ""
    if kind in ("child_page", "child_database"):
        return str(value.get("title", ""))
    text = plain_text(value.get("rich_text"))
    if kind == "to_do":
        return ("[x] " if value.get("checked") else "[ ] ") + text
    return _LIST_PREFIX.get(kind, "") + text


class NotionCreatePage(_NotionPageAdapter):
    def __init__(
        self,
        transport: HttpTransport,
        credentials: CredentialStore,
        config: NotionConfig,
        *,
        timeout_s: float = 15.0,
    ) -> None:
        super().__init__("notion.create_page", transport, credentials, config, timeout_s=timeout_s)

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        parent = args.get("parent_page_id") or self._config.default_parent_page_id
        if not parent:
            raise argument_failure("no parent_page_id given and no default parent configured")
        body: dict[str, Any] = {
            "parent": {"type": "page_id", "page_id": parent},
            "properties": {"title": {"title": _rich(args["title"])}},
        }
        if args.get("content"):
            body["children"] = paragraph_blocks(args["content"])
        resp = await self._call("POST", "/pages", body)
        self._check(resp)
        page = resp.json if isinstance(resp.json, dict) else {}
        page_id = page.get("id")
        if not isinstance(page_id, str):
            raise ToolFailure("notion returned no page id", ErrorType.TOOL_EXECUTION_ERROR)
        return self._ok({"page_id": page_id, "url": page.get("url")}, page_id)

    async def _undo(self, entry: ActionLogEntry) -> None:
        await self._set_trashed(self._page_id_of(entry), True)


class NotionUpdatePage(_NotionPageAdapter):
    """`notion.update_page`: title and configured properties only; prior values kept for undo."""

    def __init__(
        self,
        transport: HttpTransport,
        credentials: CredentialStore,
        config: NotionConfig,
        *,
        timeout_s: float = 15.0,
    ) -> None:
        super().__init__("notion.update_page", transport, credentials, config, timeout_s=timeout_s)

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        page_id: str = args["page_id"]
        values: Mapping[str, Any] = args.get("properties") or {}
        if "title" not in args and not values:
            raise argument_failure("no fields to update")
        allowed = self._config.page_properties
        if any(name not in allowed for name in values):
            raise argument_failure("a property is not one the operator allows to be set")
        patch = {name: encode_property(allowed[name], v) for name, v in values.items()}

        page = await self._get_page(page_id)
        props = page.get("properties") or {}
        prior: dict[str, Any] = {}
        if "title" in args:
            title_name, old_title = page_title(page)
            if title_name is None:
                raise ToolFailure("page has no title property", ErrorType.TOOL_EXECUTION_ERROR)
            patch[title_name] = {"title": _rich(args["title"])}
            prior["title"] = {"name": title_name, "value": old_title}
        old_values: dict[str, Any] = {}
        for name in values:
            if name not in props:
                raise ToolFailure(f"page has no property '{name}'", ErrorType.NOT_FOUND)
            old_values[name] = plain_property_value(props[name])
        prior["properties"] = old_values

        resp = await self._call("PATCH", self._page_path(page_id), {"properties": patch})
        self._check(resp)
        return self._ok({"page_id": page_id, "prior": prior}, page_id)

    async def _undo(self, entry: ActionLogEntry) -> None:
        page_id = entry.result.external_id
        prior = entry.result.data.get("prior")
        if not page_id or not isinstance(prior, dict):
            raise ToolFailure("no prior state to restore", ErrorType.ARGUMENT_TYPE_ERROR)
        patch: dict[str, Any] = {}
        title = prior.get("title")
        if isinstance(title, dict):
            patch[title["name"]] = {"title": _rich(title["value"]) if title["value"] else []}
        for name, value in (prior.get("properties") or {}).items():
            patch[name] = encode_property(self._config.page_properties[name], value)
        if not patch:
            return
        resp = await self._call("PATCH", self._page_path(page_id), {"properties": patch})
        self._check(resp)


class NotionAppendContent(_NotionPageAdapter):
    """`notion.append_content`: undo moves the appended blocks to the trash."""

    def __init__(
        self,
        transport: HttpTransport,
        credentials: CredentialStore,
        config: NotionConfig,
        *,
        timeout_s: float = 15.0,
    ) -> None:
        super().__init__(
            "notion.append_content", transport, credentials, config, timeout_s=timeout_s
        )

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        page_id: str = args["page_id"]
        body = {"children": paragraph_blocks(args["content"])}
        resp = await self._call("PATCH", f"/blocks/{path_segment(page_id)}/children", body)
        self._check(resp)
        blocks, _ = self._results(resp)
        block_ids = [b["id"] for b in blocks if isinstance(b.get("id"), str)]
        return self._ok({"page_id": page_id, "block_ids": block_ids}, page_id)

    async def _undo(self, entry: ActionLogEntry) -> None:
        block_ids = entry.result.data.get("block_ids")
        if not isinstance(block_ids, list) or not block_ids:
            raise ToolFailure("no appended block ids to remove", ErrorType.ARGUMENT_TYPE_ERROR)
        for block_id in block_ids:
            resp = await self._call("DELETE", f"/blocks/{path_segment(str(block_id))}")
            if resp.status != 404:  # already gone is the state undo wants
                self._check(resp)


class NotionTrashPage(_NotionPageAdapter):
    """`notion.trash_page`: reversible (restore), but always gated (owner decision 9)."""

    confirmation_reason = (
        "This moves the page to Notion's trash. It can be restored from the "
        "trash until it is emptied."
    )

    def __init__(
        self,
        transport: HttpTransport,
        credentials: CredentialStore,
        config: NotionConfig,
        *,
        timeout_s: float = 10.0,
    ) -> None:
        super().__init__("notion.trash_page", transport, credentials, config, timeout_s=timeout_s)

    def summarize(self, args: dict[str, Any]) -> str:
        return f"Move Notion page {args.get('page_id', '?')} to the trash"

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        await self._set_trashed(args["page_id"], True)
        return self._ok({"page_id": args["page_id"]}, args["page_id"])

    async def _undo(self, entry: ActionLogEntry) -> None:
        await self._set_trashed(self._page_id_of(entry), False)


class NotionRestorePage(_NotionPageAdapter):
    def __init__(
        self,
        transport: HttpTransport,
        credentials: CredentialStore,
        config: NotionConfig,
        *,
        timeout_s: float = 10.0,
    ) -> None:
        super().__init__("notion.restore_page", transport, credentials, config, timeout_s=timeout_s)

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        await self._set_trashed(args["page_id"], False)
        return self._ok({"page_id": args["page_id"]}, args["page_id"])

    async def _undo(self, entry: ActionLogEntry) -> None:
        await self._set_trashed(self._page_id_of(entry), True)


class NotionAddComment(_NotionPageAdapter):
    """`notion.add_comment`: irreversible on 2025-09-03 (no delete endpoint), so gated (D2)."""

    confirmation_reason = (
        "Notion comments can't be deleted through the API version BAYMAX uses "
        "(2025-09-03), so once posted this comment can't be undone."
    )

    def __init__(
        self,
        transport: HttpTransport,
        credentials: CredentialStore,
        config: NotionConfig,
        *,
        timeout_s: float = 10.0,
    ) -> None:
        super().__init__("notion.add_comment", transport, credentials, config, timeout_s=timeout_s)

    def summarize(self, args: dict[str, Any]) -> str:
        text = args.get("text")
        size = len(text) if isinstance(text, str) else 0
        return f"Post a {size}-character comment on Notion page {args.get('page_id', '?')}"

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        body = {"parent": {"page_id": args["page_id"]}, "rich_text": _rich(args["text"])}
        resp = await self._call("POST", "/comments", body)
        self._check(resp)
        comment_id = resp.json.get("id") if isinstance(resp.json, dict) else None
        if not isinstance(comment_id, str):
            raise ToolFailure("notion returned no comment id", ErrorType.TOOL_EXECUTION_ERROR)
        return self._ok({"comment_id": comment_id}, comment_id)


class NotionListComments(_NotionPageAdapter):
    def __init__(
        self,
        transport: HttpTransport,
        credentials: CredentialStore,
        config: NotionConfig,
        *,
        timeout_s: float = 10.0,
    ) -> None:
        super().__init__(
            "notion.list_comments", transport, credentials, config, timeout_s=timeout_s
        )

    async def _execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolCallResult:
        query = urlencode({"block_id": args["page_id"], "page_size": MAX_COMMENTS})
        resp = await self._call("GET", f"/comments?{query}")
        self._check(resp)
        results, has_more = self._results(resp)
        comments = [
            {
                "id": c.get("id"),
                "text": plain_text(c.get("rich_text")),
                "created_time": c.get("created_time"),
            }
            for c in results[:MAX_COMMENTS]
        ]
        truncated = has_more or len(results) > MAX_COMMENTS
        return self._ok({"comments": comments, "truncated": truncated})
