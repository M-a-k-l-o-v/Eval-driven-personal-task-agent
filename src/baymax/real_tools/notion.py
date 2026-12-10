"""Notion tool adapters (pages in a data source).

Facts relied on (verify against Notion API docs, not checked offline):
- API version header `Notion-Version` from `NotionConfig.api_version` (default 2025-09-03);
  pages are created with parent `{"type": "data_source_id", "data_source_id": ...}`; tasks
  are queried with `POST /v1/data_sources/{id}/query`;
- VERIFIED (developers.notion.com "Trash a page"): a page is trashed with
  `PATCH /v1/pages/{id}` body `{"in_trash": true}` and restored with `{"in_trash": false}`.
  `archived` is a deprecated alias before 2026-03-11 and rejected from 2026-03-11, so it is
  never sent;
- a page read returns `parent.data_source_id` for pages in a data source.

Notion has no deduplication key, so every write has `idempotent=False` (D1): the
dispatcher never auto-retries a Notion write.
"""

from __future__ import annotations

from typing import Any

from baymax.core.adapters.protocol import ToolContext
from baymax.core.contracts import ActionLogEntry, ErrorType, ToolCallResult
from baymax.real_tools.base import (
    RealToolAdapter,
    ToolFailure,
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
