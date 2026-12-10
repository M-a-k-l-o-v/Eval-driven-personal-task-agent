"""Notion page tool adapters (owner decision 8), against a fake transport. No network."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from baymax.core.adapters.protocol import ToolContext
from baymax.core.contracts import ActionLogEntry, ErrorType, ToolCallResult, ToolCallStep
from baymax.real_tools.config import NotionConfig
from baymax.real_tools.notion import (
    NotionAddComment,
    NotionAppendContent,
    NotionCreatePage,
    NotionGetPage,
    NotionGetPageContent,
    NotionListComments,
    NotionRestorePage,
    NotionSearch,
    NotionTrashPage,
    NotionUpdatePage,
    encode_property,
    plain_property_value,
)

from .fakes import DictStore, FakeTransport, resp, timeout

CTX = ToolContext(trace_id="t")
TOKEN = "ntn_SECRET_TOKEN"
API = "https://api.notion.com/v1"
CONFIG = NotionConfig(
    data_source_id="ds-1",
    default_parent_page_id="parent-default",
    page_properties={"Priority": "select", "Estimate": "number", "Due": "date", "Done": "checkbox"},
)


def make(cls, *queued, config: NotionConfig = CONFIG):
    t = FakeTransport(*queued)
    return cls(t, DictStore({"notion_token": TOKEN}), config), t


def entry(tool: str, args: dict, result: ToolCallResult) -> ActionLogEntry:
    now = datetime.now(timezone.utc)
    return ActionLogEntry(
        step=ToolCallStep(tool=tool, arguments=args),
        result=result,
        started_at=now,
        completed_at=now,
    )


def para(text: str) -> dict:
    return {
        "object": "block",
        "type": "paragraph",
        "paragraph": {"rich_text": [{"type": "text", "text": {"content": text}}]},
    }


PAGE = {
    "object": "page",
    "id": "p1",
    "url": "https://www.notion.so/p1",
    "in_trash": False,
    "properties": {
        "Name": {"type": "title", "title": [{"plain_text": "Trip "}, {"plain_text": "plan"}]},
        "Priority": {"type": "select", "select": {"name": "Low"}},
        "Estimate": {"type": "number", "number": None},
        "Due": {"type": "date", "date": {"start": "2026-12-01", "end": "2026-12-03"}},
        "Done": {"type": "checkbox", "checkbox": False},
        "Tags": {"type": "multi_select", "multi_select": [{"name": "a"}, {"name": "b"}]},
        "Notes": {"type": "rich_text", "rich_text": [{"plain_text": "hi"}]},
    },
}


# ---- flags -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cls", "kind", "reversible", "gated", "deletes"),
    [
        (NotionSearch, "read", True, False, False),
        (NotionGetPage, "read", True, False, False),
        (NotionGetPageContent, "read", True, False, False),
        (NotionListComments, "read", True, False, False),
        (NotionCreatePage, "write", True, False, False),
        (NotionUpdatePage, "write", True, False, False),
        (NotionAppendContent, "write", True, False, False),
        (NotionRestorePage, "write", True, False, False),
        (NotionTrashPage, "write", True, True, True),  # restorable, still always gated
        (NotionAddComment, "write", False, True, False),  # no delete on 2025-09-03 (D2)
    ],
)
def test_flags_come_from_the_registry(cls, kind, reversible, gated, deletes):
    tool, _ = make(cls)
    assert (tool.kind, tool.reversible, tool.requires_verification, tool.deletes) == (
        kind,
        reversible,
        gated,
        deletes,
    )
    assert tool.idempotent is False


# ---- plain values ------------------------------------------------------------------------


def test_plain_property_values():
    props = PAGE["properties"]
    assert plain_property_value(props["Name"]) == "Trip plan"
    assert plain_property_value(props["Priority"]) == "Low"
    assert plain_property_value(props["Estimate"]) is None
    assert plain_property_value(props["Due"]) == "2026-12-01/2026-12-03"
    assert plain_property_value(props["Done"]) is False
    assert plain_property_value(props["Tags"]) == ["a", "b"]
    assert plain_property_value({"type": "status", "status": {"name": "Done"}}) == "Done"
    assert plain_property_value({"type": "relation", "relation": [{"id": "r"}]}) == ["r"]
    assert (
        plain_property_value({"type": "formula", "formula": {"type": "number", "number": 2}}) == 2
    )
    assert plain_property_value({"type": "unknown_kind", "unknown_kind": {}}) is None
    assert plain_property_value("junk") is None


def test_encode_property_round_trips_and_rejects_wrong_types():
    assert encode_property("select", "High") == {"select": {"name": "High"}}
    assert encode_property("select", None) == {"select": None}
    assert encode_property("number", 3) == {"number": 3}
    assert encode_property("checkbox", True) == {"checkbox": True}
    assert encode_property("date", "2026-12-01/2026-12-03") == {
        "date": {"start": "2026-12-01", "end": "2026-12-03"}
    }
    assert encode_property("rich_text", "") == {"rich_text": []}
    from baymax.real_tools.base import ToolFailure

    for kind, bad in [("number", True), ("number", "3"), ("checkbox", "yes"), ("date", "soon")]:
        with pytest.raises(ToolFailure):
            encode_property(kind, bad)


def test_config_rejects_unknown_property_type_and_empty_parent():
    with pytest.raises(ValueError):
        NotionConfig(data_source_id="ds", page_properties={"X": "formula"})
    with pytest.raises(ValueError):
        NotionConfig(data_source_id="ds", default_parent_page_id="")


# ---- search ------------------------------------------------------------------------------


async def test_search_request_and_mapping():
    results = [
        PAGE,
        {
            "object": "data_source",
            "id": "ds-9",
            "url": "https://www.notion.so/ds9",
            "title": [{"plain_text": "Reading list"}],
        },
    ] + [{**PAGE, "id": f"x{i}"} for i in range(20)]
    tool, t = make(NotionSearch, resp(200, {"results": results, "has_more": False}))
    result = await tool.execute({"query": "trip", "filter": "page"}, CTX)
    (r,) = t.requests
    assert (r.method, r.url) == ("POST", f"{API}/search")
    assert r.json == {
        "query": "trip",
        "page_size": 20,
        "filter": {"property": "object", "value": "page"},
    }
    found = result.data["results"]
    assert len(found) == 20 and result.data["truncated"] is True
    assert found[0] == {"id": "p1", "title": "Trip plan", "type": "page", "url": PAGE["url"]}
    assert found[1] == {
        "id": "ds-9",
        "title": "Reading list",
        "type": "data_source",
        "url": "https://www.notion.so/ds9",
    }
    assert set(found[0]) == {"id", "title", "type", "url"}  # no properties, no body


async def test_search_without_filter_and_bad_filter():
    tool, t = make(NotionSearch, resp(200, {"results": []}))
    result = await tool.execute({"query": ""}, CTX)
    assert t.requests[0].json == {"query": "", "page_size": 20}
    assert result.data == {"results": [], "truncated": False}
    bad = await tool.execute({"query": "x", "filter": "database"}, CTX)
    assert bad.error_type == ErrorType.ARGUMENT_TYPE_ERROR and len(t.requests) == 1


# ---- get_page / get_page_content ---------------------------------------------------------


async def test_get_page_returns_plain_values_and_no_body():
    tool, t = make(NotionGetPage, resp(200, PAGE))
    result = await tool.execute({"page_id": "p/1"}, CTX)
    assert (t.requests[0].method, t.requests[0].url) == ("GET", f"{API}/pages/p%2F1")
    assert result.data["title"] == "Trip plan"
    assert result.data["url"] == PAGE["url"]
    assert result.data["properties"]["Priority"] == "Low"
    assert "Name" not in result.data["properties"]  # the title is its own field
    assert result.data["in_trash"] is False


async def test_get_page_not_found():
    tool, _ = make(NotionGetPage, resp(404, {"code": "object_not_found"}))
    result = await tool.execute({"page_id": "nope"}, CTX)
    assert result.error_type == ErrorType.NOT_FOUND


async def test_get_page_content_plain_text_of_top_level_blocks():
    blocks = [
        {"type": "heading_1", "heading_1": {"rich_text": [{"plain_text": "Plan"}]}},
        {"type": "paragraph", "paragraph": {"rich_text": [{"plain_text": "Pack bags"}]}},
        {"type": "to_do", "to_do": {"rich_text": [{"plain_text": "Book"}], "checked": True}},
        {"type": "bulleted_list_item", "bulleted_list_item": {"rich_text": [{"plain_text": "a"}]}},
        {"type": "child_page", "child_page": {"title": "Sub"}},
        {"type": "image", "image": {"type": "external"}},
    ]
    tool, t = make(NotionGetPageContent, resp(200, {"results": blocks, "has_more": True}))
    result = await tool.execute({"page_id": "p1", "max_blocks": 6}, CTX)
    assert (t.requests[0].method, t.requests[0].url) == (
        "GET",
        f"{API}/blocks/p1/children?page_size=6",
    )
    assert result.data["text"] == "Plan\nPack bags\n[x] Book\n- a\nSub\n"
    assert result.data["blocks"] == 6 and result.data["truncated"] is True


async def test_get_page_content_default_and_cap():
    tool, t = make(NotionGetPageContent, resp(200, {"results": []}))
    await tool.execute({"page_id": "p1"}, CTX)
    assert t.requests[0].url.endswith("page_size=50")
    over = await tool.execute({"page_id": "p1", "max_blocks": 101}, CTX)
    assert over.error_type == ErrorType.ARGUMENT_TYPE_ERROR and len(t.requests) == 1


# ---- create_page -------------------------------------------------------------------------


async def test_create_page_under_given_parent_with_paragraphs_and_undo_trashes():
    tool, t = make(NotionCreatePage, resp(200, {"id": "new-1", "url": "u"}), resp(200, {}))
    args = {"title": "Trip", "parent_page_id": "parent-x", "content": ["One", "Two"]}
    result = await tool.execute(args, CTX)
    assert result.success and result.external_id == "new-1"
    assert result.data == {"page_id": "new-1", "url": "u"}
    r = t.requests[0]
    assert (r.method, r.url) == ("POST", f"{API}/pages")
    assert r.json == {
        "parent": {"type": "page_id", "page_id": "parent-x"},
        "properties": {"title": {"title": [{"type": "text", "text": {"content": "Trip"}}]}},
        "children": [para("One"), para("Two")],
    }
    assert (await tool.undo(entry("notion.create_page", args, result))).success
    assert (t.requests[1].method, t.requests[1].url, t.requests[1].json) == (
        "PATCH",
        f"{API}/pages/new-1",
        {"in_trash": True},
    )


async def test_create_page_uses_config_default_parent_and_omits_empty_children():
    tool, t = make(NotionCreatePage, resp(200, {"id": "n"}))
    await tool.execute({"title": "Note"}, CTX)
    assert t.requests[0].json["parent"] == {"type": "page_id", "page_id": "parent-default"}
    assert "children" not in t.requests[0].json


async def test_create_page_without_any_parent_is_argument_error():
    tool, t = make(NotionCreatePage, config=NotionConfig(data_source_id="ds"))
    result = await tool.execute({"title": "Note"}, CTX)
    assert result.error_type == ErrorType.ARGUMENT_TYPE_ERROR and t.requests == []


async def test_create_page_paragraph_limits_are_schema_checked():
    tool, t = make(NotionCreatePage)
    too_many = await tool.execute({"title": "x", "content": ["p"] * 101}, CTX)
    too_long = await tool.execute({"title": "x", "content": ["p" * 2001]}, CTX)
    assert too_many.error_type == too_long.error_type == ErrorType.ARGUMENT_TYPE_ERROR
    assert t.requests == []


# ---- update_page -------------------------------------------------------------------------


async def test_update_page_patches_title_and_configured_properties_then_undo_restores():
    tool, t = make(NotionUpdatePage, resp(200, PAGE), resp(200, {}), resp(200, {}))
    args = {
        "page_id": "p1",
        "title": "Trip v2",
        "properties": {"Priority": "High", "Estimate": 3, "Done": True, "Due": "2026-12-24"},
    }
    result = await tool.execute(args, CTX)
    assert result.success and result.external_id == "p1"
    get, patch = t.requests
    assert (get.method, get.url) == ("GET", f"{API}/pages/p1")
    assert (patch.method, patch.url) == ("PATCH", f"{API}/pages/p1")
    assert patch.json == {
        "properties": {
            "Priority": {"select": {"name": "High"}},
            "Estimate": {"number": 3},
            "Done": {"checkbox": True},
            "Due": {"date": {"start": "2026-12-24"}},
            "Name": {"title": [{"type": "text", "text": {"content": "Trip v2"}}]},
        }
    }
    assert result.data["prior"] == {
        "title": {"name": "Name", "value": "Trip plan"},
        "properties": {
            "Priority": "Low",
            "Estimate": None,
            "Done": False,
            "Due": "2026-12-01/2026-12-03",
        },
    }
    assert (await tool.undo(entry("notion.update_page", args, result))).success
    assert t.requests[2].json == {
        "properties": {
            "Name": {"title": [{"type": "text", "text": {"content": "Trip plan"}}]},
            "Priority": {"select": {"name": "Low"}},
            "Estimate": {"number": None},
            "Done": {"checkbox": False},
            "Due": {"date": {"start": "2026-12-01", "end": "2026-12-03"}},
        }
    }


@pytest.mark.parametrize(
    "properties",
    [
        {"Tags": "a"},  # not in the config mapping
        {"Notes": "x"},  # on the page, but not configured
        {"Estimate": "three"},  # wrong plain type for a number
        {"Done": "yes"},  # wrong plain type for a checkbox
        {"Due": "next week"},  # not an ISO date
    ],
)
async def test_update_page_rejects_properties_outside_config_or_wrong_type(properties):
    tool, t = make(NotionUpdatePage)
    result = await tool.execute({"page_id": "p1", "properties": properties}, CTX)
    assert result.error_type == ErrorType.ARGUMENT_TYPE_ERROR and t.requests == []
    assert "next week" not in (result.error or "") and "three" not in (result.error or "")


async def test_update_page_needs_a_field_and_page_must_have_the_property():
    tool, t = make(NotionUpdatePage)
    empty = await tool.execute({"page_id": "p1"}, CTX)
    assert empty.error_type == ErrorType.ARGUMENT_TYPE_ERROR and t.requests == []
    page = {**PAGE, "properties": {"Name": PAGE["properties"]["Name"]}}
    tool, t = make(NotionUpdatePage, resp(200, page))
    missing = await tool.execute({"page_id": "p1", "properties": {"Priority": "High"}}, CTX)
    assert missing.error_type == ErrorType.NOT_FOUND and len(t.requests) == 1  # no PATCH


# ---- append_content ----------------------------------------------------------------------


async def test_append_content_request_and_undo_trashes_new_blocks():
    created = {"results": [{"id": "b1", "type": "paragraph"}, {"id": "b2"}]}
    tool, t = make(NotionAppendContent, resp(200, created), resp(200, {}), resp(404))
    args = {"page_id": "p1", "content": ["Hello", "World"]}
    result = await tool.execute(args, CTX)
    assert result.success and result.data == {"page_id": "p1", "block_ids": ["b1", "b2"]}
    r = t.requests[0]
    assert (r.method, r.url) == ("PATCH", f"{API}/blocks/p1/children")
    assert r.json == {"children": [para("Hello"), para("World")]}
    assert (await tool.undo(entry("notion.append_content", args, result))).success
    assert [(x.method, x.url) for x in t.requests[1:]] == [
        ("DELETE", f"{API}/blocks/b1"),
        ("DELETE", f"{API}/blocks/b2"),  # 404: already gone, fine
    ]


async def test_append_content_undo_without_block_ids_fails_honestly():
    tool, t = make(NotionAppendContent, resp(200, {}))
    result = await tool.execute({"page_id": "p1", "content": ["x"]}, CTX)
    out = await tool.undo(entry("notion.append_content", {}, result))
    assert not out.success and t.requests[1:] == []


# ---- trash / restore ---------------------------------------------------------------------


async def test_trash_page_uses_in_trash_and_undo_restores():
    tool, t = make(NotionTrashPage, resp(200, {}), resp(200, {}))
    result = await tool.execute({"page_id": "p1"}, CTX)
    assert result.success and result.external_id == "p1"
    assert (t.requests[0].method, t.requests[0].json) == ("PATCH", {"in_trash": True})
    assert (await tool.undo(entry("notion.trash_page", {"page_id": "p1"}, result))).success
    assert t.requests[1].json == {"in_trash": False}
    assert "archived" not in repr([r.json for r in t.requests])
    assert tool.summarize({"page_id": "p1"}) == "Move Notion page p1 to the trash"


async def test_restore_page_and_undo_trashes_again():
    tool, t = make(NotionRestorePage, resp(200, {}), resp(200, {}))
    result = await tool.execute({"page_id": "p1"}, CTX)
    assert result.success and t.requests[0].json == {"in_trash": False}
    assert (await tool.undo(entry("notion.restore_page", {"page_id": "p1"}, result))).success
    assert t.requests[1].json == {"in_trash": True}


# ---- comments ----------------------------------------------------------------------------


async def test_add_comment_request_and_summary_hides_text():
    tool, t = make(NotionAddComment, resp(200, {"id": "c1"}))
    result = await tool.execute({"page_id": "p1", "text": "SECRET note"}, CTX)
    assert result.success and result.external_id == "c1" and result.data == {"comment_id": "c1"}
    r = t.requests[0]
    assert (r.method, r.url) == ("POST", f"{API}/comments")
    assert r.json == {
        "parent": {"page_id": "p1"},
        "rich_text": [{"type": "text", "text": {"content": "SECRET note"}}],
    }
    summary = tool.summarize({"page_id": "p1", "text": "SECRET note"})
    assert summary == "Post a 11-character comment on Notion page p1"


async def test_list_comments_request_cap_and_mapping():
    comments = [
        {"id": f"c{i}", "rich_text": [{"plain_text": f"t{i}"}], "created_time": "T"}
        for i in range(25)
    ]
    tool, t = make(NotionListComments, resp(200, {"results": comments, "has_more": False}))
    result = await tool.execute({"page_id": "p 1"}, CTX)
    assert (t.requests[0].method, t.requests[0].url) == (
        "GET",
        f"{API}/comments?block_id=p+1&page_size=20",
    )
    assert len(result.data["comments"]) == 20 and result.data["truncated"] is True
    assert result.data["comments"][0] == {"id": "c0", "text": "t0", "created_time": "T"}


# ---- shared error handling ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("cls", "args"),
    [
        (NotionSearch, {"query": "x"}),
        (NotionGetPage, {"page_id": "p"}),
        (NotionCreatePage, {"title": "x"}),
        (NotionTrashPage, {"page_id": "p"}),
        (NotionAddComment, {"page_id": "p", "text": "x"}),
        (NotionListComments, {"page_id": "p"}),
    ],
)
@pytest.mark.parametrize("status", [401, 403, 404, 409, 429, 500])
async def test_http_errors_map_without_provider_message(cls, args, status):
    body = {"code": "x", "message": "SECRET provider detail"}
    tool, _ = make(cls, resp(status, body))
    result = await tool.execute(dict(args), CTX)
    assert not result.success and result.error_type is not None
    assert result.retryable == (status in (429, 500))
    assert "SECRET" not in repr(result) and TOKEN not in repr(result)


async def test_timeouts_map_to_tool_timeout():
    tool, _ = make(NotionGetPage, timeout())
    result = await tool.execute({"page_id": "p"}, CTX)
    assert (result.error_type, result.retryable) == (ErrorType.TOOL_TIMEOUT, True)
