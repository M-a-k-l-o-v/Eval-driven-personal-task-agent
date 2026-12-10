"""Gated results carry a user-facing reason for the confirmation request."""

from __future__ import annotations

from typing import Any

import pytest

from baymax.core.adapters.protocol import confirmation_reason
from baymax.core.contracts import RequestType, ToolCallStep
from baymax.real_tools.calendar import CalendarDeleteEvent
from baymax.real_tools.gmail import GmailDeleteDraft
from baymax.real_tools.notion import NotionAddComment, NotionTrashPage
from baymax.service.inference import (
    _infer_request_type_from_plan,  # pyright: ignore[reportPrivateUsage]
)
from baymax.service.mlx_backend import _infer_request_type  # pyright: ignore[reportPrivateUsage]


class _Flags:
    def __init__(self, reversible: bool, reason: str | None = None) -> None:
        self.name = "x.y"
        self.reversible = reversible
        if reason is not None:
            self.confirmation_reason = reason


def test_custom_reason_wins() -> None:
    assert confirmation_reason(_Flags(True, "because")) == "because"  # type: ignore[arg-type]


def test_irreversible_default_reason() -> None:
    assert "can't be undone" in confirmation_reason(_Flags(False))  # type: ignore[arg-type]


def test_reversible_default_reason() -> None:
    assert "confirmation" in confirmation_reason(_Flags(True))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("cls", "needle"),
    [
        (NotionAddComment, "can't be deleted"),
        (NotionTrashPage, "restored"),
        (CalendarDeleteEvent, "can't be undone"),
        (GmailDeleteDraft, "permanent"),
    ],
)
def test_gated_tools_declare_specific_reason(cls: Any, needle: str) -> None:
    reason = cls.confirmation_reason
    assert isinstance(reason, str)
    assert needle in reason


@pytest.mark.parametrize(
    "tool", ["notion.trash_page", "calendar.delete_event", "gmail.delete_draft"]
)
def test_trash_and_delete_classify_as_delete(tool: str) -> None:
    plan = [ToolCallStep(tool=tool, arguments={})]
    assert _infer_request_type_from_plan(plan) == RequestType.DELETE
    assert _infer_request_type(plan) == RequestType.DELETE
