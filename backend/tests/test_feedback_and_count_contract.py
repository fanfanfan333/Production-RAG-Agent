"""D-04 / D-05 / D-07 的契约测试。

三条都是"接口给出的数字/字段是错的或被吞掉的"问题，单测不覆盖就会一直静默：

  D-04  GET /conversations/{id}/messages 不回消息主键 → 前端反馈只能按文本猜行；
  D-05  POST /feedback 的 conversation_id 声明可选，缺参时落下游 404（应是 422）；
  D-07  /collections 的 vector_count 恒 0（读了 Qdrant 已移除的字段）。
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from pydantic import ValidationError

from app.api import feedback as feedback_api
from app.services import conversation_service
from app.services.collection_service import _vector_count


# ── D-05：缺 conversation_id 必须是 422，不能是 404 ────────────────────────────

def test_feedback_requires_conversation_id() -> None:
    with pytest.raises(ValidationError) as exc:
        feedback_api.FeedbackRequest.model_validate(
            {"rating": "up", "question": "q", "answer": "a"}
        )
    err = exc.value.errors()[0]
    assert err["loc"] == ("conversation_id",)
    assert err["type"] == "missing"


def test_feedback_openapi_marks_conversation_id_required() -> None:
    """OpenAPI 里必须出现在 required 里，否则前端仍会按可选传。"""
    app = FastAPI()
    app.include_router(feedback_api.router)
    schema = app.openapi()
    body_ref = schema["paths"]["/feedback"]["post"]["requestBody"]["content"][
        "application/json"
    ]["schema"]["$ref"]
    model_name = body_ref.rsplit("/", 1)[-1]
    required = schema["components"]["schemas"][model_name].get("required", [])
    assert "conversation_id" in required


# ── D-04：消息必须带主键 ──────────────────────────────────────────────────────

class _FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def scalars(self):
        return self

    def all(self):
        return self._rows


class _FakeSession:
    def __init__(self, conv, rows):
        self._conv = conv
        self._rows = rows

    async def get(self, _model, _ident):
        return self._conv

    async def execute(self, _stmt):
        return _FakeResult(self._rows)


class _FakeCM:
    def __init__(self, session):
        self._session = session

    async def __aenter__(self):
        return self._session

    async def __aexit__(self, *exc):
        return False


@pytest.mark.asyncio
async def test_conversation_messages_include_message_id(monkeypatch) -> None:
    owner = uuid.uuid4()
    conv = SimpleNamespace(id=uuid.uuid4(), owner_id=owner, tenant_id="default")
    rows = [
        SimpleNamespace(
            id=uuid.uuid4(), role="user", content="问题",
            created_at=datetime.now(timezone.utc), meta=None,
        ),
        SimpleNamespace(
            id=uuid.uuid4(), role="assistant", content="回答",
            created_at=datetime.now(timezone.utc), meta={"sources": []},
        ),
    ]
    session = _FakeSession(conv, rows)
    monkeypatch.setattr(conversation_service, "get_db_session", lambda: _FakeCM(session))

    out = await conversation_service.get_conversation_messages(
        conv.id, owner_id=owner, tenant_id="default"
    )

    assert out is not None and len(out) == 2
    assert [m["id"] for m in out] == [str(r.id) for r in rows]
    assert out[1]["meta"] == {"sources": []}


@pytest.mark.asyncio
async def test_conversation_messages_still_hides_other_users_conversation(monkeypatch) -> None:
    """回传 id 不能顺带放宽越权判断。"""
    conv = SimpleNamespace(id=uuid.uuid4(), owner_id=uuid.uuid4(), tenant_id="default")
    monkeypatch.setattr(
        conversation_service, "get_db_session",
        lambda: _FakeCM(_FakeSession(conv, [])),
    )
    out = await conversation_service.get_conversation_messages(
        conv.id, owner_id=uuid.uuid4(), tenant_id="default"
    )
    assert out is None


# ── D-07：vector_count 必须能回退 ─────────────────────────────────────────────

def test_vector_count_falls_back_to_points_count() -> None:
    # Qdrant 1.12：CollectionInfo 里没有 vectors_count 属性
    info = SimpleNamespace(points_count=254, indexed_vectors_count=0)
    assert _vector_count(info) == 254


def test_vector_count_prefers_indexed_vectors_count() -> None:
    info = SimpleNamespace(
        vectors_count=None, indexed_vectors_count=12, points_count=254
    )
    assert _vector_count(info) == 12


def test_vector_count_legacy_field_still_wins() -> None:
    info = SimpleNamespace(vectors_count=99, indexed_vectors_count=12, points_count=254)
    assert _vector_count(info) == 99


def test_vector_count_zero_when_empty_collection() -> None:
    info = SimpleNamespace(points_count=0, indexed_vectors_count=0)
    assert _vector_count(info) == 0
