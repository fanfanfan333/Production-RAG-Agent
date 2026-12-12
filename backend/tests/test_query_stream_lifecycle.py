"""Check the terminal contract through POST /query with controlled dependencies."""

import json
from types import SimpleNamespace
import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
import pytest

from app.api import query
from app.services import security_scope
from app.services.rag_graph import _friendly_error


@pytest.mark.parametrize(
    ("worker", "terminal"),
    [
        ("success", "done"),
        ("reported_error", "error"),
        ("unexpected_eof", "error"),
        ("provider_raises", "error"),
        ("scope_raises", "error"),
    ],
)
def test_query_stream_only_reports_success_after_explicit_graph_completion(monkeypatch, worker, terminal):
    user = SimpleNamespace(id=uuid.uuid4(), username="qa", tenant_id="default")
    conv_id = uuid.uuid4()
    worker_closed = []

    async def noop(*_args, **_kwargs):
        pass

    async def scope(_user):
        if worker == "scope_raises":
            raise RuntimeError("internal diagnostic")
        base = SimpleNamespace(owner_id=user.id, tenant_ids=frozenset({"default"}),
                               department_id=None, tenant_wide=False, owns_tenant_ids=frozenset())
        return SimpleNamespace(base=base)

    async def open_conversation(*_args, **_kwargs):
        return conv_id

    async def history(*_args, **_kwargs):
        return []

    async def events(**_kwargs):
        try:
            yield {"type": "chunk", "content": "partial"}
            if worker == "unexpected_eof":
                return
            if worker == "provider_raises":
                raise RuntimeError("internal diagnostic")
            if worker == "reported_error":
                yield {"type": "error", "message": "模型不可用"}
            else:
                yield {"type": "done", "conversation_id": str(conv_id)}
            pytest.fail("query must close the worker before reading past its terminal event")
        finally:
            worker_closed.append(True)

    monkeypatch.setattr(query, "enforce_rate_limit", noop)
    monkeypatch.setattr(query, "record_audit", noop)
    monkeypatch.setattr(security_scope, "request_security_scope", scope)
    monkeypatch.setattr(query, "get_or_create_conversation", open_conversation)
    monkeypatch.setattr(query, "load_history", history)
    monkeypatch.setattr(query, "stream_master", events)

    app = FastAPI()
    app.include_router(query.router)
    route = next(item for item in query.router.routes if getattr(item, "path", None) == "/query")
    app.dependency_overrides[route.dependant.dependencies[0].call] = lambda: user
    response = TestClient(app).post("/query", json={"query": "你好", "mode": "general_chat"})
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    bodies = [line.removeprefix("data: ") for line in response.text.splitlines() if line.startswith("data: ")]
    assert bodies[-1] == "[DONE]"
    payloads = [json.loads(body) for body in bodies[:-1]]
    assert worker_closed == ([] if worker == "scope_raises" else [True])
    assert [p["type"] for p in payloads if p["type"] in {"done", "error"}] == [terminal]
    assert "internal diagnostic" not in response.text
    if terminal == "done":
        assert payloads[-1]["conversation_id"] == str(conv_id)


def test_empty_provider_exceptions_are_still_actionable():
    assert "无法连接 Ollama" in _friendly_error(httpx.ConnectError(""))
    assert "模型响应超时" in _friendly_error(httpx.ReadTimeout(""))
    assert "internal diagnostic" not in _friendly_error(RuntimeError("internal diagnostic"))
