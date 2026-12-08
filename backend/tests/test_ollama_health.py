"""Connectivity and exact model readiness are separate outcomes."""
from types import SimpleNamespace

import httpx
import pytest

from app.services import health_service
from app.utils.ollama_models import matching_ollama_model


@pytest.mark.parametrize(("wanted", "found", "matches"), [
    ("qwen3:4b-instruct", "qwen3:4b-instruct", True),
    ("qwen3:4b-instruct", "qwen3:4b", False),
    ("qwen3", "qwen3:latest", True),
    ("qwen3", "qwen3:4b", False),
    ("registry:5000/team/model", "registry:5000/team/model:latest", True),
    ("registry:5000/team/model", "registry:5000/team/model:dev", False),
])
def test_tags_are_matched_exactly(wanted, found, matches):
    assert (matching_ollama_model([None, {"model": found}], wanted) is not None) is matches


@pytest.mark.asyncio
@pytest.mark.parametrize(("body", "status", "expected"), [
    ({"models": [{"name": "qwen3:4b-instruct"}]}, 200, "connected"),
    ({"models": [{"name": "qwen3:4b"}]}, 200, "model_missing"),
    ({"models": []}, 200, "model_missing"),
    ({"models": "invalid"}, 200, "not_connected"),
    (None, 502, "not_connected"),
])
async def test_health_requires_the_configured_chat_model(monkeypatch, body, status, expected):
    settings = SimpleNamespace(OLLAMA_BASE_URL="http://ollama.test/", OLLAMA_MODEL="qwen3:4b-instruct")
    real_client = httpx.AsyncClient

    def response(request):
        assert request.url.path == "/api/tags"
        return httpx.Response(status, json=body)

    async def connected(*args):
        return "connected"

    monkeypatch.setattr(health_service, "get_settings", lambda: settings)
    monkeypatch.setattr(health_service.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(response), **kw))
    monkeypatch.setattr(health_service, "_check_postgres", connected)
    monkeypatch.setattr(health_service, "_check_qdrant", connected)
    result = await health_service.get_health()
    assert result.ollama == expected
    assert result.status == ("ok" if expected == "connected" else "degraded")
