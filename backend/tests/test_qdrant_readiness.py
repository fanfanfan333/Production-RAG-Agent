"""A responding Qdrant daemon is not enough to serve RAG traffic."""

from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
import pytest
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.http.models import Distance, VectorParams

from app.api.health import router
from app.services import health_service, vector_service


def collection(vectors):
    return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=vectors)))


@pytest.mark.parametrize(
    "vectors, expected",
    [
        (VectorParams(size=512, distance=Distance.COSINE), "connected"),
        (VectorParams(size=768, distance=Distance.COSINE), "collection_mismatch"),
        (VectorParams(size=512, distance=Distance.DOT), "collection_mismatch"),
        ({"named": VectorParams(size=512, distance=Distance.COSINE)}, "collection_mismatch"),
        (None, "collection_mismatch"),
        (UnexpectedResponse(404, "Not Found", b"", httpx.Headers()), "collection_missing"),
        (ConnectionError("unavailable"), "not_connected"),
    ],
)
def test_health_reports_configured_qdrant_collection_state(monkeypatch, vectors, expected):
    async def get_collection(*, collection_name):
        assert collection_name == "rag_test"
        if isinstance(vectors, Exception):
            raise vectors
        return collection(vectors)

    async def connected(*_args):
        return "connected"

    monkeypatch.setattr(health_service, "get_settings", lambda: SimpleNamespace(
        QDRANT_COLLECTION="rag_test", EMBEDDING_DIMENSION=512,
    ))
    monkeypatch.setattr(health_service, "get_qdrant_client", lambda: SimpleNamespace(
        get_collection=get_collection,
    ))
    monkeypatch.setattr(health_service, "_check_postgres", connected)
    monkeypatch.setattr(health_service, "_check_ollama", connected)

    app = FastAPI()
    app.include_router(router)
    payload = TestClient(app).get("/health").json()
    assert payload["qdrant"] == expected
    assert payload["status"] == ("ok" if expected == "connected" else "degraded")


@pytest.mark.asyncio
async def test_startup_refuses_mismatched_existing_collection_before_writes(monkeypatch):
    async def get_collections():
        return SimpleNamespace(collections=[SimpleNamespace(name="rag_test")])

    async def get_collection(*, collection_name):
        assert collection_name == "rag_test"
        return collection(VectorParams(size=768, distance=Distance.COSINE))

    async def must_not_write(*_args, **_kwargs):
        pytest.fail("must not change an incompatible collection")

    monkeypatch.setattr(vector_service, "get_settings", lambda: SimpleNamespace(
        QDRANT_COLLECTION="rag_test", EMBEDDING_DIMENSION=512,
    ))
    monkeypatch.setattr(vector_service, "get_qdrant_client", lambda: SimpleNamespace(
        get_collections=get_collections, get_collection=get_collection,
        create_collection=must_not_write, delete_collection=must_not_write,
    ))
    monkeypatch.setattr(vector_service, "_ensure_payload_indexes", must_not_write)
    monkeypatch.setattr(vector_service, "_ensure_collection_tuning", must_not_write)

    with pytest.raises(RuntimeError, match="768.*512"):
        await vector_service.ensure_collection()
