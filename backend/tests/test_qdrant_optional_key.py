from types import SimpleNamespace

import pytest

from app.db import qdrant


@pytest.mark.parametrize(
    ("configured", "expected"),
    [(None, None), ("", None), (" \t", None), ("synthetic-test-key", "synthetic-test-key")],
)
def test_optional_qdrant_key_is_omitted_only_when_blank(monkeypatch, configured, expected):
    calls = []
    monkeypatch.setattr(qdrant, "_qdrant_client", None)
    monkeypatch.setattr(qdrant, "get_settings", lambda: SimpleNamespace(
        qdrant_url="http://127.0.0.1:6333", QDRANT_API_KEY=configured,
    ))

    def create_client(**kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(qdrant, "AsyncQdrantClient", create_client)
    first = qdrant.get_qdrant_client()
    assert qdrant.get_qdrant_client() is first
    assert calls == [dict(url="http://127.0.0.1:6333", api_key=expected, timeout=10)]
