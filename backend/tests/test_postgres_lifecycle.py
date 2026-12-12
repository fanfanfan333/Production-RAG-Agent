"""A restarted application must not keep an old sessionmaker."""

from types import SimpleNamespace

import pytest

from app.db import postgres


@pytest.mark.asyncio
async def test_disposing_engine_rebuilds_its_session_factory(monkeypatch):
    disposed = []

    async def dispose():
        disposed.append(True)

    old_engine = SimpleNamespace(dispose=dispose)
    fresh_engine = object()
    old_factory = object()
    new_factory = object()
    monkeypatch.setattr(postgres, "_engine", old_engine)
    monkeypatch.setattr(postgres, "_session_factory", old_factory)
    monkeypatch.setattr(postgres, "get_engine", lambda: fresh_engine)

    def build_factory(*, bind, **_kwargs):
        assert bind is fresh_engine
        return new_factory

    monkeypatch.setattr(postgres, "async_sessionmaker", build_factory)
    assert postgres.get_session_factory() is old_factory
    await postgres.dispose_engine()
    assert disposed == [True]
    assert postgres.get_session_factory() is new_factory
