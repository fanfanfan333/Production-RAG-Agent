"""Regression coverage for the strict release runner, not a live stack test."""
import uuid

import pytest

from scripts import run_eval_baseline as gate


_ACTOR_ID = uuid.UUID("c013604e-af8c-426d-a198-4220c08bdff7")


def _me(permissions=("audit.read",)):
    return {"ok": True, "status": 200, "body": {
        "id": str(_ACTOR_ID), "username": "release-auditor", "permissions": list(permissions),
    }}


def test_oidc_uses_validated_profile_without_password_login(monkeypatch):
    calls = []

    def http(base, path, **kwargs):
        calls.append((path, kwargs))
        return _me()

    monkeypatch.setattr(gate, "_http", http)
    assert gate.resolve_eval_identity("http://localhost", access_token="realm-test-token") == (
        "realm-test-token", _ACTOR_ID, "release-auditor"
    )
    assert calls == [("/auth/me", {"token": "realm-test-token", "timeout": 30})]


def test_password_still_validates_same_identity_through_me(monkeypatch):
    paths = []

    def http(base, path, **kwargs):
        paths.append(path)
        if path == "/auth/login":
            assert kwargs["body"] == {"username": "local-user", "password": "test-value"}
            return {"ok": True, "status": 200, "body": {"access_token": "local-test-token"}}
        assert kwargs["token"] == "local-test-token"
        return _me()

    monkeypatch.setattr(gate, "_http", http)
    assert gate.resolve_eval_identity(
        "http://localhost", username="local-user", password="test-value"
    ) == ("local-test-token", _ACTOR_ID, "release-auditor")
    assert paths == ["/auth/login", "/auth/me"]


@pytest.mark.parametrize(
    "response",
    [
        {"ok": False, "status": 401, "error": "server echoed private-value"},
        _me(("documents.read",)),
        {"ok": True, "status": 200, "body": {"id": "not-a-uuid", "username": "unbound"}},
    ],
)
def test_oidc_denial_never_falls_back_or_echoes_credentials(monkeypatch, response):
    def http(base, path, **kwargs):
        assert path == "/auth/me"
        return response

    monkeypatch.setattr(gate, "_http", http)
    with pytest.raises(ValueError) as err:
        gate.resolve_eval_identity("http://localhost", access_token="private-value", password="test")
    assert "private-value" not in str(err.value)


@pytest.mark.parametrize(
    "changes, expected",
    [
        ({}, True),
        ({"source": "memory"}, False),
        ({"generated_at": "2026-12-11T00:00:00+00:00"}, False),
        ({"run_by": "someone-else"}, False),
        ({"generated_at": "2026-12-11T17:00:00+08:00"}, True),
        ({"generated_at": None}, False),
    ],
)
def test_only_this_run_in_database_proves_persistence(changes, expected):
    report = {"eval_set": "gold-fixed", "generated_at": "2026-12-11T09:00:00+00:00"}
    history = {"id": "a-run", "eval_set": "gold-fixed", "generated_at": report["generated_at"],
               "run_by": "release-auditor", "source": "database"}
    assert gate.eval_run_in_database(
        [{"eval_set": "another-newer-run"}, {**history, **changes}], report, "release-auditor"
    ) is expected
