"""Checks for the strict retrieval / refusal acceptance runner."""

from contextlib import asynccontextmanager
import sys

import pytest

from app.db import postgres
from scripts import e2e_recall_refusal as runner


@pytest.mark.parametrize(
    ("failed", "skipped", "strict", "expected"),
    [(0, 0, True, 0), (0, 1, True, 1), (0, 1, False, 0), (1, 0, False, 1)],
)
def test_strict_acceptance_exit_code(failed, skipped, strict, expected):
    assert runner.quality_exit_code(failed=failed, skipped=skipped, strict=strict) == expected


def test_private_corpus_is_checked_from_the_correct_accounts(monkeypatch):
    seen = []
    outcomes = []
    documents = [{"filename": "synthetic.txt", "access_level": "private"}]

    def mock_call(method, path, *, base, token):
        assert method == "GET" and path == "/documents?limit=100"
        seen.append(token)
        return 200, {"documents": documents if token == "uploader" else []}

    monkeypatch.setattr(runner, "call", mock_call)
    monkeypatch.setattr(runner, "check", lambda label, ok, extra="": (outcomes.append(ok), ok)[1])
    runner.verify_private_corpus("http://127.0.0.1:8182", "uploader", "platform", {"synthetic.txt"})
    assert seen == ["uploader", "platform"]
    assert outcomes == [True, True, True, True]


@pytest.mark.parametrize("admin_status", [200, 503])
def test_unexpected_admin_visibility_or_request_failure_is_not_silently_green(monkeypatch, admin_status):
    outcomes = []
    documents = [{"filename": "synthetic.txt", "access_level": "private"}]

    def mock_call(method, path, *, base, token):
        return (200 if token == "uploader" else admin_status), {"documents": documents}

    monkeypatch.setattr(runner, "call", mock_call)
    monkeypatch.setattr(runner, "check", lambda label, ok, extra="": (outcomes.append(ok), ok)[1])
    runner.verify_private_corpus("http://127.0.0.1:8182", "uploader", "platform", {"synthetic.txt"})
    assert False in outcomes


def test_strict_cleanup_failure_returns_nonzero_and_preserves_company(monkeypatch, capsys):
    calls = []

    @asynccontextmanager
    async def failed_session():
        raise OSError("comment intentionally synthetic; not for console")
        yield  # pragma: no cover

    def fake_call(method, path, **kwargs):
        calls.append((method, path))
        if method == "POST":
            return 201, {"company_id": "synthetic-company"}
        return 204, {}

    monkeypatch.setattr(postgres, "get_db_session", failed_session)
    monkeypatch.setattr(runner, "call", fake_call)
    monkeypatch.setattr(runner, "login", lambda *_args: "synthetic-admin")
    monkeypatch.setattr(runner, "run_acceptance", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(sys, "argv", ["e2e_recall_refusal.py", "--strict"])
    assert runner.main() == 1
    assert calls == [("POST", "/companies")]
    out = capsys.readouterr().out
    assert "1 失败" in out
    assert "OSError" in out
    assert "not for console" not in out


@pytest.mark.parametrize("keep", [False, True])
def test_company_is_deleted_only_after_successful_cleanup(monkeypatch, keep):
    events = []

    def fake_call(method, path, **kwargs):
        events.append((method, path))
        return (201, {"company_id": "synthetic-company"}) if method == "POST" else (204, {})

    def fake_cleanup(prefixes, companies):
        assert len(prefixes) == 2 and len(companies) == 1
        events.append(("cleanup", "fixtures"))
        return {"users": 2, "docs": 4}

    monkeypatch.setattr(runner, "call", fake_call)
    monkeypatch.setattr(runner, "login", lambda *_args: "synthetic-admin")
    monkeypatch.setattr(runner, "run_acceptance", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(runner, "cleanup", fake_cleanup)
    args = ["e2e_recall_refusal.py", "--strict"] + (["--keep"] if keep else [])
    monkeypatch.setattr(sys, "argv", args)
    assert runner.main() == 0
    assert events == [("POST", "/companies")] + (
        [] if keep else [("cleanup", "fixtures"), ("DELETE", "/companies/synthetic-company")]
    )
