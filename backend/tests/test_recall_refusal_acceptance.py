"""Checks for the strict retrieval / refusal acceptance runner."""

import pytest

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
