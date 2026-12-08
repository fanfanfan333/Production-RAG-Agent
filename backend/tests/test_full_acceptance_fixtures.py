"""The acceptance script must never clean up a company it did not create."""
import pytest

from scripts import e2e_full_acceptance as acceptance


def test_early_failure_cleans_only_the_company_created_by_this_run(monkeypatch):
    recorded = []

    def call(method, path, **kwargs):
        recorded.append((method, path))
        if len(recorded) == 1:
            return 201, {"company_id": "c0123456789ab"}
        if len(recorded) == 2:
            return 409, {"detail": "已存在", "company_id": "another"}
        return 200, {}

    monkeypatch.setattr(acceptance, "call", call)
    monkeypatch.setattr(acceptance, "_passed", 0)
    with pytest.raises(SystemExit):
        with acceptance.temporary_companies("http://example.test", "token", ("甲", "乙"), False):
            pytest.fail("cannot run with incomplete setup")
    assert recorded == [
        ("POST", "/companies"), ("POST", "/companies"), ("DELETE", "/companies/c0123456789ab"),
    ]


def test_keep_never_deletes_the_created_companies(monkeypatch):
    recorded = []

    def call(method, path, **kwargs):
        recorded.append((method, path))
        return 201, {"company_id": f"new-{len(recorded)}"}

    monkeypatch.setattr(acceptance, "call", call)
    with acceptance.temporary_companies("http://example.test", "token", ("甲", "乙"), True):
        pass
    assert recorded == [("POST", "/companies"), ("POST", "/companies")]
