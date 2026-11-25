"""Bad Case 批量处置（F6 回归）.

回归背景
────────
实测 ``GET /badcases/stats``：144 条全部 ``open``，其中 136 条（94%）是同一个原因
``citation_unsupported``；接口只有 ``PATCH /badcases/{id}`` 单条入口。结果是
"同因批量结案"这件事没人做得了 —— 队列只涨不清，``BADCASE_AUTO_CAPTURE_LIMIT``
（另一个缺陷）又让上限形同虚设。

本文件验证三件事：
  1. ``PATCH /badcases/batch`` 存在，且**注册在** ``/badcases/{badcase_id}`` 之前
     （否则 "batch" 会被 UUID 路径参数捕获，端点永远不可达）；
  2. 危险请求在**碰数据库之前**就被 422 拒绝（无作用域、非法状态、超量 id）；
  3. 正常作用域会下发一条带 WHERE 的 UPDATE，并把影响行数回报给调用方。
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.api import badcases as badcases_api
from app.main import create_app


# ── 假 DB：只记录下发的语句，不连库 ──────────────────────────────────────────

class _FakeResult:
    def __init__(self, rowcount: int) -> None:
        self.rowcount = rowcount


class _FakeSession:
    def __init__(self, rowcount: int = 7) -> None:
        self.rowcount = rowcount
        self.statements: list = []

    async def execute(self, stmt):
        self.statements.append(stmt)
        return _FakeResult(self.rowcount)


class _FakeSessionCtx:
    def __init__(self, session: _FakeSession) -> None:
        self._session = session

    async def __aenter__(self) -> _FakeSession:
        return self._session

    async def __aexit__(self, *exc) -> bool:
        return False


@pytest.fixture()
def fake_db(monkeypatch):
    session = _FakeSession()
    monkeypatch.setattr(badcases_api, "get_db_session", lambda: _FakeSessionCtx(session))
    # 审计走真实 DB 会很慢且与断言无关；这里替换成记录器
    audited: list[dict] = []

    async def _fake_audit(action, **kwargs):
        audited.append({"action": action, **kwargs})

    import app.services.audit_service as audit_module

    monkeypatch.setattr(audit_module, "record_audit", _fake_audit)
    return SimpleNamespace(session=session, audited=audited)


_USER = SimpleNamespace(id=uuid.uuid4(), username="tester")


def _body(**kw):
    from app.api.badcases import BadCaseBatchTriageRequest

    return BadCaseBatchTriageRequest(**kw)


# ── 1. 路由注册与顺序 ────────────────────────────────────────────────────────

def test_batch_route_registered_before_path_param():
    # 用 OpenAPI 而不是 app.routes：新版 FastAPI 把 include_router 的结果包成
    # _IncludedRouter 占位对象，逐个 route 读 .path/.methods 拿到的是空的
    # （上一轮验证就在这上面踩过坑，见 _audit/full_verify）。
    paths = list(create_app().openapi()["paths"])
    assert "/badcases/batch" in paths, f"批量端点未注册：{paths}"
    assert paths.index("/badcases/batch") < paths.index("/badcases/{badcase_id}"), (
        "批量端点必须声明在 /badcases/{badcase_id} 之前，否则会被 UUID 参数吞掉"
    )


# ── 2. 危险请求在碰库前拒绝 ──────────────────────────────────────────────────

@pytest.mark.parametrize(
    "kwargs, needle",
    [
        ({"status": "triaged"}, "ids 或 reason"),
        ({"status": "not-a-status", "reason": "citation_unsupported"}, "status 必须是"),
        (
            {"status": "triaged", "reason": "unknown-reason"},
            "reason 必须是",
        ),
        (
            {"status": "triaged", "ids": [uuid.uuid4() for _ in range(501)]},
            "单次最多",
        ),
    ],
)
def test_unsafe_batch_requests_are_rejected(kwargs, needle, fake_db):
    with pytest.raises(HTTPException) as exc:
        asyncio.run(badcases_api.batch_triage_bad_cases(_body(**kwargs), _USER))
    assert exc.value.status_code == 422
    assert needle in str(exc.value.detail)
    assert fake_db.session.statements == [], "校验失败时绝不能已经下发 UPDATE"


# ── 3. 正常作用域：一条 UPDATE + 行数回报 + 审计 ─────────────────────────────

def test_reason_scope_updates_only_open_rows(fake_db):
    resp = asyncio.run(
        badcases_api.batch_triage_bad_cases(
            _body(status="triaged", reason="citation_unsupported", tags="批量:同因"),
            _USER,
        )
    )
    assert resp.updated == 7
    assert resp.status == "triaged"

    assert len(fake_db.session.statements) == 1
    # literal_binds 才能看到 "open" 这种**字面量**（默认编译成 :status_1 占位符，
    # 断言会假通过/假失败）
    compiled = str(
        fake_db.session.statements[0].compile(compile_kwargs={"literal_binds": True})
    )
    assert "UPDATE bad_cases" in compiled
    # 作用域必须落在 SQL 里（reason + 默认只动 open），而不是"先查再改"
    assert "citation_unsupported" in compiled
    assert "open" in compiled

    assert fake_db.audited and fake_db.audited[0]["action"] == "badcase.batch_triaged"


def test_ids_scope_uses_in_clause(fake_db):
    ids = [uuid.uuid4(), uuid.uuid4()]
    resp = asyncio.run(
        badcases_api.batch_triage_bad_cases(
            _body(status="resolved", ids=ids, resolution="已在下一轮修复"),
            _USER,
        )
    )
    assert resp.updated == 7
    compiled = str(
        fake_db.session.statements[0].compile(compile_kwargs={"literal_binds": True})
    )
    assert "IN" in compiled.upper()
    assert "'open'" not in compiled, "按 id 精确处置时不应再附加默认的 open 过滤"
