"""文档被删除后，共享申请的收尾行为（防回归）。

线上实测缺陷（2026-11-25）：申请提交后文档被删，审核人点「同意」返回
500（TierError 文档不存在未捕获），且该申请永久挂在 inbox 里。

修复是两个网：
  1. 删除文档时，同事务把 pending 的 publish 申请置 cancelled；
  2. 审核侧兜底：approve 撞到文档不存在 → 申请关闭 + 409 明确提示。

本文件不连数据库：用桩 session 驱动 review_request 的真实分支，并对批量
UPDATE 语句做方言编译断言（确认作用域落在 WHERE，不会误伤其他申请）。
"""
from __future__ import annotations

import types
import uuid

import pytest
from sqlalchemy.dialects import postgresql

from app.services import share_service
from app.services.knowledge_tier_service import TierError
from app.services.share_service import (
    DEAD_DOCUMENT_COMMENT,
    ShareError,
    _dead_document_update,
    cancel_publish_requests_for_deleted_document,
)


class _StubRequest:
    """足够 review_request / close_request_as_cancelled 走的申请行。"""

    def __init__(self, **over):
        self.id = over.get("id", uuid.uuid4())
        self.document_id = over.get("document_id", uuid.uuid4())
        self.document_name = over.get("document_name", "QA共享申请验证.txt")
        self.intent = over.get("intent", "publish")
        self.target_level = over.get("target_level", "department")
        self.target_department_id = over.get("target_department_id", "dept-1")
        self.requester_id = over.get("requester_id", uuid.uuid4())
        self.requester_username = over.get("requester_username", "dev@example.com")
        self.requester_department_id = "dept-1"
        self.tenant_id = over.get("tenant_id", "c1")
        self.status = over.get("status", "pending")
        self.review_comment = None
        self.reviewer_id = None
        self.reviewer_username = None
        self.reviewed_at = None
        self.requester_seen = False
        self.reason = "QA"


class _StubSession:
    def __init__(self, request):
        self._request = request
        self.flushed = 0

    async def get(self, _model, _pk):
        return self._request

    async def flush(self):
        self.flushed += 1

    async def refresh(self, _obj):
        return None

    async def execute(self, _stmt):
        raise AssertionError("该路径不应执行 UPDATE")


class _StubCtx:
    def __init__(self, session):
        self._session = session

    async def __aenter__(self):
        return self._session

    async def __aexit__(self, *exc):
        return False


@pytest.fixture()
def stub_env(monkeypatch):
    """把 DB 会话与权限判定替换成桩，保留 review_request 的真实分支逻辑。"""
    request = _StubRequest()
    session = _StubSession(request)
    monkeypatch.setattr(share_service, "get_db_session", lambda: _StubCtx(session))
    monkeypatch.setattr(share_service, "can_review", lambda *a, **k: True)

    async def _noop_audit(*a, **k):
        return None

    monkeypatch.setattr(share_service, "record_audit", _noop_audit)
    reviewer = types.SimpleNamespace(id=uuid.uuid4(), username="tr.kb.bjld8@example.com")
    return reviewer, request, session


def _raise_tier(status: int):
    async def _inner(*_a, **_k):
        raise TierError("文档不存在或已被删除", status_code=status)

    return _inner


def test_approve_on_deleted_document_returns_409_and_closes_request(stub_env, monkeypatch):
    """文档已删 → 不再是 500；申请就地关闭为 cancelled，审核队列不再挂死件。"""
    reviewer, request, _ = stub_env
    monkeypatch.setattr(share_service, "set_document_access_level", _raise_tier(404))

    with pytest.raises(ShareError) as excinfo:
        import asyncio

        asyncio.run(share_service.review_request(reviewer, request.id, approve=True))

    assert excinfo.value.status_code == 409
    assert "已被删除" in str(excinfo.value)
    assert request.status == "cancelled"
    assert request.review_comment == DEAD_DOCUMENT_COMMENT


def test_approve_with_other_tier_error_keeps_share_status_and_pending(stub_env, monkeypatch):
    """缺 department_id 这类业务校验失败应原样透传 400，而不是把申请关掉。"""
    reviewer, request, _ = stub_env
    monkeypatch.setattr(share_service, "set_document_access_level", _raise_tier(400))

    with pytest.raises(ShareError) as excinfo:
        import asyncio

        asyncio.run(share_service.review_request(reviewer, request.id, approve=True))

    assert excinfo.value.status_code == 400
    assert request.status == "pending"


def test_reject_still_closes_request_when_document_absent(stub_env, monkeypatch):
    """拒绝路径不依赖文档存在性，必须继续可用（审核人自救济通道）。"""
    reviewer, request, _ = stub_env

    async def _boom(*_a, **_k):
        raise AssertionError("拒绝不应触碰层级变更")

    monkeypatch.setattr(share_service, "set_document_access_level", _boom)

    import asyncio

    row, published, deleted = asyncio.run(
        share_service.review_request(reviewer, request.id, approve=False, comment="文档已删")
    )
    assert row.status == "rejected"
    assert published is None and deleted is None


def test_cascade_update_is_scoped_to_one_document_pending_publish():
    """批量 UPDATE 必须同时限定 document_id / status=pending / intent=publish。

    少任何一个条件都会误伤：不限文档 → 关掉别的文档的申请；不限 status →
    覆盖已批准的结论；不限 intent → 把正在审批的"申请删除"也取消掉。
    """
    doc_id = uuid.uuid4()
    sql = str(
        _dead_document_update(doc_id).compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
        )
    )
    flat = " ".join(sql.split())
    assert f"document_id = '{doc_id}'" in flat
    assert "status = 'pending'" in flat
    # 历史行 intent 可能为 NULL，因此条件是 (intent IS NULL OR intent = 'publish')
    assert "intent IS NULL" in flat
    assert "intent = 'publish'" in flat
    assert "status='cancelled'" in flat.replace(" ", "") or "status = 'cancelled'" in flat
    assert "UPDATE share_requests" in flat


def test_cascade_returns_rowcount():
    """级联函数返回真实受影响行数（供删除路径记录日志）。"""
    import asyncio

    class _Result:
        rowcount = 3

    class _Session:
        async def execute(self, _stmt):
            return _Result()

    assert asyncio.run(
        cancel_publish_requests_for_deleted_document(_Session(), uuid.uuid4())
    ) == 3


def test_document_delete_cancels_requests_before_row_delete():
    """顺序钉子：必须先关申请再删 documents 行。

    share_requests.document_id 是 ON DELETE SET NULL —— 顺序反了，申请行
    就再也定位不到，缺陷会原样复现。
    """
    import inspect

    from app.services import document_query_service

    src = inspect.getsource(document_query_service.delete_document)
    cancel_at = src.find("cancel_publish_requests_for_deleted_document(")
    delete_at = src.find("delete(Document)")
    assert cancel_at != -1, "删除路径缺少对共享申请的级联关闭"
    assert delete_at != -1
    assert cancel_at < delete_at, "级联关闭必须在删除 documents 行之前执行"
