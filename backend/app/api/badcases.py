"""
Bad Case 回流 API（持续监控闭环的"人"这一端）.

    GET   /badcases            — 待审阅队列（可按 reason / status / severity 过滤）
    PATCH /badcases/batch      — 批量处置：按 id 列表或按 reason 一次性改状态
    PATCH /badcases/{id}       — 审阅：改状态、写结论、打标签
    GET   /badcases/stats      — 队列分布（按 reason / status 计数）+ 运行期指标

为什么单独成 API 而不是塞进 /feedback：
- /feedback 是**用户**的动作（点👍👎），本模块是**运营**的动作（审阅、定级、结案）；
- 两者的权限、过滤维度、状态机都不同，混在一个端点会让两边都变扭。

队列里的每一条都带 question + answer + sources 快照，审阅者无需回翻对话即可
复现问题现场 —— 这正是"回流"能沉淀成回归测试集的前提。
"""

import json
import uuid
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from app.db.badcase_models import BadCase
from app.db.postgres import get_db_session
from app.db.user_models import User
from app.services.monitoring_service import metrics_snapshot
from app.services.permissions import require_permission
from app.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["Bad Cases"])

_REASONS = ("citation_unsupported", "evidence_refused", "output_guard", "feedback_down")
_STATUSES = ("open", "triaged", "resolved", "wontfix")
# 单次批量处置的 id 上限：一次 UPDATE ... WHERE id IN (...) 打成几千个参数既会
# 拖慢响应，也让"点错一次改一片"的代价变大。
_BATCH_MAX_IDS = 500


# ── Schemas ──────────────────────────────────────────────────────────────────

class BadCaseItem(BaseModel):
    id: str
    reason: str
    severity: str
    intent: str | None
    question: str
    answer: str
    status: str
    resolution: str | None
    tags: str | None
    username: str | None
    conversation_id: str | None
    created_at: datetime
    detail: dict | None = None
    sources: list[dict] | None = None


class BadCaseListResponse(BaseModel):
    bad_cases: list[BadCaseItem]
    total: int


class BadCaseUpdateRequest(BaseModel):
    status: str | None = Field(default=None, description="open | triaged | resolved | wontfix")
    resolution: str | None = Field(default=None, max_length=4000)
    tags: str | None = Field(default=None, max_length=256)


class BadCaseStatsResponse(BaseModel):
    total: int
    by_reason: dict[str, int]
    by_status: dict[str, int]
    by_severity: dict[str, int]
    metrics: dict


class BadCaseBatchTriageRequest(BaseModel):
    """批量处置请求.

    为什么需要它（F6）：实测队列 144 条全部 ``open``，其中 136 条（94%）是同一个
    原因 ``citation_unsupported``。只有 ``PATCH /badcases/{id}`` 单条入口时，
    "把这批同因的全部 triage 掉"要么点 136 次、要么直接连库改 —— 前者没人做，
    后者绕过了审计。所以提供按 ``reason`` 一次处置的入口。

    两个作用域**二选一**（都填时以 ``ids`` 为准），且至少给一个：
    ``ids`` 是精确名单（适合逐条挑过之后一起结案），``reason`` 是"同因批量"。
    """

    ids: list[uuid.UUID] | None = Field(
        default=None,
        description=f"精确 id 名单（单次上限 {_BATCH_MAX_IDS} 条）；与 reason 二选一",
    )
    reason: str | None = Field(
        default=None,
        description=f"按回流原因批量：{' | '.join(_REASONS)}",
    )
    current_status: str | None = Field(
        default="open",
        description=(
            "按 reason 批量时只改动处于这些状态的记录；"
            "传 null 表示不限状态（会把已结案的也改掉，慎用）"
        ),
    )
    status: str = Field(..., description=f"目标状态：{' | '.join(_STATUSES)}")
    resolution: str | None = Field(default=None, max_length=4000)
    tags: str | None = Field(default=None, max_length=256)


class BadCaseBatchTriageResponse(BaseModel):
    updated: int
    status: str
    reason: str | None = None


# ── Helpers ──────────────────────────────────────────────────────────────────

def _safe_json(raw: str | None, fallback):
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return fallback


def _to_item(row: BadCase) -> BadCaseItem:
    return BadCaseItem(
        id=str(row.id),
        reason=row.reason,
        severity=row.severity,
        intent=row.intent,
        question=row.question,
        answer=row.answer,
        status=row.status,
        resolution=row.resolution,
        tags=row.tags,
        username=row.username,
        conversation_id=str(row.conversation_id) if row.conversation_id else None,
        created_at=row.created_at,
        detail=_safe_json(row.detail, None),
        sources=_safe_json(row.sources_snapshot, None),
    )


# ── GET /badcases ────────────────────────────────────────────────────────────

@router.get(
    "/badcases",
    response_model=BadCaseListResponse,
    summary="List bad cases (审阅队列)",
    description=(
        "Returns the bad-case review queue, newest first. Each entry carries a "
        "self-contained snapshot (question / answer / sources) so reviewers can "
        "reproduce the failure without opening the conversation."
    ),
)
async def list_bad_cases(
    user: Annotated[User, Depends(require_permission("audit.read"))],
    reason: str | None = Query(default=None, description="过滤回流原因"),
    status_filter: str | None = Query(default=None, alias="status", description="过滤状态"),
    severity: str | None = Query(default=None, description="过滤严重级别"),
    limit: int = Query(default=50, ge=1, le=500),
) -> BadCaseListResponse:
    from sqlalchemy import select

    async with get_db_session() as session:
        stmt = select(BadCase).order_by(BadCase.created_at.desc())
        if reason:
            stmt = stmt.where(BadCase.reason == reason)
        if status_filter:
            stmt = stmt.where(BadCase.status == status_filter)
        if severity:
            stmt = stmt.where(BadCase.severity == severity)
        rows = (await session.execute(stmt.limit(limit))).scalars().all()

    items = [_to_item(r) for r in rows]
    return BadCaseListResponse(bad_cases=items, total=len(items))


# ── PATCH /badcases/batch ────────────────────────────────────────────────────
#
# ⚠️ 必须声明在 `PATCH /badcases/{badcase_id}` **之前**：FastAPI 按注册顺序匹配，
# 否则 "batch" 会先被 `{badcase_id}` 捕获（UUID 解析失败 → 422），这个端点永远
# 不可达。

@router.patch(
    "/badcases/batch",
    response_model=BadCaseBatchTriageResponse,
    summary="Bulk triage bad cases (按 id 或按 reason)",
    description=(
        "Update many bad cases in one call. Scope is either an explicit `ids` "
        "list (max 500) or a `reason` filter — at least one is required, so a "
        "mistyped body can never rewrite the whole table. `current_status` "
        "narrows the reason-based scope (default: only `open`)."
    ),
)
async def batch_triage_bad_cases(
    body: BadCaseBatchTriageRequest,
    user: Annotated[User, Depends(require_permission("audit.read"))],
) -> BadCaseBatchTriageResponse:
    if body.status not in _STATUSES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"status 必须是 {_STATUSES} 之一",
        )
    if body.current_status is not None and body.current_status not in _STATUSES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"current_status 必须是 {_STATUSES} 之一（或 null）",
        )
    if not body.ids and not body.reason:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="必须给出 ids 或 reason —— 拒绝无作用域的全表更新",
        )
    if body.reason and body.reason not in _REASONS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"reason 必须是 {_REASONS} 之一",
        )
    if body.ids and len(body.ids) > _BATCH_MAX_IDS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"单次最多处置 {_BATCH_MAX_IDS} 条（收到 {len(body.ids)} 条）",
        )

    from sqlalchemy import update

    values: dict = {"status": body.status}
    if body.resolution is not None:
        values["resolution"] = body.resolution[:4000]
    if body.tags is not None:
        values["tags"] = body.tags[:256]

    stmt = update(BadCase).values(**values)
    if body.ids:
        stmt = stmt.where(BadCase.id.in_(body.ids))
    else:
        stmt = stmt.where(BadCase.reason == body.reason)
        if body.current_status is not None:
            stmt = stmt.where(BadCase.status == body.current_status)

    async with get_db_session() as session:
        result = await session.execute(stmt)
        updated = int(result.rowcount or 0)

    logger.info(
        "badcase batch triaged: updated=%d status=%s reason=%s ids=%s by=%s",
        updated, body.status, body.reason,
        (len(body.ids) if body.ids else None), user.username,
    )
    # 批量改状态是**运营动作**，必须留痕（谁、什么时候、按什么作用域改了多少条）
    try:
        from app.services.audit_service import record_audit

        await record_audit(
            "badcase.batch_triaged",
            user_id=user.id,
            username=user.username,
            resource_type="badcase",
            resource_id=body.reason or "ids",
            detail=(
                f"updated={updated}; status={body.status}; "
                f"current_status={body.current_status}; ids={len(body.ids) if body.ids else 0}"
            ),
        )
    except Exception:      # noqa: BLE001 — 审计失败不影响已完成的处置
        logger.warning("badcase batch triage audit failed", exc_info=True)

    return BadCaseBatchTriageResponse(
        updated=updated, status=body.status, reason=body.reason
    )


# ── PATCH /badcases/{id} ─────────────────────────────────────────────────────

@router.patch(
    "/badcases/{badcase_id}",
    response_model=BadCaseItem,
    summary="Triage a bad case (状态 / 结论 / 标签)",
    description=(
        "Update the review state of one bad case. `status` moves it along the "
        "open → triaged → resolved (or wontfix) state machine; `resolution` "
        "records the root cause and fix; `tags` is a free-form label "
        "(e.g. `召回缺失,阈值偏高`) used to cluster failures into themes."
    ),
)
async def update_bad_case(
    badcase_id: uuid.UUID,
    body: BadCaseUpdateRequest,
    user: Annotated[User, Depends(require_permission("audit.read"))],
) -> BadCaseItem:
    if body.status is not None and body.status not in _STATUSES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"status 必须是 {_STATUSES} 之一",
        )

    from sqlalchemy import select

    async with get_db_session() as session:
        row = (
            await session.execute(select(BadCase).where(BadCase.id == badcase_id))
        ).scalar_one_or_none()
        if row is None:
            raise HTTPException(status_code=404, detail="Bad case 不存在")

        if body.status is not None:
            row.status = body.status
        if body.resolution is not None:
            row.resolution = body.resolution
        if body.tags is not None:
            row.tags = body.tags[:256]

    logger.info(
        "badcase triaged: id=%s status=%s by=%s",
        badcase_id, body.status, user.username,
    )
    async with get_db_session() as session:
        row = (
            await session.execute(select(BadCase).where(BadCase.id == badcase_id))
        ).scalar_one()
    return _to_item(row)


# ── GET /badcases/stats ──────────────────────────────────────────────────────

@router.get(
    "/badcases/stats",
    response_model=BadCaseStatsResponse,
    summary="Bad Case 分布 + 运行期 RAG 指标",
    description=(
        "Aggregated bad-case distribution (by reason / status / severity) plus "
        "the in-process RAG quality metrics (evidence-gate refusal rate, "
        "citation pass rate, output-guard hit rate, stage latencies)."
    ),
)
async def bad_case_stats(
    user: Annotated[User, Depends(require_permission("audit.read"))],
) -> BadCaseStatsResponse:
    from sqlalchemy import func, select

    async with get_db_session() as session:
        total = (
            await session.execute(select(func.count()).select_from(BadCase))
        ).scalar_one()

        async def _group(field):
            stmt = select(field, func.count()).select_from(BadCase).group_by(field)
            return {
                str(k): int(v) for k, v in (await session.execute(stmt)).all()
            }

        by_reason = await _group(BadCase.reason)
        by_status = await _group(BadCase.status)
        by_severity = await _group(BadCase.severity)

    return BadCaseStatsResponse(
        total=int(total),
        by_reason=by_reason,
        by_status=by_status,
        by_severity=by_severity,
        metrics=metrics_snapshot(),
    )
