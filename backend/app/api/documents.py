"""
Document upload API router (Phase 2 / 企业落地第一阶段).

POST /upload  — Accept 1–N files, run the ingestion pipeline,
                return per-file status.

Authentication required. Uploaded documents are attributed to the current
user and, when provided, grouped into one of their knowledge-base collections.
"""

import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.services.permissions import require_permission
from app.config import get_settings
from app.db.models import DocumentStatus
from app.db.user_models import User
from app.schemas.document import DocumentResult, UploadResponse
from app.services.audit_service import record_audit
from app.services.document_service import (
    IngestionQueueFull,
    prepare_upload,
    reserve_ingestion_slots,
    schedule_ingestion,
)
from app.services.tenancy import effective_department_id, effective_tenant_id
from app.utils.file_utils import validate_document_upload
from app.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["Documents"])


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Accept documents for asynchronous ingestion",
    description=(
        "Accept one or more files and return immediately.\n\n"
        "The request only performs the fast work:\n"
        "1. Validated (size limit and supported format)\n"
        "2. Fingerprinted (SHA-256) and de-duplicated against the caller's own "
        "documents\n"
        "3. A `pending` document row is created\n\n"
        "The heavy pipeline — parser, per-image OCR / table recognition / vision, "
        "recursive chunking, BGE embedding, Qdrant + PostgreSQL writes — runs as a "
        "background task. A 13 MB document takes 7+ minutes, so holding the HTTP "
        "request open for it would be wrong: closing the tab would silently discard "
        "the work and intermediate proxies would cut the connection.\n\n"
        "Track progress with `GET /documents` (`status` + `current_stage` + "
        "`embedded_chunks` / `total_chunks`). Terminal states are `completed`, "
        "`failed` and `already_exists`.\n\n"
        "Optionally pass `collection_id` (form field) to group the upload into "
        "one of the caller's knowledge-base collections.\n\n"
        "Returns 202 with a per-file entry: `already_exists` when the identical "
        "file was indexed before, otherwise `pending`."
    ),
)
async def upload_documents(
    files: list[UploadFile] = File(
        ...,
        description="One or more files (max 50 MB each).",
    ),
    collection_id: uuid.UUID | None = Form(
        None,
        description="Optional knowledge-base collection to group the upload into.",
    ),
    access_level: str | None = Form(
        None,
        description=(
            "Document ACL（第二层隔离）：private=仅本人（默认按系统配置）/ "
            "department=同部门 / tenant=全租户共享。"
        ),
    ),
    company_id: str | None = Form(
        None,
        description=(
            "文档归属的公司 tenant_id（平台管理员**必填**，且限其自建测试公司；"
            "其余角色忽略，恒归属本公司）。"
        ),
    ),
    user: User = Depends(require_permission("document.write")),
) -> UploadResponse:
    settings = get_settings()

    # ── Guard: file count ─────────────────────────────────────────────────────
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one file must be provided.",
        )

    if len(files) > settings.MAX_FILES_PER_UPLOAD:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Too many files. Maximum {settings.MAX_FILES_PER_UPLOAD} "
                f"files per request, received {len(files)}."
            ),
        )

    try:
        max_file_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
        # Starlette tracks multipart file sizes from parsed bytes, independently of client headers.
        size = sum(
            min(f.size, max_file_bytes + 1) if f.size is not None else max_file_bytes + 1
            for f in files
        )
        with reserve_ingestion_slots(
            len(files), capacity=settings.MAX_PENDING_INGESTIONS,
            size=size, byte_capacity=settings.MAX_PENDING_INGESTION_MB * 1024 * 1024,
        ):
            return await _accept_upload(files, collection_id, access_level, company_id, user, settings)
    except IngestionQueueFull:
        raise HTTPException(
            status_code=429, detail="入库队列已满，请稍后重试或减少本次上传文件数。",
            headers={"Retry-After": "30"},
        ) from None


async def _accept_upload(files, collection_id, access_level, company_id, user, settings) -> UploadResponse:
    # ── Guard: collection belongs to the caller ───────────────────────────────
    if collection_id is not None:
        from app.db.postgres import get_db_session
        from app.db.user_models import Collection

        async with get_db_session() as session:
            col = await session.get(Collection, collection_id)
        if col is None or col.owner_id != user.id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="集合不存在或不属于当前用户",
            )

    # ── Validate and buffer all files before starting the pipeline ────────────
    # This ensures we reject invalid uploads immediately, before any DB writes.
    file_payloads: list[tuple[str, bytes]] = []

    for upload in files:
        raw_filename = upload.filename or "unknown.ext"
        # Sanitize against path traversal (handles both / and \ regardless of OS)
        filename = raw_filename.replace("\\", "/").split("/")[-1]
        logger.info("Received upload: '%s' (content-type=%s)", filename, upload.content_type)

        try:
            content = await validate_document_upload(upload, settings)
        except HTTPException:
            raise  # propagate validation errors as-is
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Could not read file '{filename}': {exc}",
            ) from exc

        file_payloads.append((filename, content))

    # ── 三层知识库：上传层级必须过权限矩阵 ────────────────────────────────────
    # 以前 access_level 是"表单说了算"的：普通员工上传时带上 tenant 就能把
    # 文档直接发布到公司知识库，整张权限矩阵被绕过。这里按同一份矩阵校验，
    # 未授权的层级一律 403 并提示改用「申请共享」。
    from app.services.permissions import has_permission
    from app.services.tenancy import (
        ACCESS_DEPARTMENT,
        ACCESS_TENANT,
        DEFAULT_DOCUMENT_ACCESS_LEVEL,
        access_scope_name,
        is_platform_admin,
        is_valid_tenant_id,
        normalize_access_level,
        normalize_tenant_id,
        publish_requirement,
    )

    is_admin = is_platform_admin(user)

    # ── 决策 6：平台管理员上传**必须**显式指定归属公司 ───────────────────────
    # admin 的 effective_tenant_id 是 "default"（历史占位租户，不属于任何注册公司），
    # 而它的 request_scope 本身包含 default —— 也就是说 admin **看得见**自己这块空间
    # 里的文档（/companies/accessible 里 default 的 doc_count 就是实证）。所以决策 6
    # 的实质不是"把 admin 关在测试公司里"，而是"不许落到随机的占位租户"：
    #   · 必须显式选择（不选 → 400）；
    #   · 不能选别人的公司（越界 → 403）；
    #   · 合法目标 = 调用者自己的所属租户（对 admin 而言就是 default，前端显示
    #     为「管理员」）∪ 自建测试公司集合。
    # 不放行 default 会造成"看得见、点了必 403"的假选项，因此这里按可见性放行。
    #
    # 判据顺序按一条原则排列：**自己的空间永远可以传**。所以「选的就是自己」
    # 这条先判、命中即放行，与调用者有没有创建过公司无关（不是"创建过公司才有
    # 资格传"）；没创建过公司只在"没选 / 选了别人的"时才构成 400 / 403。
    upload_tenant_id = effective_tenant_id(user)
    if is_admin:
        from app.services.company_registry import tenant_ids_created_by

        owned = await tenant_ids_created_by(user.id)
        chosen = (company_id or "").strip()
        # ⚠️ 空串必须先排除：normalize_tenant_id("") 会回落成 "default"，若在这
        # 里参与比较，"未选择"会被误判成"选了自己"从而绕过下面的 400。
        #
        # 【T5 上线前修复】**非空但非法**的串同样不能进入比较：normalize_tenant_id
        # 会把 "@@@随便@@@" 一律归一化成 "default"，与 admin 的 upload_tenant_id
        # 相等 ⇒ 又被判成"选了自己"，400 / 403 双双失效、文档静默落到 default。
        # 因此"给了标识"这件事必须先用**不归一化**的校验确认成真。
        if chosen and not is_valid_tenant_id(chosen):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="归属公司标识不合法",
            )
        chosen_is_self = bool(chosen) and normalize_tenant_id(chosen) == upload_tenant_id

        if chosen_is_self:
            # 「管理员」（default）就是 admin 自己的空间：不在 owned 里，但与它的
            # effective_tenant_id 相同，属于恒合法的归属目标——即便它一家公司都没
            # 创建过，也允许上传到这里。
            upload_tenant_id = normalize_tenant_id(chosen)
        else:
            if not owned:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="暂无测试公司，请先创建公司",
                )
            if not chosen:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="请选择归属公司",
                )
            if chosen not in owned:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="只能上传到你创建的测试公司或管理员空间",
                )
            upload_tenant_id = chosen

    if access_level is None or not str(access_level).strip():
        # admin 默认落「公司库」（测试公司内成员才检索得到素材）；其余角色沿用
        # 系统默认（个人库）。两者都只在上传者未显式指定层级时生效。
        default_level = (
            ACCESS_TENANT if is_admin else DEFAULT_DOCUMENT_ACCESS_LEVEL
        )
        target_level = normalize_access_level(default_level)
    else:
        raw_level = str(access_level).strip().lower()
        if raw_level not in {"private", "department", "tenant"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="知识库层级不合法：只能是 private（个人）/ department（部门）/ tenant（公司）",
            )
        target_level = raw_level

    required_permission = publish_requirement(target_level)
    if required_permission and not has_permission(user, required_permission):
        needs = (
            "部门负责人"
            if target_level == ACCESS_DEPARTMENT
            else "知识库管理员"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"上传到{access_scope_name(target_level)}需要「{needs}」及以上权限。"
                "你可以先上传到个人知识库，再在文档上提交「申请共享」。"
            ),
        )

    # 部门库必须落在上传者的部门里；个人库 / 公司库不需要部门归属
    upload_department_id = (
        effective_department_id(user) if target_level == ACCESS_DEPARTMENT else None
    )
    # 不变量：department ⇒ department_id 非空。上传者无部门归属时（典型是平台
    # 管理员 / 未分配部门的账号）**绝不静默落库**成 "department + NULL" —— 那种
    # 文档连 owner 都检索不到（只有层级没有部门的退化态）。前置拦截给用户可见的
    # 4xx，而不是让它变成一个查不出来的静默缺陷。
    if target_level == ACCESS_DEPARTMENT and upload_department_id is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "上传到部门知识库需要你已归属某个部门；当前账号没有部门归属。"
                "你可以改为上传到个人知识库 / 公司知识库，或联系管理员为你分配部门。"
            ),
        )

    # ── 快速受理：判重 + 建行（毫秒级），重活丢后台 ───────────────────────────
    # 以前这里 await 整条管线，一份 13 MB 文档要把 HTTP 连接挂住 7 分钟以上；
    # 用户关掉页面就等于什么都没发生，代理/网关也容易在途中把连接掐断。现在
    # 只做"判重 + 落 PENDING 行"，随后立即返回 202，进度由 GET /documents 暴露
    # 的 current_stage 驱动前端轮询（前端本就在轮询处理中的文档）。
    logger.info(
        "Accepted upload for %d file(s) user=%s collection=%s level=%s",
        len(file_payloads), user.username, collection_id, target_level,
    )

    results: list[DocumentResult] = []
    for filename, content in file_payloads:
        prep = await prepare_upload(
            filename,
            content,
            owner_id=user.id,
            collection_id=collection_id,
            # 三层隔离：非 admin 恒归属本公司；admin 归属其选定的自建测试公司
            # （决策 6，见上方 upload_tenant_id）；层级由权限矩阵裁决后的
            # target_level 决定。
            tenant_id=upload_tenant_id,
            department_id=upload_department_id,
            access_level=target_level,
        )
        if prep.done:
            results.append(prep.result)  # type: ignore[arg-type]  # 已存在 / 正在处理中
            continue
        results.append(
            schedule_ingestion(
                prep,
                filename,
                content,
                owner_id=user.id,
                collection_id=collection_id,
            )
        )

    accepted = sum(1 for r in results if r.status == DocumentStatus.PENDING)
    response = UploadResponse(
        total=len(results),
        # 语义：succeeded 现在指"已受理、会在后台跑完"，不再是"已入库完成"。
        # 真实入库结果通过 GET /documents 的 status/current_stage 回看。
        succeeded=accepted,
        failed=0,
        documents=results,
    )

    logger.info(
        "Upload accepted — total=%d scheduled=%d deduplicated=%d",
        response.total, accepted, response.total - accepted,
    )

    await record_audit(
        "document.upload",
        user_id=user.id,
        username=user.username,
        resource_type="document",
        resource_id=",".join(str(r.document_id) for r in response.documents)[:2000],
        detail=(
            f"files={[f for f, _ in file_payloads]}; "
            f"accepted={accepted}; deduplicated={response.total - accepted}"
        ),
    )

    return response
