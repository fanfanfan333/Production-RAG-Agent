"""Coordinator service: bounded fan-out, persistence, cancellation, reconciliation."""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from app.coordination.forgeflow_client import (
    ForgeFlowClient,
    ForgeFlowRejected,
    ForgeFlowUnavailable,
    forgeflow_state,
)
from app.coordination.planner import Plan, SubTask, plan_request
from app.coordination.web_research import (
    ControlledWebResearch,
    ResearchUnavailable,
    UnsafeUrl,
)
from app.db.user_models import User
from app.utils.logging import get_logger

logger = get_logger(__name__)

TERMINAL_STATUSES = frozenset(
    {"completed", "partial_failure", "failed", "stopped", "unavailable", "interrupted"}
)
ACTIVE_STATUSES = frozenset({"queued", "running", "awaiting_approval"})
_CODE_APPROVAL_STATUSES = frozenset({"awaiting_approval", "pending_approval"})

#: Storage/transport ceilings. A single web page can carry 20k characters; the
#: same text would otherwise be written twice (result + event) and re-sent on
#: every list request. These bound what is persisted, while the source URL and
#: ``truncated`` flag keep the loss visible.
MAX_STORED_PAGE_CHARS = 8000
MAX_ANSWER_EVIDENCE_CHARS = 4000
MAX_EVENT_TEXT_CHARS = 600
MAX_HANDOFF_BYTES = 32768
MAX_HANDOFF_ITEMS = 6


def _now() -> datetime:
    return datetime.now(timezone.utc)


class CoordinationConflict(RuntimeError):
    """The task is in a state that cannot accept this operation."""


class CoordinationService:
    def __init__(
        self,
        repository,
        *,
        settings=None,
        forgeflow_factory: Callable[..., ForgeFlowClient] = ForgeFlowClient,
        research_factory: Callable[..., ControlledWebResearch] = ControlledWebResearch,
        document_runner: Callable[..., Awaitable[Any]] | None = None,
    ) -> None:
        self.repository = repository
        self.settings = settings
        self._forgeflow_factory = forgeflow_factory
        self._research_factory = research_factory
        self._document_runner = document_runner
        # One ceiling for the service, not one per request: several tasks may be
        # admitted concurrently and must still not exceed the global fan-out.
        self._semaphore = asyncio.Semaphore(
            max(1, int(self._settings().COORDINATION_MAX_CONCURRENCY))
        )

    def _settings(self):
        if self.settings is not None:
            return self.settings
        from app.config import get_settings

        return get_settings()

    async def create(
        self,
        *,
        user: User,
        query: str,
        idempotency_key: str,
        kind: str = "auto",
        collection_id: uuid.UUID | None = None,
    ) -> tuple[dict, bool]:
        key = (idempotency_key or "").strip()
        if not 8 <= len(key) <= 128:
            raise ValueError("幂等键长度必须为 8–128 字符")
        settings = self._settings()
        plan = plan_request(
            query,
            kind=kind,
            document_timeout=float(settings.COORDINATION_DOCUMENT_TIMEOUT_SECONDS),
            research_timeout=float(settings.COORDINATION_RESEARCH_TIMEOUT_SECONDS),
            code_timeout=float(settings.COORDINATION_CODE_TIMEOUT_SECONDS),
            # 扇出上限来自配置（F2）：原先 planner 里写死 MAX_SUBTASKS = 4，
            # COORDINATION_MAX_SUBTASKS 改了不生效。这里传入运维值，planner 保持
            # 零依赖（它只认参数）。
            max_subtasks=int(
                getattr(settings, "COORDINATION_MAX_SUBTASKS", 4) or 4
            ),
        )
        plan, degradations = self._apply_capability_fallbacks(
            plan, settings=settings, kind=kind
        )
        plan_record = {
            "reason": plan.reason,
            "subtasks": [asdict(item) for item in plan.subtasks],
            "collection_id": str(collection_id) if collection_id else None,
        }
        if degradations:
            plan_record["degradations"] = degradations
        task, created = await self.repository.create_or_get(
            tenant_id=str(user.tenant_id),
            user_id=user.id,
            idempotency_key=key,
            request_text=" ".join(query.split()),
            requested_kind=kind,
            plan=plan_record,
        )
        if not created and (
            task["request_text"] != " ".join(query.split())
            or task["requested_kind"] != kind
            or (task.get("plan") or {}).get("collection_id") != (str(collection_id) if collection_id else None)
        ):
            raise CoordinationConflict("幂等键已用于不同的任务请求")
        if created:
            await self.repository.append_event(
                uuid.UUID(task["id"]),
                "task.accepted",
                {
                    "status": "queued",
                    "subtasks": list(plan.kinds),
                    "reason": plan.reason,
                },
            )
        return task, created

    def _apply_capability_fallbacks(
        self, plan: Plan, *, settings, kind: str
    ) -> tuple[Plan, list[dict]]:
        """Replace specialists whose capability is not configured.

        ``auto`` may route a request to web research on a plain marker, but an
        unconfigured ``WEB_SEARCH_ENDPOINT`` means that child can only ever end
        as ``unavailable`` — the user would get "service unavailable" for a
        question the document path can still answer. Degrade the plan *before*
        it is persisted so the stored plan is what actually runs.

        An explicit ``kind`` is never rewritten: a caller who asked for research
        must see the honest "not configured" result, not a silent substitution.
        """
        if (kind or "auto").strip().lower() != "auto" or "research" not in plan.kinds:
            return plan, []
        if (getattr(settings, "WEB_SEARCH_ENDPOINT", "") or "").strip():
            return plan, []
        kinds = list(dict.fromkeys("document" if item == "research" else item for item in plan.kinds))
        if not kinds:  # pragma: no cover - plan_request never emits an empty plan
            return plan, []
        timeout_by_kind = {item.kind: item.timeout_seconds for item in plan.subtasks}
        subtasks = tuple(
            SubTask(
                kind=item,
                objective=plan.subtasks[0].objective,
                timeout_seconds=float(timeout_by_kind.get(item, 180.0)),
                depends_on=tuple(other for other in kinds if other != "code")
                if item == "code"
                else (),
            )
            for item in kinds
        )
        return (
            Plan(
                subtasks=subtasks,
                reason=plan.reason + "；WEB_SEARCH_ENDPOINT 未配置，联网子任务降级为文档问答",
                default_document=plan.default_document,
            ),
            [{"from": "research", "to": "document", "why": "WEB_SEARCH_ENDPOINT 未配置"}],
        )

    async def get_owned(self, task_id: uuid.UUID, user: User) -> dict:
        task = await self.repository.get(task_id)
        if (
            task is None
            or task["tenant_id"] != str(user.tenant_id)
            or task["user_id"] != str(user.id)
        ):
            raise LookupError("task not found")
        return task

    async def list_owned(self, user: User, limit: int = 30) -> list[dict]:
        return await self.repository.list_for_owner(
            str(user.tenant_id), user.id, limit=limit
        )

    async def events(self, task_id: uuid.UUID, user: User, after_seq: int = 0) -> list[dict]:
        await self.get_owned(task_id, user)
        return await self.repository.list_events(task_id, after_seq=after_seq)

    def _forgeflow(self, token: str) -> ForgeFlowClient:
        settings = self._settings()
        return self._forgeflow_factory(
            base_url=settings.FORGEFLOW_BASE_URL,
            token=token,
            timeout_seconds=float(settings.COORDINATION_STATUS_RECONCILE_TIMEOUT_SECONDS),
        )

    async def link_forgeflow(self, user: User, *, token: str) -> dict:
        from sqlalchemy.exc import IntegrityError
        identity = await self._forgeflow(token).identity()
        if (not isinstance(identity, dict) or set(identity) != {"tenant_id", "user_id"}
                or any(not isinstance(value, str) or not value.strip() or len(value) > 128 for value in identity.values())):
            raise ForgeFlowUnavailable("ForgeFlow 身份响应无效")
        try:
            await self.repository.set_link(str(user.tenant_id), user.id, identity)
        except IntegrityError as exc:
            raise CoordinationConflict("该 ForgeFlow 账号已关联其他用户") from exc
        return identity

    async def unlink_forgeflow(self, user: User) -> None:
        await self.repository.remove_link(str(user.tenant_id), user.id)

    def _research(self) -> ControlledWebResearch:
        settings = self._settings()
        return self._research_factory(
            search_endpoint=settings.WEB_SEARCH_ENDPOINT,
            search_api_key=settings.WEB_SEARCH_API_KEY,
            timeout_seconds=float(settings.WEB_RESEARCH_TIMEOUT_SECONDS),
        )

    async def run(
        self,
        task_id: uuid.UUID,
        *,
        user: User,
        forgeflow_token: str = "",
        user_scope=None,
    ) -> dict:
        """Execute a queued task and never leave it stuck in ``running``.

        The API worker is fire-and-forget: anything that escapes the per-subtask
        ``try`` (event-log outage, aggregation bug, a failed final write) would
        otherwise leave the row in ``running`` forever, and ``stop`` cannot
        rescue it because the worker is gone. Persist an honest terminal state
        here before re-raising.
        """
        try:
            return await self._run_claimed(
                task_id, user=user, forgeflow_token=forgeflow_token, user_scope=user_scope
            )
        except Exception as exc:
            logger.exception("coordination worker failed for task %s", task_id)
            await self._persist_worker_failure(task_id, exc, user=user)
            raise

    async def _persist_worker_failure(
        self, task_id: uuid.UUID, exc: BaseException, *, user: User
    ) -> None:
        """Best-effort terminal write for a crashed worker.

        Only a task this worker actually claimed is touched: a crash before
        ``claim_start`` (or a rejected foreign task) must not fail someone
        else's queued work.
        """
        try:
            task = await self.repository.get(task_id)
            if (
                not task
                or task.get("status") != "running"
                or task.get("tenant_id") != str(user.tenant_id)
                or task.get("user_id") != str(user.id)
            ):
                return
            error = f"worker 异常终止：{type(exc).__name__}: {exc}"[:1000]
            fields = {"status": "failed", "error": error, "finished_at": _now()}
            try:
                await self.repository.update(
                    task_id,
                    fields=fields,
                    event={
                        "type": "task.finished",
                        "data": {"status": "failed", "error": error},
                    },
                )
            except Exception:  # noqa: BLE001 - the event log itself may be the failure
                # The status write must not depend on the very subsystem that
                # just died, otherwise the task stays "running" anyway.
                logger.warning(
                    "event log unavailable while persisting crash for task %s; "
                    "writing terminal status without an event",
                    task_id,
                )
                await self.repository.update(task_id, fields=fields)
        except Exception:  # noqa: BLE001 - the original failure is already surfaced
            logger.exception("could not persist worker failure for task %s", task_id)

    async def _run_claimed(
        self,
        task_id: uuid.UUID,
        *,
        user: User,
        forgeflow_token: str = "",
        user_scope=None,
    ) -> dict:
        """Execute a queued task. Safe to call only once from the API worker."""
        task = await self.get_owned(task_id, user)
        if not await self.repository.claim_start(task_id):
            return await self.get_owned(task_id, user)
        saved_subtasks = task["plan"]["subtasks"]
        legacy_dependencies = tuple(item["kind"] for item in saved_subtasks if item["kind"] != "code")
        plan = Plan(
            subtasks=tuple(
                SubTask(**{**item, "depends_on": tuple(item.get("depends_on", legacy_dependencies if item["kind"] == "code" else ()))})
                for item in saved_subtasks
            ),
            reason=str(task["plan"].get("reason") or ""),
        )
        async def one(subtask, handoff_results=None) -> dict:
            async with self._semaphore:
                fresh = await self.repository.get(task_id)
                if fresh and fresh.get("stop_requested"):
                    return {
                        "kind": subtask.kind,
                        "status": "stopped",
                        "error": "任务已请求停止",
                        "duration_ms": 0,
                    }
                await self.repository.append_event(
                    task_id,
                    "subtask.started",
                    {"kind": subtask.kind, "objective": subtask.objective},
                )
                started = asyncio.get_running_loop().time()
                try:
                    if subtask.kind == "code" and task.get("requested_kind") == "code":
                        inferred = plan_request(subtask.objective, kind="auto")
                        if not inferred.default_document and any(kind != "code" for kind in inferred.kinds):
                            raise RuntimeError("请求还需要文档或联网任务，单独代码模式无法传递前置结果")
                    async with asyncio.timeout(subtask.timeout_seconds):
                        payload = await self._execute(
                            subtask,
                            user=user,
                            task_id=task_id,
                            collection_id=self._collection_id(task),
                            forgeflow_token=forgeflow_token,
                            user_scope=user_scope,
                            handoff_results=handoff_results,
                        )
                    result = {
                        "kind": subtask.kind,
                        "status": payload.pop("status", "completed"),
                        "duration_ms": round(
                            (asyncio.get_running_loop().time() - started) * 1000, 1
                        ),
                        **payload,
                    }
                except TimeoutError:
                    result = {
                        "kind": subtask.kind,
                        "status": "timeout",
                        "error": f"{subtask.kind} 超过 {subtask.timeout_seconds:g}s 未完成",
                        "duration_ms": round(
                            (asyncio.get_running_loop().time() - started) * 1000, 1
                        ),
                    }
                except (
                    ForgeFlowUnavailable,
                    ForgeFlowRejected,
                    ResearchUnavailable,
                    UnsafeUrl,
                    RuntimeError,
                    ValueError,
                ) as exc:
                    result = {
                        "kind": subtask.kind,
                        "status": "unavailable"
                        if isinstance(exc, (ForgeFlowUnavailable, ResearchUnavailable))
                        else "failed",
                        "error": str(exc)[:1000],
                        "duration_ms": round(
                            (asyncio.get_running_loop().time() - started) * 1000, 1
                        ),
                    }
                except Exception as exc:  # noqa: BLE001 - persisted, never swallowed
                    logger.exception("coordination subtask failed: %s", exc)
                    result = {
                        "kind": subtask.kind,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}"[:1000],
                        "duration_ms": round(
                            (asyncio.get_running_loop().time() - started) * 1000, 1
                        ),
                    }
                if subtask.kind == "code" and result["status"] in {"timeout", "unavailable", "failed"}:
                    current = await self.repository.get(task_id)
                    if current and current.get("stop_requested") and not current.get("execution_id") and (current.get("plan") or {}).get("forgeflow_identity"):
                        try:
                            client = self._forgeflow(forgeflow_token)
                            await self._verify_forgeflow_identity(current, client)
                            remote = await client.get_request(str(task_id))
                            await self.repository.update(task_id, fields={"execution_id": remote.run_id})
                            await client.abort(remote.run_id)
                            current = await self.repository.get(task_id)
                        except (ForgeFlowUnavailable, ForgeFlowRejected) as exc:
                            await self.repository.append_event(task_id, "code.abort_failed", {"error": str(exc)})
                    if current and current.get("execution_id"):
                        result["status"] = "running"
                        result["execution_id"] = current["execution_id"]
                await self.repository.append_event(
                    task_id, "subtask.finished", self._event_view(result)
                )
                return result

        if any(item.kind == "code" for item in plan.subtasks) and any(item.kind != "code" for item in plan.subtasks):
            prerequisites = [item for item in plan.subtasks if item.kind != "code"]
            code_tasks = [item for item in plan.subtasks if item.kind == "code"]
            results = list(await asyncio.gather(*(one(item) for item in prerequisites)))
            dependency_status = {item["kind"]: item.get("status") for item in results}
            if code_tasks and (any(not code.depends_on for code in code_tasks) or any(dependency_status.get(dep) != "completed" for code in code_tasks for dep in code.depends_on)):
                results.extend({"kind": "code", "status": "failed", "error": "前置文档或联网任务未完成，代码任务未执行", "duration_ms": 0} for _ in code_tasks)
            elif code_tasks and prerequisites:
                evidence, handoff_error = await self._build_handoff(
                    results, user=user, user_scope=user_scope
                )
                if handoff_error:
                    results.extend({"kind": "code", "status": "failed", "error": handoff_error, "duration_ms": 0} for _ in code_tasks)
                elif (not evidence
                        or any(len(item["source"].encode("utf-8")) > 512 for item in evidence)
                        or len(json.dumps(evidence, ensure_ascii=False).encode("utf-8")) > MAX_HANDOFF_BYTES):
                    results.extend({"kind": "code", "status": "failed", "error": "前置结果为空或超出交接上限，代码任务未执行", "duration_ms": 0} for _ in code_tasks)
                else:
                    results.extend(await asyncio.gather(*(one(item, evidence) for item in code_tasks)))
            else:
                results.extend(await asyncio.gather(*(one(item) for item in code_tasks)))
        else:
            results = list(await asyncio.gather(*(one(item) for item in plan.subtasks)))
        final_status = self._aggregate_status(results, task_id, await self.repository.get(task_id))
        return await self.repository.update(
            task_id,
            fields={
                "status": final_status,
                "result": {"subtasks": results, "summary": self._summary(results)},
                "finished_at": _now() if final_status in TERMINAL_STATUSES else None,
            },
            event={
                "type": "task.finished" if final_status in TERMINAL_STATUSES else "task.pending",
                "data": {"status": final_status, "summary": self._summary(results)},
            },
        )

    def _collection_id(self, task: dict) -> uuid.UUID | None:
        raw = (task.get("plan") or {}).get("collection_id")
        try:
            return uuid.UUID(str(raw)) if raw else None
        except (ValueError, TypeError):
            return None

    async def _build_handoff(
        self, results: list[dict], *, user: User, user_scope
    ) -> tuple[list[dict], str]:
        """Build the evidence a code task may receive, or explain why it must not.

        Research pages are copied verbatim (bounded). From a document result only
        what the user has already been shown is forwarded — the answer and the
        sanitized citation snippets — and every cited document id is re-checked
        against the *current* scope, so a document revoked mid-flight can never
        ride into the code sandbox.
        """
        evidence: list[dict] = []
        cited: list[dict] = []
        for result in results:
            if result.get("kind") == "research":
                for page in (result.get("pages") or [])[:3]:
                    content = str(page.get("text") or "")
                    source = str(page.get("url") or "")
                    bounded = content.encode("utf-8")[:9000].decode("utf-8", errors="ignore")
                    if source and bounded.strip():
                        evidence.append(
                            {
                                "kind": "research",
                                "source": source,
                                "content": bounded,
                                "truncated": bool(page.get("truncated")) or bounded != content,
                            }
                        )
            elif result.get("kind") == "document":
                answer = str(result.get("answer") or "")
                if answer.strip():
                    evidence.append(
                        {
                            "kind": "document",
                            "source": "document-qa-answer",
                            "content": answer[:MAX_ANSWER_EVIDENCE_CHARS],
                            "truncated": len(answer) > MAX_ANSWER_EVIDENCE_CHARS,
                        }
                    )
                for source in (result.get("sources") or [])[:3]:
                    snippet = " ".join(str(source.get("text_snippet") or "").split())
                    label = " ".join(str(source.get("filename") or "").split())
                    if not snippet or not label:
                        continue
                    cited.append(source)
                    location = str(source.get("location") or "").strip()
                    evidence.append(
                        {
                            "kind": "document",
                            "source": f"{label}#{location}" if location else label,
                            "content": snippet,
                            "truncated": False,
                        }
                    )
        error = await self._recheck_document_access(cited, user=user, user_scope=user_scope)
        return evidence[:MAX_HANDOFF_ITEMS], error

    async def _recheck_document_access(
        self, cited: list[dict], *, user: User, user_scope
    ) -> str:
        ids = {str(item.get("document_id")) for item in cited if item.get("document_id")}
        if not ids:
            return ""
        base = getattr(user_scope, "base", None)
        if base is None:
            return "缺少文档权限范围，代码任务未执行"
        try:
            wanted = [uuid.UUID(raw) for raw in ids]
        except (ValueError, TypeError):
            return "文档引用标识无效，代码任务未执行"
        from app.db.models import Document
        from app.db.postgres import get_db_session
        from app.services.tenancy import can_access_document

        async with get_db_session() as session:
            for doc_id in wanted:
                doc = await session.get(Document, doc_id)
                if doc is None or not can_access_document(
                    doc,
                    user,
                    owner_id=base.owner_id,
                    tenant_ids=base.tenant_ids,
                    owns_tenant_ids=base.owns_tenant_ids,
                ):
                    return "引用文档的访问权限在交接时已变化，代码任务未执行"
        return ""

    @staticmethod
    def _event_view(result: dict) -> dict:
        """Compact copy of a subtask result for the event log.

        ``result`` is the authoritative record; writing the full web page text a
        second time into ``subtask.finished`` doubles storage and every
        ``GET /events`` response for no extra information.
        """
        view = dict(result)
        pages = view.pop("pages", None)
        if pages:
            view["pages"] = [
                {
                    "url": page.get("url"),
                    "title": str(page.get("title") or "")[:200],
                    "text_preview": str(page.get("text") or "")[:MAX_EVENT_TEXT_CHARS],
                    "truncated": bool(page.get("truncated")),
                }
                for page in pages[:3]
            ]
        if "answer" in view:
            answer = str(view.get("answer") or "")
            view["answer"] = answer[:MAX_EVENT_TEXT_CHARS]
            view["answer_truncated"] = len(answer) > MAX_EVENT_TEXT_CHARS
        return view

    async def _execute(
        self,
        subtask,
        *,
        user: User,
        task_id: uuid.UUID,
        collection_id: uuid.UUID | None,
        forgeflow_token: str,
        user_scope=None,
        handoff_results=None,
    ) -> dict:
        if subtask.kind == "document":
            runner = self._document_runner
            if runner is None:
                from app.coordination.document_agent import answer_document_question

                runner = answer_document_question
            answer = await runner(
                query=subtask.objective,
                user=user,
                collection_id=collection_id,
                user_scope=user_scope,
            )
            conversation_id = getattr(answer, "conversation_id", None)
            if conversation_id:
                await self.repository.update(
                    task_id, fields={"conversation_id": uuid.UUID(str(conversation_id))}
                )
            return {
                "status": "completed",
                "answer": getattr(answer, "answer", ""),
                "sources": list(getattr(answer, "sources", []) or []),
                "intent": getattr(answer, "intent", "knowledge_qa"),
            }
        if subtask.kind == "research":
            return await self._execute_research(subtask.objective)
        if subtask.kind == "code":
            return await self._execute_code(
                subtask.objective,
                task_id=task_id,
                token=forgeflow_token,
                timeout_seconds=subtask.timeout_seconds,
                handoff_results=handoff_results,
            )
        raise ValueError(f"unknown subtask kind: {subtask.kind}")

    async def _execute_code(
        self, objective: str, *, task_id: uuid.UUID, token: str, timeout_seconds: float,
        handoff_results=None,
    ) -> dict:
        client = self._forgeflow(token)
        identity = await client.identity()
        task = await self.repository.get(task_id)
        plan = dict(task.get("plan") or {})
        plan["forgeflow_identity"] = identity
        if handoff_results:
            plan["requires_identity_link"] = True
        if handoff_results:
            async with self.repository.locked_link(task["tenant_id"], uuid.UUID(task["user_id"])) as linked:
                if not linked or linked != identity:
                    raise ForgeFlowUnavailable("ForgeFlow 账号未关联或凭证与关联身份不一致")
                await self.repository.update(task_id, fields={"plan": plan})
                run = await client.create_task(intent=objective, request_key=str(task_id),
                                               context={"handoff_results": handoff_results})
        else:
            await self.repository.update(task_id, fields={"plan": plan})
            run = await client.create_task(intent=objective, request_key=str(task_id))
        await self.repository.update(
            task_id,
            fields={"execution_id": run.run_id},
            event={
                "type": "code.accepted",
                "data": {"run_id": run.run_id, "status": run.status,
                         "sources": [{"kind": item["kind"], "source": item["source"], "truncated": item["truncated"]} for item in (handoff_results or [])]},
            },
        )
        current = await self.repository.get(task_id)
        if current and current.get("stop_requested"):
            await client.abort(run.run_id)
        deadline = asyncio.get_running_loop().time() + max(1.0, timeout_seconds - 5)
        latest = run
        while (
            latest.status.lower() in {"queued", "running", "pending"}
            and asyncio.get_running_loop().time() < deadline
        ):
            await asyncio.sleep(1.0)
            latest = await client.get_run(run.run_id)
        state = forgeflow_state(latest)
        payload = {
            "status": state,
            "execution_id": latest.run_id,
            "forgeflow_status": latest.status,
            "outcome": latest.outcome,
            "codeplane": latest.codeplane,
            "artifacts": latest.artifacts,
            "errors": latest.errors,
        }
        if state == "running":
            payload["status"] = "running"
            payload["error"] = "代码任务在时限内未到终态；执行仍在 ForgeFlow 侧，可稍后刷新"
        elif state in {"failed", "rejected", "aborted", "interrupted"}:
            payload["error"] = "; ".join(latest.errors) or f"ForgeFlow 状态: {latest.status}"
        return payload

    async def _execute_research(self, objective: str) -> dict:
        research = self._research()
        results, provider = await research.search(objective)
        pages: list[dict] = []
        failures: list[dict] = []
        for result in results[:3]:
            try:
                page = await research.read_url(result.url)
                if not page.text.strip():
                    raise ResearchUnavailable("网页未返回可用正文")
                text = page.text[:MAX_STORED_PAGE_CHARS]
                pages.append(
                    {
                        "url": page.url,
                        "title": page.title or result.title,
                        "text": text,
                        "truncated": page.truncated or len(text) < len(page.text),
                    }
                )
            except (ResearchUnavailable, UnsafeUrl) as exc:
                failures.append({"url": result.url, "error": str(exc)[:300]})
        return {
            "status": ("partial_failure" if failures else "completed") if pages else "failed",
            "provider": provider,
            "sources": [asdict(item) for item in results],
            "pages": pages,
            "read_failures": failures,
        }

    def _aggregate_status(
        self, results: list[dict], task_id: uuid.UUID, task: dict | None
    ) -> str:
        statuses = [item.get("status") for item in results]
        if statuses and all(status == "completed" for status in statuses):
            return "completed"
        if "awaiting_approval" in statuses:
            return "awaiting_approval"
        if "running" in statuses:
            return "running"
        if "partial_failure" in statuses:
            return "partial_failure"
        if any(status == "completed" for status in statuses):
            # Mixed outcome (some finished, some failed/timed out) — never
            # "stopped", which would require *every* child to be stopped.
            return "partial_failure"
        if statuses and all(status == "unavailable" for status in statuses):
            return "unavailable"
        if "stopped" in statuses:
            return "stopped"
        # ``timeout`` and ``failed`` are both incomplete work, not pending work:
        # the task is over and one or more children did not finish in time.
        return "failed"

    @staticmethod
    def _summary(results: list[dict]) -> str:
        completed = [item["kind"] for item in results if item.get("status") == "completed"]
        partial = [item["kind"] for item in results if item.get("status") == "partial_failure"]
        pending = [item["kind"] for item in results if item.get("status") == "awaiting_approval"]
        timed_out = [item["kind"] for item in results if item.get("status") == "timeout"]
        failed = [
            item["kind"]
            for item in results
            if item.get("status")
            not in {"completed", "partial_failure", "awaiting_approval", "timeout"}
        ]
        parts = []
        if completed:
            parts.append("已完成：" + "、".join(completed))
        if partial:
            parts.append("部分完成：" + "、".join(partial))
        if pending:
            parts.append("待处理：" + "、".join(pending))
        if timed_out:
            parts.append("未完成（超时）：" + "、".join(timed_out))
        if failed:
            parts.append("未完成：" + "、".join(failed))
        return "；".join(parts) if parts else "没有可汇总的子任务"

    async def stop(self, task_id: uuid.UUID, user: User, *, token: str = "") -> dict:
        task = await self.get_owned(task_id, user)
        recoverable_code = bool((task.get("plan") or {}).get("forgeflow_identity")) and not task.get("execution_id")
        uncertain_code = recoverable_code and task["status"] in {"interrupted", "unavailable", "failed", "partial_failure"}
        if task["status"] in TERMINAL_STATUSES and not uncertain_code and not (
            task["status"] == "interrupted" and task.get("execution_id")
        ):
            raise CoordinationConflict("任务已结束，无法停止")
        await self.repository.update(
            task_id,
            fields={"stop_requested": True},
            event={"type": "task.stop_requested", "data": {}},
        )
        abort_detail = ""
        if task.get("execution_id") or recoverable_code:
            try:
                client = self._forgeflow(token)
                await self._verify_forgeflow_identity(task, client)
                execution_id = task.get("execution_id")
                if not execution_id:
                    execution_id = (await client.get_request(str(task_id))).run_id
                    await self.repository.update(task_id, fields={"execution_id": execution_id})
                abort_detail = await client.abort(str(execution_id))
            except (ForgeFlowUnavailable, ForgeFlowRejected) as exc:
                abort_detail = str(exc)
                await self.repository.append_event(
                    task_id, "code.abort_failed", {"error": abort_detail}
                )
        # Do not claim "stopped" before the worker actually observes the flag.
        current = await self.repository.get(task_id) or task
        current["abort_detail"] = abort_detail
        return current

    async def refresh(self, task_id: uuid.UUID, user: User, *, token: str = "") -> dict:
        """Reconcile a code task with ForgeFlow, including after a restart."""
        task = await self.get_owned(task_id, user)
        if not token:
            task["reconcile_error"] = "未提供 ForgeFlow 凭证，无法刷新真实执行状态"
            return task
        try:
            client = self._forgeflow(token)
            await self._verify_forgeflow_identity(task, client)
            run = (await client.get_run(str(task["execution_id"]))) if task.get("execution_id") else (await client.get_request(str(task_id)))
        except (ForgeFlowUnavailable, ForgeFlowRejected) as exc:
            task["reconcile_error"] = str(exc)
            return task
        state = forgeflow_state(run)
        current = dict(task.get("result") or {})
        subtasks = list(current.get("subtasks") or [])
        if not subtasks:
            if task["status"] != "interrupted":
                task["reconcile_error"] = "任务仍在执行，等待子任务状态写入"
                return task
            subtasks = [
                {"kind": item["kind"], "status": "interrupted", "error": "服务重启时子任务结果未保存"}
                for item in (task.get("plan") or {}).get("subtasks", [])
            ]
        for item in subtasks:
            if item.get("kind") == "code":
                item.update(
                    {
                        "status": state,
                        "execution_id": run.run_id,
                        "forgeflow_status": run.status,
                        "codeplane": run.codeplane,
                        "artifacts": run.artifacts,
                        "errors": run.errors,
                    }
                )
        current["subtasks"] = subtasks
        current["summary"] = self._summary(subtasks)
        fields: dict[str, Any] = {"result": current, "execution_id": run.run_id}
        if state in {"completed", "failed", "rejected", "aborted", "interrupted"}:
            if state == "aborted":
                for item in subtasks:
                    if item.get("kind") == "code":
                        item["status"] = "stopped"
            fields["status"] = self._aggregate_status(subtasks, task_id, task)
            fields["finished_at"] = _now()
        elif state == "awaiting_approval":
            fields["status"] = "awaiting_approval"
            fields["finished_at"] = None
        elif state == "running":
            fields["status"] = "running"
            fields["finished_at"] = None
        return await self.repository.update(
            task_id,
            fields=fields,
            event={"type": "code.reconciled", "data": {"status": state, "run_id": run.run_id}},
        )

    async def decide_code(
        self,
        task_id: uuid.UUID,
        user: User,
        *,
        decision: str,
        note: str,
        token: str,
    ) -> dict:
        task = await self.get_owned(task_id, user)
        if task["status"] != "awaiting_approval" or not task.get("execution_id"):
            raise CoordinationConflict("任务当前不在待审批状态")
        client = self._forgeflow(token)
        await self._verify_forgeflow_identity(task, client)
        if decision == "approve":
            data = await client.approve(str(task["execution_id"]), note)
        elif decision == "reject":
            data = await client.reject(str(task["execution_id"]), note)
        else:
            raise ValueError("decision must be approve or reject")
        await self.repository.append_event(
            task_id,
            f"code.{decision}",
            {"run_id": task["execution_id"], "result_status": data.get("status", "")},
        )
        return await self.repository.update(
            task_id,
            fields={
                "status": "running" if decision == "approve" else "stopped",
                "result": {**(task.get("result") or {}), "approval": data},
            },
        )

    async def _verify_forgeflow_identity(self, task: dict, client: ForgeFlowClient) -> None:
        expected = (task.get("plan") or {}).get("forgeflow_identity")
        if not expected or await client.identity() != expected:
            raise ForgeFlowUnavailable("ForgeFlow 身份与任务绑定的身份不一致")
        if (task.get("plan") or {}).get("requires_identity_link"):
            linked = await self.repository.get_link(task["tenant_id"], uuid.UUID(task["user_id"]))
            if linked != expected:
                raise ForgeFlowUnavailable("ForgeFlow 账号关联已撤销或变更")
