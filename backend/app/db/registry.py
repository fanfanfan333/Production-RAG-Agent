"""把所有 ORM 模型注册到 ``Base.metadata`` 的唯一入口.

为什么需要这个模块（F5）
────────────────────────
``Base.metadata`` 只会包含**被 import 过**的模型类。原先这份"注册清单"散落在
两处且不一致：

* ``app/main.py`` 逐个 import 了 14 个 ``*_models`` 模块（启动时 ``create_all``
  因此能建出全部表）；
* ``alembic/env.py`` 只 import 了 5 个，于是 ``target_metadata`` 里**没有**
  ``coordination_tasks / coordination_task_events / forgeflow_identity_links /
  agent_memories``。

后果不是"报错"，而是**更隐蔽的一种**：任何人跑
``alembic revision --autogenerate`` 都会得到一批 ``op.drop_table(...)``，
而"表到底建没建"又被启动时的 ``create_all`` 掩盖 —— 单测全绿、面板正常，
只有执行那条 autogenerate 的人会把线上表删掉。

所以把清单收敛到这一个函数，两处都调它：新增一个 ``*_models`` 模块只需要改
这里，``tests/test_model_registry_complete.py`` 会在忘了改时直接失败。
"""

from __future__ import annotations

# 这些 import 的**副作用**就是注册：不要"优化"成按需导入，也不要用
# `# noqa: F401` 之外的任何方式删减。
from app.db import (  # noqa: F401
    agent_memory_models,      # agent_memories
    badcase_models,           # bad_cases
    company_models,           # companies
    conversation_models,      # conversations / messages
    coordination_models,      # coordination_tasks / coordination_task_events / forgeflow_identity_links
    eval_models,              # eval_runs
    feedback_models,          # answer_feedback
    models,                   # documents / chunks / chunk_parents / document_metadata …
    professional_models,      # professional_* (简历/岗位等专业域)
    quality_models,           # quality_events
    security_models,          # document_objects / projects / project_members / acl_grants
    share_models,             # share_requests
    staff_models,             # staff_requests
    user_models,              # users / collections / audit_logs
)

__all__ = ["import_all_models"]


def import_all_models() -> None:
    """幂等：本模块的顶层 import 已经完成注册，这里只作为显式调用点."""
    return None
