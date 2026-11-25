"""ORM 模型注册清单必须完整（F5 回归）.

回归背景
────────
``Base.metadata`` 只包含**被 import 过**的模型类。原先这份清单在两处各写一份：

* ``app/main.py`` import 了 14 个 ``*_models`` → 启动时 ``create_all`` 建出全部表；
* ``alembic/env.py`` 只 import 了 5 个 → ``target_metadata`` 里没有
  ``coordination_tasks / coordination_task_events / forgeflow_identity_links /
  agent_memories``。

于是 ``alembic revision --autogenerate`` 会生成一批 ``op.drop_table(...)``。
这个缺陷单测发现不了（表由 create_all 建好了、面板一切正常），只有执行
autogenerate 的人会把表删掉 —— 所以必须有一条测试直接盯住"清单完整性"。
"""

from __future__ import annotations

import re
from pathlib import Path

import app.db.registry as registry_module
from app.db.models import Base

DB_DIR = Path(registry_module.__file__).resolve().parent


def test_registry_lists_every_models_module():
    """app/db 下每个 ``*_models.py`` 都必须在 registry 里被 import."""
    modules = {
        path.stem for path in DB_DIR.glob("*_models.py")
    }
    assert modules, "没有找到任何 *_models.py，测试自身的路径推导错了"

    registry_src = Path(registry_module.__file__).read_text(encoding="utf-8")
    missing = sorted(name for name in modules if name not in registry_src)
    assert missing == [], (
        "这些 *_models 模块没有被 app/db/registry.py 注册 —— "
        f"autogenerate 会把它们的表当多余表：{missing}"
    )


def test_metadata_contains_new_tables():
    """注册之后 Base.metadata 必须真的认识这些表（不是只写了 import）."""
    tables = set(Base.metadata.tables)
    required = {
        "agent_memories",
        "coordination_tasks",
        "coordination_task_events",
        "forgeflow_identity_links",
        "document_metadata",
        "bad_cases",
        "quality_events",
        "eval_runs",
        "share_requests",
        "staff_requests",
        "companies",
        "users",
        "documents",
        "conversations",
        "messages",
        "document_objects",
        "projects",
        "project_members",
        "acl_grants",
    }
    missing = sorted(required - tables)
    assert missing == [], f"Base.metadata 缺表：{missing}"


def test_alembic_env_uses_the_shared_registry():
    """alembic/env.py 不许再自己维护一份清单，必须走 registry."""
    env_path = Path(registry_module.__file__).resolve().parents[2] / "alembic" / "env.py"
    src = env_path.read_text(encoding="utf-8")
    assert "from app.db.registry import import_all_models" in src
    assert "import_all_models()" in src
    # 旧的"逐个 import 一部分模型"的写法必须已经消失
    assert not re.search(
        r"^from app\.db import .*(user_models|feedback_models|professional_models)",
        src,
        re.M,
    ), "alembic/env.py 仍在私下 import 部分模型 — 清单会再次分叉"
