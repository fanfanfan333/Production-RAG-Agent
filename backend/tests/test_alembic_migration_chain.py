"""迁移链完整性 + ``document_metadata`` 必须有 DDL（F7 回归）.

回归背景
────────
28 张 ORM 表里 27 张能在 ``alembic/versions`` 找到建表 DDL，唯独
``document_metadata`` 只有 ``create_all`` 建 —— 新库看不出来，存量库按
README 走 ``alembic upgrade head`` 之后就没有这张表，于是
``document_service`` 写元数据、``pg_keyword_search`` 按 doc_type/doc_year
联表过滤全部失败。

本文件只做静态检查（不连数据库），因此可以在任何环境跑：
  * 迁移链必须是**单头**且头就是最新那条（防止有人加迁移时写错 down_revision）；
  * ``document_metadata`` 必须出现在某个迁移文件的 DDL 里。
"""

from __future__ import annotations

import re
from pathlib import Path

VERSIONS_DIR = Path(__file__).resolve().parents[1] / "alembic" / "versions"

# 迁移文件的头部有两种写法（alembic 自动生成的带类型注解 + 单引号）：
#     revision = "abc"          |  revision: str = 'abc'
#     down_revision = "x"       |  down_revision: Union[str, None] = 'x' | = None
# 所以正则要容忍中间的注解，且单双引号都要认 —— 只认双引号会把一半文件读成
# down_revision=None，于是"看起来有 7 个头"。
_REV_RE = re.compile(r"^revision[^=\n]*=\s*['\"]([^'\"]+)['\"]", re.M)
_DOWN_RE = re.compile(
    r"^down_revision[^=\n]*=\s*(?:['\"]([^'\"]+)['\"]|None)", re.M
)


def _chain() -> tuple[dict[str, str | None], set[str]]:
    revisions: dict[str, str | None] = {}
    for path in sorted(VERSIONS_DIR.glob("*.py")):
        src = path.read_text(encoding="utf-8")
        revision_match = _REV_RE.search(src)
        if not revision_match:
            continue
        down_match = _DOWN_RE.search(src)
        down = down_match.group(1) if down_match and down_match.group(1) else None
        revisions[revision_match.group(1)] = down
    return revisions, set(revisions.values())


def test_migration_chain_has_single_head():
    revisions, downs = _chain()
    assert revisions, "没有找到任何迁移文件"
    heads = sorted(set(revisions) - downs)
    assert len(heads) == 1, f"迁移链出现多头（{heads}）—— alembic upgrade head 会歧义"


def test_document_metadata_has_a_migration():
    """``document_metadata`` 的建表 DDL 必须存在于迁移链里（不能只靠 create_all）."""
    hits: list[str] = []
    for path in sorted(VERSIONS_DIR.glob("*.py")):
        src = path.read_text(encoding="utf-8")
        if "document_metadata" not in src:
            continue
        if re.search(r"CREATE\s+TABLE\s+(IF\s+NOT\s+EXISTS\s+)?document_metadata", src, re.I):
            hits.append(path.name)
    assert hits, (
        "没有找到创建 document_metadata 的迁移 —— 存量库走 alembic upgrade head "
        "之后会缺这张表（元数据写入/过滤会失败）"
    )


def test_document_metadata_migration_is_reversible():
    """新迁移必须带 downgrade（否则回滚会卡住整条链）."""
    for path in sorted(VERSIONS_DIR.glob("*.py")):
        src = path.read_text(encoding="utf-8")
        if "document_metadata" not in src:
            continue
        assert re.search(r"^def downgrade", src, re.M), f"{path.name} 缺 downgrade"
        assert "DROP TABLE IF EXISTS document_metadata" in src, (
            f"{path.name} 的 downgrade 没有丢弃 document_metadata"
        )
        return
    raise AssertionError("没有找到 document_metadata 的迁移文件")
