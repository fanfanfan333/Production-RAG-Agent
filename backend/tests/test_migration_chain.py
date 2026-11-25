"""迁移链结构守卫（D-03 防复发）。

D-03 的根因不是"少写了一条 CREATE TABLE"，而是**没有人检查过迁移链的形状**：
链首第一条语句是 add_column，空库直接崩；而单测全绿，因为测试库是
``create_all`` 建的。这类缺陷只能在"静态结构"层面拦住，所以这里不看数据库：

  1. 有且只有一个 root（down_revision is None）、一个 head；
  2. 链是线性的，不存在分叉或孤儿节点；
  3. 每条 CREATE TABLE 的表名集合，必须覆盖 ORM 的全部表
     —— 否则"空库 upgrade head"必然缺表。
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

VERSIONS = Path(__file__).resolve().parents[1] / "alembic" / "versions"


def _literal(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _migration_meta() -> dict[str, dict]:
    """{revision: {down, path, sql, columns}}"""
    out: dict[str, dict] = {}
    for path in sorted(VERSIONS.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        rev = down = None
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if node.target.id == "revision":
                    rev = _literal(node.value) if node.value else None
                elif node.target.id == "down_revision":
                    down = _literal(node.value) if node.value else None
            elif isinstance(node, ast.Assign) and len(node.targets) == 1:
                tgt = node.targets[0]
                if isinstance(tgt, ast.Name) and tgt.id in ("revision", "down_revision"):
                    val = _literal(node.value)
                    if tgt.id == "revision":
                        rev = val
                    else:
                        down = val
        if not rev:
            continue
        sql_parts: list[str] = []
        add_cols: set[tuple[str, str]] = set()
        created_tables: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                    if fn.value.id == "op" and fn.attr == "add_column" and len(node.args) >= 2:
                        tbl = _literal(node.args[0])
                        col_call = node.args[1]
                        col = None
                        if isinstance(col_call, ast.Call) and col_call.args:
                            col = _literal(col_call.args[0])
                        if tbl and col:
                            add_cols.add((tbl, col))
                    # op.create_table("name", sa.Column(...)) 也是建表，
                    # 只是表名不在 SQL 字面量里
                    if fn.value.id == "op" and fn.attr == "create_table" and node.args:
                        tname = _literal(node.args[0])
                        if tname:
                            created_tables.add(tname)
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                sql_parts.append(node.value)
        out[rev] = {
            "down": down,
            "path": path,
            "sql": "\n".join(sql_parts),
            "add_cols": add_cols,
            "created_tables": created_tables,
        }
    return out


@pytest.fixture(scope="module")
def meta() -> dict[str, dict]:
    assert VERSIONS.is_dir(), f"找不到迁移目录 {VERSIONS}"
    data = _migration_meta()
    assert data, "没有解析到任何迁移文件"
    return data


def test_single_root_and_head(meta: dict[str, dict]) -> None:
    roots = [r for r, m in meta.items() if m["down"] is None]
    assert len(roots) == 1, f"迁移链必须只有一个 root，实际 {len(roots)}: {sorted(roots)}"

    downs = {m["down"] for m in meta.values() if m["down"]}
    heads = [r for r in meta if r not in downs]
    assert len(heads) == 1, f"迁移链必须只有一个 head，实际 {len(heads)}: {sorted(heads)}"


def test_chain_is_linear(meta: dict[str, dict]) -> None:
    children: dict[str, list[str]] = {}
    for rev, m in meta.items():
        if m["down"]:
            children.setdefault(m["down"], []).append(rev)

    branched = {k: v for k, v in children.items() if len(v) > 1}
    assert not branched, f"迁移链出现分叉（同一父节点多个子节点）: {branched}"

    missing = [m["down"] for m in meta.values() if m["down"] and m["down"] not in meta]
    assert not missing, f"down_revision 指向了不存在的 revision: {sorted(set(missing))}"

    root = next(r for r, m in meta.items() if m["down"] is None)
    walked, cur = {root}, root
    while children.get(cur):
        cur = children[cur][0]
        assert cur not in walked, f"迁移链出现环，重复节点 {cur}"
        walked.add(cur)
    assert walked == set(meta), f"存在游离节点（从 root 走不到）: {sorted(set(meta) - walked)}"


def test_every_orm_table_has_create_table_migration(meta: dict[str, dict]) -> None:
    """D-03 的核心断言：任何 ORM 表都必须有建表迁移，不能只靠 create_all。"""
    from app.db.models import Base
    from app.db.registry import import_all_models

    import_all_models()

    all_sql = "\n".join(m["sql"] for m in meta.values())
    created = set(re.findall(r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?\"?(\w+)\"?", all_sql, re.I))
    created |= {t for m in meta.values() for t in m["created_tables"]}

    missing = sorted(set(Base.metadata.tables) - created)
    assert not missing, (
        "以下 ORM 表没有任何 CREATE TABLE 迁移，空库 `alembic upgrade head` 会缺表："
        f"{missing}"
    )


def test_chain_head_first_stmt_can_run_on_empty_db(meta: dict[str, dict]) -> None:
    """链首迁移必须是建表（或纯幂等 DDL），不能一上来就 add_column。"""
    root = next(r for r, m in meta.items() if m["down"] is None)
    m = meta[root]
    assert "CREATE TABLE" in m["sql"].upper(), (
        f"链首迁移 {root} 没有 CREATE TABLE；空库上它之后的 add_column 将无事可改"
    )
    # 链首不得依赖"表已存在"
    assert not m["add_cols"], f"链首迁移 {root} 出现 add_column: {sorted(m['add_cols'])}"
