"""restore owner_id foreign keys on chunk_parents / document_objects

Revision ID: c9e1f2a3b4d5
Revises: v8p9q0r1s2t3
Create Date: 2026-11-25

D-03 收尾时用「空库 alembic 建库」 vs 「ORM create_all 建库」双库 diff 发现的漂移：

  q2k3l4m5n6o7 里这两列是用 ``op.add_column(... sa.Column("owner_id", ...))`` 加的，
  只加列、没带 ForeignKey；而 ORM（models.py: ChunkParent.owner_id）声明了
  ``ForeignKey("users.id", ondelete="SET NULL")``。

后果：纯迁移建出来的库在删用户时不会把 owner_id 置空，留下指向不存在用户的孤儿行；
且与 create_all 建出来的库行为不一致（生产库正是 create_all 建的）。

幂等：只在"该列上还没有任何外键"时才建，因此
  · create_all 建的库（已有 chunk_parents_owner_id_fkey）：跳过；
  · 纯迁移建的库（缺 FK）：补上，名字与 ORM 自动命名一致。
"""
from typing import Sequence, Union

from alembic import op


revision: str = "c9e1f2a3b4d5"
down_revision: Union[str, None] = "v8p9q0r1s2t3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


# (表, 约束名)：约束名必须与 ORM 自动命名一致，否则双库 diff 仍会报差异
_TARGETS = (
    ("chunk_parents", "chunk_parents_owner_id_fkey"),
    ("document_objects", "document_objects_owner_id_fkey"),
)

_GUARDED_ADD = """
DO $$
BEGIN
    IF to_regclass('{table}') IS NULL THEN
        RETURN;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_constraint WHERE conname = '{name}') THEN
        RETURN;
    END IF;
    IF EXISTS (
        SELECT 1
        FROM pg_constraint c
        JOIN pg_class t ON t.oid = c.conrelid
        JOIN pg_attribute a ON a.attrelid = t.oid AND a.attname = 'owner_id'
        WHERE t.relname = '{table}'
          AND c.contype = 'f'
          AND a.attnum = ANY (c.conkey)
    ) THEN
        RETURN;
    END IF;
    ALTER TABLE {table}
        ADD CONSTRAINT {name}
        FOREIGN KEY (owner_id) REFERENCES users (id) ON DELETE SET NULL;
END $$;
"""


def upgrade() -> None:
    for table, name in _TARGETS:
        op.execute(_GUARDED_ADD.format(table=table, name=name))


def downgrade() -> None:
    for table, name in _TARGETS:
        op.execute(
            f"ALTER TABLE IF EXISTS {table} DROP CONSTRAINT IF EXISTS {name}"
        )
