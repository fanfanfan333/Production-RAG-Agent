"""Add the document_metadata table (F7).

``app/db/models.py::DocumentMetadataRow`` 一直只有 ``create_all`` 建表，迁移链里
没有任何一条 DDL 创建它。两条路径的后果不同：

* 容器/新库：启动时 ``create_all`` 建好了，看不出问题；
* 存量库按 README 说的"走 Alembic 演进"：``alembic upgrade head`` 之后库里**没有**
  这张表 —— ``document_service`` 入库写 ``DocumentMetadataRow``、
  ``pg_keyword_search`` 按 ``doc_type / doc_year / language / business_tags``
  联表过滤全部失败。

DDL 与 ORM 定义逐列对齐（列名/类型/默认值/唯一约束/索引），并且一律
``IF NOT EXISTS``：与启动时的 ``create_all`` 谁先跑都不会冲突。
"""
from alembic import op

revision = "v8p9q0r1s2t3"
down_revision = "u7o8p9q0r1s2"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""CREATE TABLE IF NOT EXISTS document_metadata (
        id UUID PRIMARY KEY,
        document_id UUID NOT NULL,
        tenant_id VARCHAR(64) NOT NULL DEFAULT 'default',
        title VARCHAR(512),
        author VARCHAR(256),
        doc_type VARCHAR(64),
        doc_number VARCHAR(128),
        doc_date VARCHAR(32),
        doc_year INTEGER,
        language VARCHAR(16) NOT NULL DEFAULT 'zh',
        payload JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT uq_document_metadata_document UNIQUE (document_id),
        CONSTRAINT fk_document_metadata_document FOREIGN KEY (document_id)
            REFERENCES documents (id) ON DELETE CASCADE
    )""")

    # 索引与 ORM 的 index=True / __table_args__ 一一对应：改这里必须同步改模型，
    # 否则 autogenerate 会来回生成 create/drop index。
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_document_metadata_document_id "
        "ON document_metadata (document_id)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_document_metadata_doc_type "
        "ON document_metadata (doc_type)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_document_metadata_doc_year "
        "ON document_metadata (doc_year)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_document_metadata_tenant "
        "ON document_metadata (tenant_id, doc_type, doc_year)"
    )


def downgrade():
    op.execute("DROP TABLE IF EXISTS document_metadata")
