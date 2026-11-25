"""initial core schema: users / collections / documents / conversations ...

Revision ID: b1a0c9d8e7f6
Revises:
Create Date: 2026-11-25

为什么补这一条（D-03）
────────────────────
本仓库最初的迁移 ``a542124d1db4`` 第一条语句就是
``op.add_column('documents', ...)`` —— 它假定 ``documents`` 表已经存在。
实际上 ``users`` / ``collections`` / ``documents`` / ``conversations`` /
``messages`` / ``answer_feedback`` / ``chunk_parents`` /
``document_chunk_terms`` 这 8 张表**从来没有建表迁移**，它们的 schema
事实来源是 ``main.py`` lifespan 里的 ``Base.metadata.create_all()``。

后果：``alembic upgrade head`` 在空库上第一步就抛
``UndefinedColumnError``；只有"恰好先跑过应用（create_all 建了表）"的库
能迁移成功。新环境 / 灾备 / 先迁移后启动的 CI 全部卡死。

基线怎么算的
────────────
不能直接拿当前 ORM 的 CREATE TABLE 当基线：那是 2026-11 的 schema，已经包含
后续迁移用 ``op.add_column`` 加进来的列，放链首会让 a542124d1db4 撞
DuplicateColumn（把一个"缺建表"换成"建表过多"）。

这里的列清单 = 当前 ORM − 后续迁移里**非幂等**的加列。幂等语句
（``ADD COLUMN IF NOT EXISTS``）可以共存，不剔除；``op.add_column`` 不行，剔除。
被剔除、由后续迁移补回来的列：
  users: auth_source, clearance, company_name, department_id, department_name, display_name, job_title, keycloak_sub, tenant_id
  documents: access_level, acl_allow, acl_deny, acl_expires_at, acl_sync_state, current_stage, department_id, embedded_chunks, extraction_method, failed_chunks, file_type, image_count, image_object_count, ocr_engine, ocr_used, parser_used, project_ids, security_level, share_grant_scope, share_status, tenant_id, total_chunks, visibility_mode
  conversations: tenant_id
  messages: meta, tenant_id, user_id
  answer_feedback: message_id
  chunk_parents: owner_id

于是 ``empty DB --upgrade head-->`` 的结果与当前 ORM 完全一致（已用双库 diff 验证）。

安全性：所有语句都是 ``IF NOT EXISTS`` / ``duplicate_object`` 保护，因此已有库
（alembic_version 已在 head）不会执行任何 DDL，``upgrade head`` 仍是无操作。
"""

from alembic import op

revision = "b1a0c9d8e7f6"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
DO $$
        BEGIN
            CREATE TYPE documentstatus AS ENUM (
                'PENDING', 'PARSING', 'CHUNKING', 'EMBEDDING',
                'INDEXING', 'COMPLETED', 'FAILED', 'ALREADY_EXISTS'
            );
        EXCEPTION WHEN duplicate_object THEN NULL;
        END $$;
        """
    )
    op.execute(
        """
CREATE TABLE IF NOT EXISTS users (
	id UUID NOT NULL, 
	username VARCHAR(64) NOT NULL, 
	password_hash VARCHAR(128), 
	role VARCHAR(20) DEFAULT 'user' NOT NULL, 
	is_active BOOLEAN DEFAULT 'true' NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id)
);
        """
    )
    op.execute(
        """
CREATE UNIQUE INDEX IF NOT EXISTS ix_users_username ON users (username);
        """
    )
    op.execute(
        """
CREATE TABLE IF NOT EXISTS collections (
	id UUID NOT NULL, 
	name VARCHAR(128) NOT NULL, 
	description VARCHAR(512), 
	owner_id UUID NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id), 
	CONSTRAINT uq_collections_owner_name UNIQUE (owner_id, name), 
	FOREIGN KEY(owner_id) REFERENCES users (id) ON DELETE CASCADE
);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_collections_name ON collections (name);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_collections_owner_id ON collections (owner_id);
        """
    )
    op.execute(
        """
CREATE TABLE IF NOT EXISTS documents (
	id UUID NOT NULL, 
	filename VARCHAR(512) NOT NULL, 
	file_size BIGINT NOT NULL, 
	file_hash VARCHAR(64) NOT NULL, 
	status documentstatus NOT NULL, 
	chunk_count INTEGER NOT NULL, 
	page_count INTEGER NOT NULL, 
	error_message TEXT, 
	owner_id UUID, 
	collection_id UUID, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	updated_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(owner_id) REFERENCES users (id) ON DELETE CASCADE, 
	FOREIGN KEY(collection_id) REFERENCES collections (id) ON DELETE SET NULL
);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_documents_collection_id ON documents (collection_id);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_documents_file_hash ON documents (file_hash);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_documents_filename ON documents (filename);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_documents_owner_id ON documents (owner_id);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_documents_status ON documents (status);
        """
    )
    op.execute(
        """
CREATE TABLE IF NOT EXISTS conversations (
	id UUID NOT NULL, 
	owner_id UUID, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	updated_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(owner_id) REFERENCES users (id) ON DELETE CASCADE
);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_conversations_owner_id ON conversations (owner_id);
        """
    )
    op.execute(
        """
CREATE TABLE IF NOT EXISTS messages (
	id UUID NOT NULL, 
	conversation_id UUID NOT NULL, 
	role VARCHAR(20) NOT NULL, 
	content TEXT NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(conversation_id) REFERENCES conversations (id) ON DELETE CASCADE
);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_messages_conversation_id ON messages (conversation_id);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_messages_created_at ON messages (created_at);
        """
    )
    op.execute(
        """
CREATE TABLE IF NOT EXISTS answer_feedback (
	id UUID NOT NULL, 
	user_id UUID NOT NULL, 
	conversation_id UUID, 
	rating VARCHAR(8) NOT NULL, 
	question TEXT NOT NULL, 
	answer TEXT NOT NULL, 
	comment TEXT, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id), 
	FOREIGN KEY(user_id) REFERENCES users (id) ON DELETE CASCADE, 
	FOREIGN KEY(conversation_id) REFERENCES conversations (id) ON DELETE SET NULL
);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_answer_feedback_conversation_id ON answer_feedback (conversation_id);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_answer_feedback_created_at ON answer_feedback (created_at);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_answer_feedback_user_id ON answer_feedback (user_id);
        """
    )
    op.execute(
        """
CREATE TABLE IF NOT EXISTS chunk_parents (
	id UUID NOT NULL, 
	parent_id VARCHAR(128) NOT NULL, 
	document_id UUID NOT NULL, 
	tenant_id VARCHAR(64) DEFAULT 'default' NOT NULL, 
	access_level VARCHAR(20) DEFAULT 'private' NOT NULL, 
	department_id VARCHAR(64), 
	level VARCHAR(16) NOT NULL, 
	idx INTEGER NOT NULL, 
	text TEXT NOT NULL, 
	char_start INTEGER NOT NULL, 
	char_end INTEGER NOT NULL, 
	page_start INTEGER NOT NULL, 
	page_end INTEGER NOT NULL, 
	line_start INTEGER, 
	line_end INTEGER, 
	heading VARCHAR(512), 
	section_path JSONB DEFAULT '[]'::jsonb NOT NULL, 
	child_indexes JSONB DEFAULT '[]'::jsonb NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id), 
	CONSTRAINT uq_chunk_parents_parent_id UNIQUE (parent_id), 
	FOREIGN KEY(document_id) REFERENCES documents (id) ON DELETE CASCADE
);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_chunk_parents_document ON chunk_parents (document_id, level, idx);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_chunk_parents_document_id ON chunk_parents (document_id);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_chunk_parents_level ON chunk_parents (level);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_chunk_parents_parent_id ON chunk_parents (parent_id);
        """
    )
    op.execute(
        """
CREATE TABLE IF NOT EXISTS document_chunk_terms (
	id UUID NOT NULL, 
	document_id UUID NOT NULL, 
	tenant_id VARCHAR(64) DEFAULT 'default' NOT NULL, 
	access_level VARCHAR(20) DEFAULT 'private' NOT NULL, 
	department_id VARCHAR(64), 
	collection_id VARCHAR(64), 
	chunk_index INTEGER NOT NULL, 
	point_id VARCHAR(64) NOT NULL, 
	terms TEXT NOT NULL, 
	terms_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('simple', terms)) STORED, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	PRIMARY KEY (id), 
	CONSTRAINT uq_chunk_terms_document_chunk UNIQUE (document_id, chunk_index), 
	FOREIGN KEY(document_id) REFERENCES documents (id) ON DELETE CASCADE
);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_chunk_terms_document ON document_chunk_terms (document_id);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_chunk_terms_fts_tsv ON document_chunk_terms USING gin (terms_tsv);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_chunk_terms_tenant_coll ON document_chunk_terms (tenant_id, collection_id);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_document_chunk_terms_document_id ON document_chunk_terms (document_id);
        """
    )
    op.execute(
        """
CREATE INDEX IF NOT EXISTS ix_document_chunk_terms_point_id ON document_chunk_terms (point_id);
        """
    )


def downgrade() -> None:
    # 只回退本迁移自己建的表；对象之间存在外键，必须逆序。
    for table in (
        "document_chunk_terms",
        "chunk_parents",
        "answer_feedback",
        "messages",
        "conversations",
        "documents",
        "collections",
        "users",
    ):
        op.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
    op.execute("DROP TYPE IF EXISTS documentstatus")
