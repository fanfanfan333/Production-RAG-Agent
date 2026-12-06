"""Keep the last completed graph index during a rebuild."""
import unicodedata

import sqlalchemy as sa
from alembic import op

revision = "d6a41f80ce22"
down_revision = "c9e1f2a3b4d5"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("graph_indexes", sa.Column("source_revision", sa.String(64)))
    op.add_column("graph_indexes", sa.Column("active_revision", sa.String(64)))
    op.add_column("graph_entities", sa.Column("search_name", sa.Text()))
    bind = op.get_bind()
    while True:
        rows = bind.execute(sa.text(
            "SELECT id, name FROM graph_entities WHERE search_name IS NULL LIMIT 500"
        )).all()
        if not rows:
            break
        bind.execute(
            sa.text("UPDATE graph_entities SET search_name=:name WHERE id=:id"),
            [{"id": row.id, "name": unicodedata.normalize("NFKC", row.name).strip().casefold()} for row in rows],
        )
    op.alter_column("graph_entities", "search_name", nullable=False)
    op.create_index("ix_graph_entities_search_name", "graph_entities", ["search_name"])


def downgrade():
    op.drop_index("ix_graph_entities_search_name", table_name="graph_entities")
    op.drop_column("graph_entities", "search_name")
    op.drop_column("graph_indexes", "active_revision")
    op.drop_column("graph_indexes", "source_revision")
