"""Persist the latest research task for each conversation."""

import sqlalchemy as sa
from alembic import op

revision = "f4a21b63da09"
down_revision = "ea39b215c102"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "conversation_tasks",
        sa.Column("conversation_id", sa.String(36), sa.ForeignKey("conversations.id"), primary_key=True),
        sa.Column("run_id", sa.String(36), sa.ForeignKey("runs.id"), nullable=False),
        sa.Column("state", sa.JSON(), nullable=False),
        if_not_exists=True,
    )


def downgrade():
    op.drop_table("conversation_tasks")
