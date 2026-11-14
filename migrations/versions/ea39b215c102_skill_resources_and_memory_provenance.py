"""Skill package resources and automatic-memory provenance."""

import sqlalchemy as sa
from alembic import op

revision = "ea39b215c102"
down_revision = "d2fa354459a7"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "skill_resources",
        sa.Column("skill_id", sa.String(36), sa.ForeignKey("skills.id"), primary_key=True),
        sa.Column("path", sa.String(240), primary_key=True),
        sa.Column("content", sa.Text(), nullable=True),
        sa.Column("size", sa.Integer(), nullable=False),
    )
    op.create_table(
        "memory_provenance",
        sa.Column("memory_id", sa.String(36), sa.ForeignKey("memories.id"), primary_key=True),
        sa.Column("source", sa.String(20), nullable=False),
        sa.Column("evidence", sa.Text(), nullable=False),
    )


def downgrade():
    op.drop_table("memory_provenance")
    op.drop_table("skill_resources")
