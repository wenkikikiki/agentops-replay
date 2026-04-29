"""create evidence schema

Revision ID: 0001_evidence_schema
Revises:
Create Date: 2026-04-28
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision = "0001_evidence_schema"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute(
        """
        CREATE TABLE runs (
          run_id uuid PRIMARY KEY,
          task_id text NOT NULL,
          sandbox_backend text NOT NULL CHECK (sandbox_backend IN ('sbx', 'fake')),
          retrieval_mode text NOT NULL CHECK (
            retrieval_mode IN ('none', 'repo', 'repo+failure', 'repo+failure+trace')
          ),
          started_at timestamptz NOT NULL,
          completed_at timestamptz,
          status text NOT NULL CHECK (status IN ('running', 'passed', 'failed', 'error'))
        )
        """
    )
    op.execute(
        """
        CREATE TABLE checkpoints (
          checkpoint_id uuid PRIMARY KEY,
          run_id uuid NOT NULL REFERENCES runs(run_id),
          parent_checkpoint_id uuid REFERENCES checkpoints(checkpoint_id),
          checkpoint_seq integer NOT NULL,
          git_commit text NOT NULL,
          created_at timestamptz NOT NULL,
          UNIQUE (run_id, checkpoint_seq)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE trace_events (
          event_id uuid PRIMARY KEY,
          run_id uuid NOT NULL REFERENCES runs(run_id),
          checkpoint_id uuid REFERENCES checkpoints(checkpoint_id),
          event_seq integer NOT NULL,
          event_kind text NOT NULL,
          payload jsonb NOT NULL,
          created_at timestamptz NOT NULL,
          UNIQUE (run_id, event_seq)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE evidence_chunks (
          chunk_id uuid PRIMARY KEY,
          run_id uuid REFERENCES runs(run_id),
          checkpoint_id uuid REFERENCES checkpoints(checkpoint_id),
          source_kind text NOT NULL CHECK (
            source_kind IN (
              'repo_code',
              'repo_test',
              'test_failure',
              'command_summary',
              'diff_summary',
              'patch_case',
              'policy_doc'
            )
          ),
          source_uri text NOT NULL,
          content_hash text NOT NULL,
          content text NOT NULL,
          metadata jsonb NOT NULL,
          embedding vector(384) NOT NULL,
          embedding_model text NOT NULL,
          created_at timestamptz NOT NULL
        )
        """
    )
    op.execute(
        """
        CREATE TABLE retrieval_events (
          retrieval_event_id uuid PRIMARY KEY,
          run_id uuid NOT NULL REFERENCES runs(run_id),
          checkpoint_id uuid REFERENCES checkpoints(checkpoint_id),
          query text NOT NULL,
          retrieval_mode text NOT NULL,
          filters jsonb NOT NULL,
          embedding_model text NOT NULL,
          created_at timestamptz NOT NULL
        )
        """
    )
    op.execute(
        """
        CREATE TABLE retrieval_hits (
          retrieval_event_id uuid NOT NULL REFERENCES retrieval_events(retrieval_event_id),
          chunk_id uuid NOT NULL REFERENCES evidence_chunks(chunk_id),
          rank integer NOT NULL,
          score double precision NOT NULL,
          content_hash text NOT NULL,
          PRIMARY KEY (retrieval_event_id, rank)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE eval_results (
          eval_result_id uuid PRIMARY KEY,
          run_id uuid NOT NULL REFERENCES runs(run_id),
          suite_name text NOT NULL,
          task_id text NOT NULL,
          sandbox_backend text NOT NULL CHECK (sandbox_backend = 'sbx'),
          retrieval_mode text NOT NULL,
          passed boolean NOT NULL,
          command_count integer NOT NULL,
          failed_test_runs integer NOT NULL,
          files_touched integer NOT NULL,
          patch_bytes integer NOT NULL,
          policy_violations integer NOT NULL,
          duration_ms integer NOT NULL,
          metrics jsonb NOT NULL,
          created_at timestamptz NOT NULL
        )
        """
    )
    op.execute(
        """
        CREATE INDEX evidence_chunks_embedding_hnsw_idx
        ON evidence_chunks
        USING hnsw (embedding vector_cosine_ops)
        """
    )
    op.execute(
        """
        CREATE INDEX evidence_chunks_scope_idx
        ON evidence_chunks (run_id, checkpoint_id, source_kind)
        """
    )
    op.execute(
        """
        CREATE INDEX trace_events_run_seq_idx
        ON trace_events (run_id, event_seq)
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS eval_results")
    op.execute("DROP TABLE IF EXISTS retrieval_hits")
    op.execute("DROP TABLE IF EXISTS retrieval_events")
    op.execute("DROP TABLE IF EXISTS evidence_chunks")
    op.execute("DROP TABLE IF EXISTS trace_events")
    op.execute("DROP TABLE IF EXISTS checkpoints")
    op.execute("DROP TABLE IF EXISTS runs")
