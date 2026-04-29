from __future__ import annotations

import os
from uuid import uuid4

import pytest
from alembic.config import Config

from agentops.evidence.pgvector_store import PgVectorStore
from agentops.evidence.vector_store import EMBEDDING_DIMENSION, EvidenceChunk
from agentops.runs.records import CheckpointRecord, RunRecord
from alembic import command

pytestmark = pytest.mark.pgvector


def test_pgvector_store_inserts_and_retrieves_nearest_chunk() -> None:
    dsn = os.environ.get("AGENTOPS_PGVECTOR_DSN")
    if dsn is None:
        pytest.skip("AGENTOPS_PGVECTOR_DSN is required for pgvector integration tests")
    _upgrade_schema(dsn)
    store = PgVectorStore(dsn)
    run = RunRecord(
        run_id=uuid4(),
        task_id="pgvector_integration",
        sandbox_backend="fake",
        retrieval_mode="repo",
    )
    checkpoint = CheckpointRecord(
        run_id=run.run_id,
        checkpoint_seq=0,
        git_commit="test-git-commit",
    )
    child_checkpoint = CheckpointRecord(
        run_id=run.run_id,
        parent_checkpoint_id=checkpoint.checkpoint_id,
        checkpoint_seq=1,
        git_commit="child-test-git-commit",
    )
    near_embedding = _axis_embedding(0)
    far_embedding = _axis_embedding(1)
    near_chunk = EvidenceChunk(
        run_id=run.run_id,
        checkpoint_id=child_checkpoint.checkpoint_id,
        source_kind="repo_code",
        source_uri="repo://src/calc.py",
        content_hash="hash-calc",
        content="def add(a, b): return a + b",
        metadata={"path": "src/calc.py"},
        embedding=near_embedding,
        embedding_model="fake",
    )
    far_chunk = EvidenceChunk(
        run_id=run.run_id,
        checkpoint_id=child_checkpoint.checkpoint_id,
        source_kind="repo_code",
        source_uri="repo://src/other.py",
        content_hash="hash-other",
        content="def unrelated(): return None",
        metadata={"path": "src/other.py"},
        embedding=far_embedding,
        embedding_model="fake",
    )

    store.replace_checkpoint_chunks(
        run=run,
        checkpoint=child_checkpoint,
        checkpoint_ancestry=[checkpoint, child_checkpoint],
        source_kinds={"repo_code", "repo_test"},
        chunks=[far_chunk, near_chunk],
    )
    store.replace_checkpoint_chunks(
        run=run,
        checkpoint=child_checkpoint,
        checkpoint_ancestry=[checkpoint, child_checkpoint],
        source_kinds={"repo_code", "repo_test"},
        chunks=[far_chunk, near_chunk],
    )
    results = store.search(
        query_embedding=near_embedding,
        k=2,
        run_id=run.run_id,
        checkpoint_ids={child_checkpoint.checkpoint_id},
        source_kinds={"repo_code"},
    )

    assert [result.chunk.chunk_id for result in results] == [
        near_chunk.chunk_id,
        far_chunk.chunk_id,
    ]
    assert results[0].score > results[1].score
    assert (
        store.get_chunk(
            near_chunk.chunk_id,
            run_id=run.run_id,
            checkpoint_ids={child_checkpoint.checkpoint_id},
            source_kinds={"repo_code"},
        )
        == near_chunk
    )


def _upgrade_schema(dsn: str) -> None:
    config = Config("alembic.ini")
    config.set_main_option("sqlalchemy.url", dsn)
    command.upgrade(config, "head")


def _axis_embedding(axis: int) -> tuple[float, ...]:
    values = [0.0] * EMBEDDING_DIMENSION
    values[axis] = 1.0
    return tuple(values)
