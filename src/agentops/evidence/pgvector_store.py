from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import cast
from uuid import UUID

import psycopg
from psycopg import Cursor
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from agentops.evidence.vector_store import (
    EMBEDDING_DIMENSION,
    EvidenceChunk,
    EvidenceSourceKind,
    ScoredEvidenceChunk,
    validate_embedding,
)
from agentops.runs.records import CheckpointRecord, JsonValue, RunRecord

ALLOWED_SOURCE_KINDS: frozenset[str] = frozenset(
    {
        "repo_code",
        "repo_test",
        "test_failure",
        "command_summary",
        "diff_summary",
        "patch_case",
        "policy_doc",
    }
)


class PgVectorStore:
    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    def insert_chunk(self, chunk: EvidenceChunk) -> None:
        with psycopg.connect(self.dsn) as connection, connection.cursor() as cursor:
            cursor.execute(
                _insert_chunk_sql(),
                _chunk_params(chunk),
            )

    def replace_checkpoint_chunks(
        self,
        *,
        run: RunRecord,
        checkpoint: CheckpointRecord,
        checkpoint_ancestry: list[CheckpointRecord],
        source_kinds: set[EvidenceSourceKind],
        chunks: list[EvidenceChunk],
    ) -> None:
        _validate_checkpoint_chunk_scope(
            run=run,
            checkpoint=checkpoint,
            checkpoint_ancestry=checkpoint_ancestry,
            source_kinds=source_kinds,
            chunks=chunks,
        )
        with psycopg.connect(self.dsn) as connection, connection.cursor() as cursor:
            _upsert_run(cursor, run)
            for ancestor in _ordered_checkpoint_sync_records(checkpoint, checkpoint_ancestry):
                _upsert_checkpoint(cursor, ancestor)
            cursor.execute(
                """
                DELETE FROM evidence_chunks
                WHERE run_id = %s
                  AND checkpoint_id = %s
                  AND source_kind = ANY(%s)
                """,
                (run.run_id, checkpoint.checkpoint_id, sorted(source_kinds)),
            )
            if chunks:
                cursor.executemany(_insert_chunk_sql(), [_chunk_params(chunk) for chunk in chunks])

    def upsert_scoped_chunks(
        self,
        *,
        run: RunRecord,
        checkpoint: CheckpointRecord,
        checkpoint_ancestry: list[CheckpointRecord],
        chunks: list[EvidenceChunk],
    ) -> None:
        _validate_checkpoint_chunk_scope(
            run=run,
            checkpoint=checkpoint,
            checkpoint_ancestry=checkpoint_ancestry,
            source_kinds={chunk.source_kind for chunk in chunks},
            chunks=chunks,
        )
        with psycopg.connect(self.dsn) as connection, connection.cursor() as cursor:
            _upsert_run(cursor, run)
            for ancestor in _ordered_checkpoint_sync_records(checkpoint, checkpoint_ancestry):
                _upsert_checkpoint(cursor, ancestor)
            if chunks:
                cursor.executemany(_insert_chunk_sql(), [_chunk_params(chunk) for chunk in chunks])

    def get_chunk(
        self,
        chunk_id: UUID,
        *,
        run_id: UUID | None = None,
        checkpoint_ids: set[UUID] | None = None,
        source_kinds: set[EvidenceSourceKind] | None = None,
        metadata_filters: dict[str, str] | None = None,
    ) -> EvidenceChunk | None:
        clauses = ["chunk_id = %s"]
        params: list[object] = [chunk_id]
        filter_clauses, filter_params = _search_filters(
            run_id=run_id,
            checkpoint_ids=checkpoint_ids,
            source_kinds=source_kinds,
            metadata_filters=metadata_filters,
        )
        clauses.extend(filter_clauses)
        params.extend(filter_params)
        with (
            psycopg.connect(self.dsn, row_factory=dict_row) as connection,
            connection.cursor() as cursor,
        ):
            cursor.execute(
                _select_chunks_query(f"WHERE {' AND '.join(clauses)}"),
                params,
            )
            row = cursor.fetchone()
        if row is None:
            return None
        return _chunk_from_row(row)

    def search(
        self,
        *,
        query_embedding: tuple[float, ...],
        k: int,
        run_id: UUID | None = None,
        checkpoint_ids: set[UUID] | None = None,
        source_kinds: set[EvidenceSourceKind] | None = None,
        metadata_filters: dict[str, str] | None = None,
    ) -> list[ScoredEvidenceChunk]:
        where_clauses, params = _search_filters(
            run_id=run_id,
            checkpoint_ids=checkpoint_ids,
            source_kinds=source_kinds,
            metadata_filters=metadata_filters,
        )
        query_vector = _pgvector_literal(query_embedding)
        params = [query_vector, *params, query_vector, k]
        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        with (
            psycopg.connect(self.dsn, row_factory=dict_row) as connection,
            connection.cursor() as cursor,
        ):
            cursor.execute(_search_query(where_sql), params)
            rows = cursor.fetchall()
        return [
            ScoredEvidenceChunk(chunk=_chunk_from_row(row), rank=rank, score=float(row["score"]))
            for rank, row in enumerate(rows, start=1)
        ]


def _insert_chunk_sql() -> str:
    return """
        INSERT INTO evidence_chunks (
          chunk_id,
          run_id,
          checkpoint_id,
          source_kind,
          source_uri,
          content_hash,
          content,
          metadata,
          embedding,
          embedding_model,
          created_at
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (chunk_id) DO UPDATE SET
          run_id = EXCLUDED.run_id,
          checkpoint_id = EXCLUDED.checkpoint_id,
          source_kind = EXCLUDED.source_kind,
          source_uri = EXCLUDED.source_uri,
          content_hash = EXCLUDED.content_hash,
          content = EXCLUDED.content,
          metadata = EXCLUDED.metadata,
          embedding = EXCLUDED.embedding,
          embedding_model = EXCLUDED.embedding_model,
          created_at = EXCLUDED.created_at
        """


def _chunk_params(chunk: EvidenceChunk) -> tuple[object, ...]:
    return (
        chunk.chunk_id,
        chunk.run_id,
        chunk.checkpoint_id,
        chunk.source_kind,
        chunk.source_uri,
        chunk.content_hash,
        chunk.content,
        Jsonb(chunk.metadata),
        _pgvector_literal(chunk.embedding),
        chunk.embedding_model,
        chunk.created_at,
    )


def _upsert_run(cursor: Cursor[object], run: RunRecord) -> None:
    cursor.execute(
        """
        INSERT INTO runs (
          run_id,
          task_id,
          sandbox_backend,
          retrieval_mode,
          started_at,
          completed_at,
          status
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (run_id) DO UPDATE SET
          task_id = EXCLUDED.task_id,
          sandbox_backend = EXCLUDED.sandbox_backend,
          retrieval_mode = EXCLUDED.retrieval_mode,
          started_at = EXCLUDED.started_at,
          completed_at = EXCLUDED.completed_at,
          status = EXCLUDED.status
        """,
        (
            run.run_id,
            run.task_id,
            run.sandbox_backend,
            run.retrieval_mode,
            run.started_at,
            run.completed_at,
            run.status,
        ),
    )


def _upsert_checkpoint(cursor: Cursor[object], checkpoint: CheckpointRecord) -> None:
    cursor.execute(
        """
        INSERT INTO checkpoints (
          checkpoint_id,
          run_id,
          parent_checkpoint_id,
          checkpoint_seq,
          git_commit,
          created_at
        )
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (checkpoint_id) DO UPDATE SET
          run_id = EXCLUDED.run_id,
          parent_checkpoint_id = EXCLUDED.parent_checkpoint_id,
          checkpoint_seq = EXCLUDED.checkpoint_seq,
          git_commit = EXCLUDED.git_commit,
          created_at = EXCLUDED.created_at
        """,
        (
            checkpoint.checkpoint_id,
            checkpoint.run_id,
            checkpoint.parent_checkpoint_id,
            checkpoint.checkpoint_seq,
            checkpoint.git_commit,
            checkpoint.created_at,
        ),
    )


def _validate_checkpoint_chunk_scope(
    *,
    run: RunRecord,
    checkpoint: CheckpointRecord,
    checkpoint_ancestry: list[CheckpointRecord],
    source_kinds: set[EvidenceSourceKind],
    chunks: list[EvidenceChunk],
) -> None:
    if checkpoint.run_id != run.run_id:
        msg = "checkpoint run_id must match run"
        raise ValueError(msg)
    if checkpoint.checkpoint_id not in {record.checkpoint_id for record in checkpoint_ancestry}:
        msg = "checkpoint ancestry must include target checkpoint"
        raise ValueError(msg)
    if any(record.run_id != run.run_id for record in checkpoint_ancestry):
        msg = "checkpoint ancestry must belong to run"
        raise ValueError(msg)
    for chunk in chunks:
        if chunk.run_id != run.run_id or chunk.checkpoint_id != checkpoint.checkpoint_id:
            msg = "chunk scope must match run and checkpoint"
            raise ValueError(msg)
        if chunk.source_kind not in source_kinds:
            msg = "chunk source_kind must be included in replacement source kinds"
            raise ValueError(msg)


def _ordered_checkpoint_sync_records(
    checkpoint: CheckpointRecord,
    checkpoint_ancestry: list[CheckpointRecord],
) -> list[CheckpointRecord]:
    by_id = {record.checkpoint_id: record for record in checkpoint_ancestry}
    by_id[checkpoint.checkpoint_id] = checkpoint
    ordered: list[CheckpointRecord] = []
    visiting: set[UUID] = set()
    visited: set[UUID] = set()

    def visit(record: CheckpointRecord) -> None:
        if record.checkpoint_id in visited:
            return
        if record.checkpoint_id in visiting:
            msg = "checkpoint ancestry contains a cycle"
            raise ValueError(msg)
        visiting.add(record.checkpoint_id)
        if record.parent_checkpoint_id is not None:
            parent = by_id.get(record.parent_checkpoint_id)
            if parent is None:
                msg = "checkpoint ancestry must include parent checkpoints"
                raise ValueError(msg)
            visit(parent)
        visiting.remove(record.checkpoint_id)
        visited.add(record.checkpoint_id)
        ordered.append(record)

    visit(checkpoint)
    return ordered


def _search_filters(
    *,
    run_id: UUID | None,
    checkpoint_ids: set[UUID] | None,
    source_kinds: set[EvidenceSourceKind] | None,
    metadata_filters: dict[str, str] | None,
) -> tuple[list[str], list[object]]:
    clauses: list[str] = []
    params: list[object] = []
    if run_id is not None:
        clauses.append("run_id = %s")
        params.append(run_id)
    if checkpoint_ids is not None:
        clauses.append("checkpoint_id = ANY(%s)")
        params.append(list(checkpoint_ids))
    if source_kinds is not None:
        clauses.append("source_kind = ANY(%s)")
        params.append(list(source_kinds))
    if metadata_filters is not None:
        for key, value in metadata_filters.items():
            clauses.append("metadata ->> %s = %s")
            params.extend([key, value])
    return clauses, params


def _search_query(where_sql: str) -> str:
    return "\n".join(
        [
            *_select_chunk_columns(trailing_comma=True),
            "  1.0 - (embedding <=> %s::vector) AS score",
            "FROM evidence_chunks",
            where_sql,
            "ORDER BY embedding <=> %s::vector",
            "LIMIT %s",
        ]
    )


def _select_chunks_query(where_sql: str) -> str:
    return "\n".join(
        [
            *_select_chunk_columns(trailing_comma=False),
            "FROM evidence_chunks",
            where_sql,
            "LIMIT 1",
        ]
    )


def _select_chunk_columns(*, trailing_comma: bool) -> list[str]:
    return [
        "SELECT",
        "  chunk_id,",
        "  run_id,",
        "  checkpoint_id,",
        "  source_kind,",
        "  source_uri,",
        "  content_hash,",
        "  content,",
        "  metadata,",
        "  embedding::text AS embedding,",
        "  embedding_model,",
        f"  created_at{',' if trailing_comma else ''}",
    ]


def _chunk_from_row(row: dict[str, object]) -> EvidenceChunk:
    return EvidenceChunk(
        chunk_id=_uuid_value(row["chunk_id"]),
        run_id=_optional_uuid_value(row["run_id"]),
        checkpoint_id=_optional_uuid_value(row["checkpoint_id"]),
        source_kind=_source_kind_value(row["source_kind"]),
        source_uri=str(row["source_uri"]),
        content_hash=str(row["content_hash"]),
        content=str(row["content"]),
        metadata=_metadata_value(row["metadata"]),
        embedding=_parse_pgvector(str(row["embedding"])),
        embedding_model=str(row["embedding_model"]),
        created_at=_datetime_value(row["created_at"]),
    )


def _uuid_value(value: object) -> UUID:
    if isinstance(value, UUID):
        return value
    return UUID(str(value))


def _optional_uuid_value(value: object) -> UUID | None:
    if value is None:
        return None
    return _uuid_value(value)


def _metadata_value(value: object) -> dict[str, JsonValue]:
    if isinstance(value, dict):
        return cast("dict[str, JsonValue]", value)
    msg = "metadata column must be a JSON object"
    raise TypeError(msg)


def _datetime_value(value: object) -> datetime:
    if isinstance(value, datetime):
        return value
    msg = "created_at column must be a datetime"
    raise TypeError(msg)


def _source_kind_value(value: object) -> EvidenceSourceKind:
    source_kind = str(value)
    if source_kind not in ALLOWED_SOURCE_KINDS:
        msg = f"unsupported source_kind: {source_kind}"
        raise ValueError(msg)
    return cast("EvidenceSourceKind", source_kind)


def _pgvector_literal(embedding: Sequence[float]) -> str:
    validate_embedding(embedding)
    return f"[{','.join(str(float(value)) for value in embedding)}]"


def _parse_pgvector(raw: str) -> tuple[float, ...]:
    values = tuple(float(value) for value in raw.removeprefix("[").removesuffix("]").split(","))
    if len(values) != EMBEDDING_DIMENSION:
        msg = f"embedding must have {EMBEDDING_DIMENSION} dimensions"
        raise ValueError(msg)
    return values
