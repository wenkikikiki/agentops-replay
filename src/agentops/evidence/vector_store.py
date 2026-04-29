from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from math import isfinite, sqrt
from typing import Literal, Protocol
from uuid import UUID, uuid4

from agentops.runs.records import CheckpointRecord, JsonValue, RunRecord

type EvidenceSourceKind = Literal[
    "repo_code",
    "repo_test",
    "test_failure",
    "command_summary",
    "diff_summary",
    "patch_case",
    "policy_doc",
]

EMBEDDING_DIMENSION = 384


def utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class EvidenceChunk:
    source_kind: EvidenceSourceKind
    source_uri: str
    content_hash: str
    content: str
    metadata: dict[str, JsonValue]
    embedding: tuple[float, ...]
    embedding_model: str
    chunk_id: UUID = field(default_factory=uuid4)
    run_id: UUID | None = None
    checkpoint_id: UUID | None = None
    created_at: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        validate_embedding(self.embedding)


@dataclass(frozen=True)
class ScoredEvidenceChunk:
    chunk: EvidenceChunk
    rank: int
    score: float


class VectorStore(Protocol):
    def insert_chunk(self, chunk: EvidenceChunk) -> None: ...

    def replace_checkpoint_chunks(
        self,
        *,
        run: RunRecord,
        checkpoint: CheckpointRecord,
        checkpoint_ancestry: list[CheckpointRecord],
        source_kinds: set[EvidenceSourceKind],
        chunks: list[EvidenceChunk],
    ) -> None: ...

    def upsert_scoped_chunks(
        self,
        *,
        run: RunRecord,
        checkpoint: CheckpointRecord,
        checkpoint_ancestry: list[CheckpointRecord],
        chunks: list[EvidenceChunk],
    ) -> None: ...

    def get_chunk(
        self,
        chunk_id: UUID,
        *,
        run_id: UUID | None = None,
        checkpoint_ids: set[UUID] | None = None,
        source_kinds: set[EvidenceSourceKind] | None = None,
        metadata_filters: dict[str, str] | None = None,
    ) -> EvidenceChunk | None: ...

    def search(
        self,
        *,
        query_embedding: tuple[float, ...],
        k: int,
        run_id: UUID | None = None,
        checkpoint_ids: set[UUID] | None = None,
        source_kinds: set[EvidenceSourceKind] | None = None,
        metadata_filters: dict[str, str] | None = None,
    ) -> list[ScoredEvidenceChunk]: ...


class FakeVectorStore:
    def __init__(self) -> None:
        self._chunks: dict[UUID, EvidenceChunk] = {}

    def insert_chunk(self, chunk: EvidenceChunk) -> None:
        self._chunks[chunk.chunk_id] = chunk

    def replace_checkpoint_chunks(
        self,
        *,
        run: RunRecord,
        checkpoint: CheckpointRecord,
        checkpoint_ancestry: list[CheckpointRecord],
        source_kinds: set[EvidenceSourceKind],
        chunks: list[EvidenceChunk],
    ) -> None:
        _validate_chunk_scope(
            run=run,
            checkpoint=checkpoint,
            checkpoint_ancestry=checkpoint_ancestry,
            source_kinds=source_kinds,
            chunks=chunks,
        )
        chunk_ids_to_delete = [
            chunk_id
            for chunk_id, chunk in self._chunks.items()
            if chunk.run_id == run.run_id
            and chunk.checkpoint_id == checkpoint.checkpoint_id
            and chunk.source_kind in source_kinds
        ]
        for chunk_id in chunk_ids_to_delete:
            del self._chunks[chunk_id]
        for chunk in chunks:
            self.insert_chunk(chunk)

    def upsert_scoped_chunks(
        self,
        *,
        run: RunRecord,
        checkpoint: CheckpointRecord,
        checkpoint_ancestry: list[CheckpointRecord],
        chunks: list[EvidenceChunk],
    ) -> None:
        _validate_chunk_scope(
            run=run,
            checkpoint=checkpoint,
            checkpoint_ancestry=checkpoint_ancestry,
            source_kinds={chunk.source_kind for chunk in chunks},
            chunks=chunks,
        )
        for chunk in chunks:
            self.insert_chunk(chunk)

    def get_chunk(
        self,
        chunk_id: UUID,
        *,
        run_id: UUID | None = None,
        checkpoint_ids: set[UUID] | None = None,
        source_kinds: set[EvidenceSourceKind] | None = None,
        metadata_filters: dict[str, str] | None = None,
    ) -> EvidenceChunk | None:
        chunk = self._chunks.get(chunk_id)
        if chunk is None:
            return None
        if not _matches_filters(
            chunk,
            run_id=run_id,
            checkpoint_ids=checkpoint_ids,
            source_kinds=source_kinds,
            metadata_filters=metadata_filters,
        ):
            return None
        return chunk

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
        validate_embedding(query_embedding)
        candidates = [
            chunk
            for chunk in self._chunks.values()
            if _matches_filters(
                chunk,
                run_id=run_id,
                checkpoint_ids=checkpoint_ids,
                source_kinds=source_kinds,
                metadata_filters=metadata_filters,
            )
        ]
        ranked = sorted(
            ((chunk, _cosine_similarity(query_embedding, chunk.embedding)) for chunk in candidates),
            key=lambda item: (item[1], str(item[0].chunk_id)),
            reverse=True,
        )[:k]
        return [
            ScoredEvidenceChunk(chunk=chunk, rank=rank, score=score)
            for rank, (chunk, score) in enumerate(ranked, start=1)
        ]


def _matches_filters(
    chunk: EvidenceChunk,
    *,
    run_id: UUID | None,
    checkpoint_ids: set[UUID] | None,
    source_kinds: set[EvidenceSourceKind] | None,
    metadata_filters: dict[str, str] | None,
) -> bool:
    if run_id is not None and chunk.run_id != run_id:
        return False
    if checkpoint_ids is not None and chunk.checkpoint_id not in checkpoint_ids:
        return False
    if source_kinds is not None and chunk.source_kind not in source_kinds:
        return False
    if metadata_filters is not None:
        for key, expected in metadata_filters.items():
            if chunk.metadata.get(key) != expected:
                return False
    return True


def _validate_chunk_scope(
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


def _cosine_similarity(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    validate_embedding(left)
    validate_embedding(right)
    left_norm = sqrt(sum(value * value for value in left))
    right_norm = sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return sum(
        left_value * right_value for left_value, right_value in zip(left, right, strict=True)
    ) / (left_norm * right_norm)


def validate_embedding(embedding: Sequence[float]) -> None:
    if len(embedding) != EMBEDDING_DIMENSION:
        msg = f"embedding must have {EMBEDDING_DIMENSION} dimensions"
        raise ValueError(msg)
    if any(not isfinite(value) for value in embedding):
        msg = "embedding must contain only finite values"
        raise ValueError(msg)
