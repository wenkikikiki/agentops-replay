from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from uuid import UUID

from agentops.evidence.chunking import SourceChunk, iter_repo_source_chunks
from agentops.evidence.embeddings import EmbeddingProvider
from agentops.evidence.vector_store import (
    EvidenceChunk,
    EvidenceSourceKind,
    ScoredEvidenceChunk,
    VectorStore,
)
from agentops.runs.checkpoints import GitCheckpointManager
from agentops.runs.records import CheckpointRecord, JsonValue, RunRecord
from agentops.runs.traces import TraceRecorder


class CheckpointScopeError(ValueError):
    pass


class EvidenceProvenanceError(ValueError):
    pass


REPO_RETRIEVAL_SOURCE_KINDS: set[EvidenceSourceKind] = {"repo_code", "repo_test"}
FAILURE_RETRIEVAL_SOURCE_KINDS: set[EvidenceSourceKind] = {
    "test_failure",
    "repo_code",
    "repo_test",
}
TRACE_RETRIEVAL_SOURCE_KINDS: set[EvidenceSourceKind] = {"command_summary"}


@dataclass(frozen=True)
class RetrievedEvidence:
    chunk_id: UUID
    source_uri: str
    content_hash: str
    checkpoint_id: UUID | None
    source_kind: EvidenceSourceKind
    rank: int
    score: float
    embedding_model: str
    content: str
    metadata: dict[str, JsonValue]


class RepoIndexer:
    def __init__(self, vector_store: VectorStore, embedding_provider: EmbeddingProvider) -> None:
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider

    def index_repo(
        self,
        *,
        repo_path: Path,
        run: RunRecord,
        checkpoint: CheckpointRecord,
        checkpoint_ancestry: list[CheckpointRecord] | None = None,
    ) -> list[EvidenceChunk]:
        _validate_run_checkpoint(run=run, checkpoint=checkpoint)
        ancestry = _checkpoint_ancestry_or_target(checkpoint, checkpoint_ancestry)
        source_chunks = iter_repo_source_chunks(repo_path, checkpoint.checkpoint_id)
        embeddings = self.embedding_provider.embed_texts([chunk.content for chunk in source_chunks])
        evidence_chunks = [
            _evidence_chunk(
                source_chunk=source_chunk,
                run_id=run.run_id,
                checkpoint_id=checkpoint.checkpoint_id,
                embedding=embedding,
                embedding_model=self.embedding_provider.model_name,
            )
            for source_chunk, embedding in zip(source_chunks, embeddings, strict=True)
        ]
        self.vector_store.replace_checkpoint_chunks(
            run=run,
            checkpoint=checkpoint,
            checkpoint_ancestry=ancestry,
            source_kinds=REPO_RETRIEVAL_SOURCE_KINDS,
            chunks=evidence_chunks,
        )
        return evidence_chunks

    def index_checkpoint(
        self,
        *,
        checkpoint_manager: GitCheckpointManager,
        run: RunRecord,
        checkpoint: CheckpointRecord,
    ) -> list[EvidenceChunk]:
        _validate_run_checkpoint(run=run, checkpoint=checkpoint)
        checkpoint_ancestry = [
            record
            for record in checkpoint_manager.list_checkpoints(run.run_id)
            if record.checkpoint_seq <= checkpoint.checkpoint_seq
        ]
        artifacts_dir = checkpoint_manager.run_manager.artifacts_dir(run.run_id)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".agentops-index-",
            dir=artifacts_dir,
        ) as temp_dir:
            snapshot_repo = checkpoint_manager.materialize_checkpoint_snapshot(
                checkpoint,
                Path(temp_dir) / "repo",
            )
            return self.index_repo(
                repo_path=snapshot_repo,
                run=run,
                checkpoint=checkpoint,
                checkpoint_ancestry=checkpoint_ancestry,
            )


class RetrievalService:
    def __init__(
        self,
        vector_store: VectorStore,
        embedding_provider: EmbeddingProvider,
        trace_recorder: TraceRecorder | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider
        self.trace_recorder = trace_recorder

    def retrieve_repo_context(
        self,
        *,
        query: str,
        k: int = 8,
        run_id: UUID,
        current_checkpoint_seq: int,
        checkpoints: list[CheckpointRecord],
    ) -> list[RetrievedEvidence]:
        checkpoint_ids = checkpoint_scope_ids(
            run_id=run_id,
            current_checkpoint_seq=current_checkpoint_seq,
            checkpoints=checkpoints,
        )
        query_embedding = self.embedding_provider.embed_texts([query])[0]
        results = self.vector_store.search(
            query_embedding=query_embedding,
            k=k,
            run_id=run_id,
            checkpoint_ids=checkpoint_ids,
            source_kinds=REPO_RETRIEVAL_SOURCE_KINDS,
        )
        retrieved = [_retrieved_evidence(result) for result in results]
        current_checkpoint = current_checkpoint_record(
            checkpoints=checkpoints,
            run_id=run_id,
            checkpoint_seq=current_checkpoint_seq,
        )
        self._record_repo_retrieval(
            query=query,
            requested_k=k,
            run_id=run_id,
            current_checkpoint_seq=current_checkpoint_seq,
            checkpoint_ids=checkpoint_ids,
            current_checkpoint_id=current_checkpoint.checkpoint_id,
            retrieved=retrieved,
        )
        return retrieved

    def inspect_evidence(
        self,
        *,
        chunk_id: UUID,
        run_id: UUID,
        current_checkpoint_seq: int,
        checkpoints: list[CheckpointRecord],
    ) -> RetrievedEvidence | None:
        checkpoint_ids = checkpoint_scope_ids(
            run_id=run_id,
            current_checkpoint_seq=current_checkpoint_seq,
            checkpoints=checkpoints,
        )
        current_checkpoint = current_checkpoint_record(
            checkpoints=checkpoints,
            run_id=run_id,
            checkpoint_seq=current_checkpoint_seq,
        )
        chunk = self.vector_store.get_chunk(
            chunk_id,
            run_id=run_id,
            checkpoint_ids=checkpoint_ids,
            source_kinds=REPO_RETRIEVAL_SOURCE_KINDS,
        )
        if chunk is None:
            self._record_inspection(
                chunk_id=chunk_id,
                chunk=None,
                current_checkpoint_id=current_checkpoint.checkpoint_id,
                current_checkpoint_seq=current_checkpoint_seq,
                checkpoint_ids=checkpoint_ids,
            )
            return None
        self._record_inspection(
            chunk_id=chunk_id,
            chunk=chunk,
            current_checkpoint_id=current_checkpoint.checkpoint_id,
            current_checkpoint_seq=current_checkpoint_seq,
            checkpoint_ids=checkpoint_ids,
        )
        return RetrievedEvidence(
            chunk_id=chunk.chunk_id,
            source_uri=chunk.source_uri,
            content_hash=chunk.content_hash,
            checkpoint_id=chunk.checkpoint_id,
            source_kind=chunk.source_kind,
            rank=1,
            score=1.0,
            embedding_model=chunk.embedding_model,
            content=chunk.content,
            metadata=chunk.metadata,
        )

    def retrieve_failure_context(
        self,
        *,
        command_event_id: UUID,
        k: int = 8,
        run_id: UUID,
        current_checkpoint_seq: int,
        checkpoints: list[CheckpointRecord],
    ) -> list[RetrievedEvidence]:
        checkpoint_ids = checkpoint_scope_ids(
            run_id=run_id,
            current_checkpoint_seq=current_checkpoint_seq,
            checkpoints=checkpoints,
        )
        exact_failure_query = f"pytest failure command {command_event_id}"
        exact_failure_embedding = self.embedding_provider.embed_texts([exact_failure_query])[0]
        exact_failure_results = self.vector_store.search(
            query_embedding=exact_failure_embedding,
            k=k,
            run_id=run_id,
            checkpoint_ids=checkpoint_ids,
            source_kinds={"test_failure"},
            metadata_filters={"command_event_id": str(command_event_id)},
        )
        exact_failures = [_retrieved_evidence(result) for result in exact_failure_results]
        repo_query = "\n".join(result.content for result in exact_failures) or exact_failure_query
        repo_embedding = self.embedding_provider.embed_texts([repo_query])[0]
        exact_failure_results = self.vector_store.search(
            query_embedding=repo_embedding,
            k=k,
            run_id=run_id,
            checkpoint_ids=checkpoint_ids,
            source_kinds={"test_failure"},
            metadata_filters={"command_event_id": str(command_event_id)},
        )
        repo_results = self.vector_store.search(
            query_embedding=repo_embedding,
            k=max(k - len(exact_failures), 0),
            run_id=run_id,
            checkpoint_ids=checkpoint_ids,
            source_kinds={"repo_code", "repo_test"},
        )
        filtered = _rerank_retrieved(
            [
                *[_retrieved_evidence(result) for result in exact_failure_results],
                *[_retrieved_evidence(result) for result in repo_results],
            ][:k]
        )
        current_checkpoint = current_checkpoint_record(
            checkpoints=checkpoints,
            run_id=run_id,
            checkpoint_seq=current_checkpoint_seq,
        )
        checkpoint_id_values = cast(
            "list[JsonValue]",
            [str(checkpoint_id) for checkpoint_id in sorted(checkpoint_ids)],
        )
        source_kind_values = cast("list[JsonValue]", sorted(FAILURE_RETRIEVAL_SOURCE_KINDS))
        self._record_generic_retrieval(
            event_kind="retrieval_failure_context",
            checkpoint_id=current_checkpoint.checkpoint_id,
            query=repo_query,
            requested_k=k,
            filters={
                "run_id": str(run_id),
                "command_event_id": str(command_event_id),
                "checkpoint_ids": checkpoint_id_values,
                "source_kinds": source_kind_values,
            },
            checkpoint_scope={
                "current_checkpoint_id": str(current_checkpoint.checkpoint_id),
                "current_checkpoint_seq": current_checkpoint_seq,
            },
            retrieved=filtered,
        )
        return filtered

    def retrieve_trace_context(
        self,
        *,
        query: str,
        k: int = 5,
        run_id: UUID,
        current_checkpoint_seq: int,
        checkpoints: list[CheckpointRecord],
    ) -> list[RetrievedEvidence]:
        checkpoint_ids = checkpoint_scope_ids(
            run_id=run_id,
            current_checkpoint_seq=current_checkpoint_seq,
            checkpoints=checkpoints,
        )
        query_embedding = self.embedding_provider.embed_texts([query])[0]
        results = self.vector_store.search(
            query_embedding=query_embedding,
            k=k,
            run_id=run_id,
            checkpoint_ids=checkpoint_ids,
            source_kinds=TRACE_RETRIEVAL_SOURCE_KINDS,
        )
        retrieved = [_retrieved_evidence(result) for result in results]
        current_checkpoint = current_checkpoint_record(
            checkpoints=checkpoints,
            run_id=run_id,
            checkpoint_seq=current_checkpoint_seq,
        )
        checkpoint_id_values = cast(
            "list[JsonValue]",
            [str(checkpoint_id) for checkpoint_id in sorted(checkpoint_ids)],
        )
        self._record_generic_retrieval(
            event_kind="retrieval_trace_context",
            checkpoint_id=current_checkpoint.checkpoint_id,
            query=query,
            requested_k=k,
            filters={
                "run_id": str(run_id),
                "checkpoint_ids": checkpoint_id_values,
                "source_kinds": ["command_summary"],
            },
            checkpoint_scope={
                "current_checkpoint_id": str(current_checkpoint.checkpoint_id),
                "current_checkpoint_seq": current_checkpoint_seq,
            },
            retrieved=retrieved,
        )
        return retrieved

    def retrieve_similar_patch_cases(
        self,
        *,
        failure_signature: str,
        k: int = 5,
        run_id: UUID | None = None,
        current_checkpoint_seq: int | None = None,
        checkpoints: list[CheckpointRecord] | None = None,
    ) -> list[RetrievedEvidence]:
        checkpoint_ids: set[UUID] | None = None
        checkpoint_scope: dict[str, JsonValue] | None = None
        current_checkpoint_id: UUID | None = None
        if run_id is not None or current_checkpoint_seq is not None or checkpoints is not None:
            if run_id is None or current_checkpoint_seq is None or checkpoints is None:
                msg = "run_id, current_checkpoint_seq, and checkpoints are required together"
                raise CheckpointScopeError(msg)
            checkpoint_ids = checkpoint_scope_ids(
                run_id=run_id,
                current_checkpoint_seq=current_checkpoint_seq,
                checkpoints=checkpoints,
            )
            current_checkpoint = current_checkpoint_record(
                checkpoints=checkpoints,
                run_id=run_id,
                checkpoint_seq=current_checkpoint_seq,
            )
            current_checkpoint_id = current_checkpoint.checkpoint_id
            checkpoint_scope = {
                "current_checkpoint_id": str(current_checkpoint.checkpoint_id),
                "current_checkpoint_seq": current_checkpoint_seq,
            }
        query_embedding = self.embedding_provider.embed_texts([failure_signature])[0]
        results = self.vector_store.search(
            query_embedding=query_embedding,
            k=max(k * 4, k) if checkpoint_ids is not None else k,
            source_kinds={"patch_case"},
            metadata_filters={"visibility": "shared_benchmark"},
        )
        scoped_results = [
            result
            for result in results
            if _patch_case_visible_in_scope(
                result,
                run_id=run_id,
                checkpoint_ids=checkpoint_ids,
            )
        ]
        filtered = [_retrieved_evidence(result) for result in scoped_results][:k]
        filters: dict[str, JsonValue] = {
            "source_kinds": ["patch_case"],
            "visibility": "shared_benchmark",
        }
        if run_id is not None and checkpoint_ids is not None:
            filters["run_id"] = str(run_id)
            filters["checkpoint_ids"] = [
                str(checkpoint_id) for checkpoint_id in sorted(checkpoint_ids)
            ]
        self._record_generic_retrieval(
            event_kind="retrieval_similar_patch_cases",
            checkpoint_id=current_checkpoint_id,
            query=failure_signature,
            requested_k=k,
            filters=filters,
            checkpoint_scope=checkpoint_scope,
            retrieved=filtered,
        )
        return filtered

    def _record_inspection(
        self,
        *,
        chunk_id: UUID,
        chunk: EvidenceChunk | None,
        current_checkpoint_id: UUID,
        current_checkpoint_seq: int,
        checkpoint_ids: set[UUID],
    ) -> None:
        if self.trace_recorder is None:
            return
        checkpoint_id_values = cast(
            "list[JsonValue]",
            [str(checkpoint_id) for checkpoint_id in sorted(checkpoint_ids)],
        )
        self.trace_recorder.append_event(
            event_kind="inspect_evidence",
            checkpoint_id=current_checkpoint_id,
            payload={
                "chunk_id": str(chunk_id),
                "content_hash": chunk.content_hash if chunk is not None else None,
                "found": chunk is not None,
                "checkpoint_scope": {
                    "current_checkpoint_id": str(current_checkpoint_id),
                    "current_checkpoint_seq": current_checkpoint_seq,
                    "checkpoint_ids": checkpoint_id_values,
                },
                "source_kind": chunk.source_kind if chunk is not None else None,
            },
        )

    def _record_repo_retrieval(
        self,
        *,
        query: str,
        requested_k: int,
        run_id: UUID,
        current_checkpoint_seq: int,
        checkpoint_ids: set[UUID],
        current_checkpoint_id: UUID,
        retrieved: list[RetrievedEvidence],
    ) -> None:
        if self.trace_recorder is None:
            return
        checkpoint_id_values = cast(
            "list[JsonValue]",
            [str(checkpoint_id) for checkpoint_id in sorted(checkpoint_ids)],
        )
        source_kind_values = cast("list[JsonValue]", sorted(REPO_RETRIEVAL_SOURCE_KINDS))
        returned_chunks = _retrieval_hit_payload(retrieved)
        filters: dict[str, JsonValue] = {
            "run_id": str(run_id),
            "checkpoint_ids": checkpoint_id_values,
            "source_kinds": source_kind_values,
        }
        payload: dict[str, JsonValue] = {
            "query": query,
            "requested_k": requested_k,
            "filters": filters,
            "checkpoint_scope": {
                "current_checkpoint_id": str(current_checkpoint_id),
                "current_checkpoint_seq": current_checkpoint_seq,
            },
            "embedding_model": self.embedding_provider.model_name,
            "returned_chunks": returned_chunks,
        }
        self.trace_recorder.append_event(
            event_kind="retrieval_repo_context",
            checkpoint_id=current_checkpoint_id,
            payload=payload,
        )

    def _record_generic_retrieval(
        self,
        *,
        event_kind: str,
        checkpoint_id: UUID | None,
        query: str,
        requested_k: int,
        filters: dict[str, JsonValue],
        checkpoint_scope: dict[str, JsonValue] | None,
        retrieved: list[RetrievedEvidence],
    ) -> None:
        if self.trace_recorder is None:
            return
        payload: dict[str, JsonValue] = {
            "query": query,
            "requested_k": requested_k,
            "filters": filters,
            "checkpoint_scope": checkpoint_scope,
            "embedding_model": self.embedding_provider.model_name,
            "returned_chunks": _retrieval_hit_payload(retrieved),
        }
        self.trace_recorder.append_event(
            event_kind=event_kind,
            checkpoint_id=checkpoint_id,
            payload=payload,
        )


def checkpoint_scope_ids(
    *,
    run_id: UUID,
    current_checkpoint_seq: int,
    checkpoints: list[CheckpointRecord],
) -> set[UUID]:
    current_checkpoint_record(
        checkpoints=checkpoints,
        run_id=run_id,
        checkpoint_seq=current_checkpoint_seq,
    )
    scoped_ids = {
        checkpoint.checkpoint_id
        for checkpoint in checkpoints
        if checkpoint.run_id == run_id and checkpoint.checkpoint_seq <= current_checkpoint_seq
    }
    if not scoped_ids:
        msg = f"no checkpoints found at or before sequence {current_checkpoint_seq}"
        raise CheckpointScopeError(msg)
    return scoped_ids


def current_checkpoint_record(
    *,
    checkpoints: list[CheckpointRecord],
    run_id: UUID,
    checkpoint_seq: int,
) -> CheckpointRecord:
    for checkpoint in checkpoints:
        if checkpoint.run_id == run_id and checkpoint.checkpoint_seq == checkpoint_seq:
            return checkpoint
    msg = f"checkpoint sequence {checkpoint_seq} not found for run {run_id}"
    raise CheckpointScopeError(msg)


def _checkpoint_ancestry_or_target(
    checkpoint: CheckpointRecord,
    checkpoint_ancestry: list[CheckpointRecord] | None,
) -> list[CheckpointRecord]:
    if checkpoint_ancestry is None:
        if checkpoint.parent_checkpoint_id is not None:
            msg = "checkpoint_ancestry is required for checkpoints with parents"
            raise ValueError(msg)
        return [checkpoint]
    if checkpoint.parent_checkpoint_id is not None and checkpoint.parent_checkpoint_id not in {
        record.checkpoint_id for record in checkpoint_ancestry
    }:
        msg = "checkpoint_ancestry must include parent checkpoints"
        raise ValueError(msg)
    return checkpoint_ancestry


def _validate_run_checkpoint(*, run: RunRecord, checkpoint: CheckpointRecord) -> None:
    if checkpoint.run_id != run.run_id:
        msg = "checkpoint run_id must match run"
        raise EvidenceProvenanceError(msg)


def _retrieval_hit_payload(retrieved: list[RetrievedEvidence]) -> list[JsonValue]:
    return [
        {
            "chunk_id": str(result.chunk_id),
            "content_hash": result.content_hash,
            "rank": result.rank,
            "score": result.score,
        }
        for result in retrieved
    ]


def _rerank_retrieved(retrieved: list[RetrievedEvidence]) -> list[RetrievedEvidence]:
    return [
        RetrievedEvidence(
            chunk_id=result.chunk_id,
            source_uri=result.source_uri,
            content_hash=result.content_hash,
            checkpoint_id=result.checkpoint_id,
            source_kind=result.source_kind,
            rank=rank,
            score=result.score,
            embedding_model=result.embedding_model,
            content=result.content,
            metadata=result.metadata,
        )
        for rank, result in enumerate(retrieved, start=1)
    ]


def _evidence_chunk(
    *,
    source_chunk: SourceChunk,
    run_id: UUID,
    checkpoint_id: UUID,
    embedding: tuple[float, ...],
    embedding_model: str,
) -> EvidenceChunk:
    return EvidenceChunk(
        chunk_id=source_chunk.chunk_id,
        run_id=run_id,
        checkpoint_id=checkpoint_id,
        source_kind=source_chunk.source_kind,
        source_uri=source_chunk.source_uri,
        content_hash=source_chunk.content_hash,
        content=source_chunk.content,
        metadata=source_chunk.metadata,
        embedding=embedding,
        embedding_model=embedding_model,
    )


def _retrieved_evidence(result: ScoredEvidenceChunk) -> RetrievedEvidence:
    chunk = result.chunk
    return RetrievedEvidence(
        chunk_id=chunk.chunk_id,
        source_uri=chunk.source_uri,
        content_hash=chunk.content_hash,
        checkpoint_id=chunk.checkpoint_id,
        source_kind=chunk.source_kind,
        rank=result.rank,
        score=result.score,
        embedding_model=chunk.embedding_model,
        content=chunk.content,
        metadata=chunk.metadata,
    )


def _patch_case_visible_in_scope(
    result: ScoredEvidenceChunk,
    *,
    run_id: UUID | None,
    checkpoint_ids: set[UUID] | None,
) -> bool:
    if run_id is None or checkpoint_ids is None:
        return True
    chunk = result.chunk
    return chunk.run_id != run_id or chunk.checkpoint_id in checkpoint_ids
