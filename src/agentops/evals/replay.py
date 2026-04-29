from __future__ import annotations

from collections.abc import Mapping
from statistics import mean
from typing import Literal, cast
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from agentops.evals.metrics import read_eval_metrics, write_eval_metrics
from agentops.evidence.embeddings import EmbeddingProvider
from agentops.evidence.retrieval import RetrievalService
from agentops.evidence.vector_store import VectorStore
from agentops.runs.records import CheckpointRecord, JsonValue, TraceEvent
from agentops.runs.run_manager import RunManager
from agentops.runs.traces import TraceRecorder

type ReplayRetrievalMode = Literal["recorded", "recompute"]


class ReplayError(RuntimeError):
    pass


class ReplayRetrievalEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    event_id: UUID
    event_kind: str
    recorded_chunk_ids: tuple[str, ...]
    recomputed_chunk_ids: tuple[str, ...] = ()
    retrieval_hit_overlap_at_k: float = Field(default=1.0, ge=0.0, le=1.0)


class ReplayReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: UUID
    retrieval: ReplayRetrievalMode
    replay_success: bool
    retrieval_hit_overlap_at_k: float = Field(ge=0.0, le=1.0)
    retrieval_events: tuple[ReplayRetrievalEvent, ...]


class ReplayService:
    def __init__(
        self,
        *,
        run_manager: RunManager,
        vector_store: VectorStore | None = None,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> None:
        self.run_manager = run_manager
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider

    def replay(
        self,
        *,
        run_id: UUID,
        retrieval: ReplayRetrievalMode,
        recomputed_hit_ids: Mapping[UUID, tuple[str, ...]] | None = None,
    ) -> ReplayReport:
        trace_events = TraceRecorder(self.run_manager.traces_path(run_id), run_id).read_events()
        retrieval_events = [event for event in trace_events if _is_retrieval_event(event)]
        run = self.run_manager.load_manifest(run_id)
        if run.retrieval_mode != "none" and not retrieval_events:
            msg = f"run {run_id} used retrieval mode {run.retrieval_mode} but has no retrieval hits"
            raise ReplayError(msg)
        if retrieval == "recorded":
            events = tuple(_recorded_replay_event(event) for event in retrieval_events)
        else:
            events = tuple(
                self._recomputed_replay_event(
                    event=event,
                    override_hit_ids=recomputed_hit_ids.get(event.event_id)
                    if recomputed_hit_ids is not None
                    else None,
                )
                for event in retrieval_events
            )
        report = ReplayReport(
            run_id=run_id,
            retrieval=retrieval,
            replay_success=True,
            retrieval_hit_overlap_at_k=_mean_overlap(events),
            retrieval_events=events,
        )
        self._update_metrics_replay_success(report)
        return report

    def _recomputed_replay_event(
        self,
        *,
        event: TraceEvent,
        override_hit_ids: tuple[str, ...] | None,
    ) -> ReplayRetrievalEvent:
        recorded_ids = _returned_chunk_ids(event)
        if override_hit_ids is not None:
            recomputed_ids = override_hit_ids
        elif self.vector_store is not None and self.embedding_provider is not None:
            recomputed_ids = self._recompute_hit_ids(event)
        else:
            msg = "recompute replay requires vector_store and embedding_provider"
            raise ReplayError(msg)
        requested_k = _requested_k(event)
        return ReplayRetrievalEvent(
            event_id=event.event_id,
            event_kind=event.event_kind,
            recorded_chunk_ids=recorded_ids,
            recomputed_chunk_ids=recomputed_ids,
            retrieval_hit_overlap_at_k=retrieval_hit_overlap_at_k(
                recorded_ids,
                recomputed_ids,
                k=requested_k,
            ),
        )

    def _recompute_hit_ids(self, event: TraceEvent) -> tuple[str, ...]:
        if self.vector_store is None or self.embedding_provider is None:
            return _returned_chunk_ids(event)
        service = RetrievalService(self.vector_store, self.embedding_provider)
        payload = event.payload
        if event.event_kind == "retrieval_repo_context":
            filters = cast("dict[str, JsonValue]", payload["filters"])
            checkpoint_scope = cast("dict[str, JsonValue]", payload["checkpoint_scope"])
            results = service.retrieve_repo_context(
                query=str(payload["query"]),
                k=_requested_k(event),
                run_id=UUID(str(filters["run_id"])),
                current_checkpoint_seq=int(str(checkpoint_scope["current_checkpoint_seq"])),
                checkpoints=_checkpoint_records(self.run_manager, UUID(str(filters["run_id"]))),
            )
            return tuple(str(result.chunk_id) for result in results)
        if event.event_kind == "retrieval_failure_context":
            filters = cast("dict[str, JsonValue]", payload["filters"])
            checkpoint_scope = cast("dict[str, JsonValue]", payload["checkpoint_scope"])
            run_id = UUID(str(filters["run_id"]))
            results = service.retrieve_failure_context(
                command_event_id=UUID(str(filters["command_event_id"])),
                k=_requested_k(event),
                run_id=run_id,
                current_checkpoint_seq=int(str(checkpoint_scope["current_checkpoint_seq"])),
                checkpoints=_checkpoint_records(self.run_manager, run_id),
            )
            return tuple(str(result.chunk_id) for result in results)
        if event.event_kind == "retrieval_similar_patch_cases":
            filters = cast("dict[str, JsonValue]", payload["filters"])
            patch_checkpoint_scope = payload.get("checkpoint_scope")
            if isinstance(patch_checkpoint_scope, dict) and isinstance(filters.get("run_id"), str):
                run_id = UUID(str(filters["run_id"]))
                results = service.retrieve_similar_patch_cases(
                    failure_signature=str(payload["query"]),
                    k=_requested_k(event),
                    run_id=run_id,
                    current_checkpoint_seq=int(
                        str(patch_checkpoint_scope["current_checkpoint_seq"])
                    ),
                    checkpoints=_checkpoint_records(self.run_manager, run_id),
                )
            else:
                results = service.retrieve_similar_patch_cases(
                    failure_signature=str(payload["query"]),
                    k=_requested_k(event),
                )
            return tuple(str(result.chunk_id) for result in results)
        if event.event_kind == "retrieval_trace_context":
            filters = cast("dict[str, JsonValue]", payload["filters"])
            checkpoint_scope = cast("dict[str, JsonValue]", payload["checkpoint_scope"])
            run_id = UUID(str(filters["run_id"]))
            results = service.retrieve_trace_context(
                query=str(payload["query"]),
                k=_requested_k(event),
                run_id=run_id,
                current_checkpoint_seq=int(str(checkpoint_scope["current_checkpoint_seq"])),
                checkpoints=_checkpoint_records(self.run_manager, run_id),
            )
            return tuple(str(result.chunk_id) for result in results)
        return _returned_chunk_ids(event)

    def _update_metrics_replay_success(self, report: ReplayReport) -> None:
        metrics_path = self.run_manager.metrics_path(report.run_id)
        if not metrics_path.is_file():
            return
        raw_metrics = metrics_path.read_text(encoding="utf-8").strip()
        if raw_metrics in {"", "{}"}:
            return
        metrics = read_eval_metrics(metrics_path)
        write_eval_metrics(
            metrics_path,
            metrics.model_copy(
                update={
                    "replay_success": report.replay_success,
                    "metrics": {
                        **metrics.metrics,
                        "retrieval_hit_overlap_at_k": report.retrieval_hit_overlap_at_k,
                    },
                }
            ),
        )


def retrieval_hit_overlap_at_k(
    original_chunk_ids: tuple[str, ...],
    recomputed_chunk_ids: tuple[str, ...],
    *,
    k: int,
) -> float:
    if k <= 0:
        return 0.0
    return len(set(original_chunk_ids[:k]) & set(recomputed_chunk_ids[:k])) / k


def _recorded_replay_event(event: TraceEvent) -> ReplayRetrievalEvent:
    recorded_ids = _returned_chunk_ids(event)
    return ReplayRetrievalEvent(
        event_id=event.event_id,
        event_kind=event.event_kind,
        recorded_chunk_ids=recorded_ids,
        recomputed_chunk_ids=recorded_ids,
        retrieval_hit_overlap_at_k=1.0 if recorded_ids else 0.0,
    )


def _returned_chunk_ids(event: TraceEvent) -> tuple[str, ...]:
    returned_chunks = cast("list[JsonValue]", event.payload.get("returned_chunks", []))
    chunk_ids = []
    for hit in returned_chunks:
        if isinstance(hit, dict):
            chunk_id = hit.get("chunk_id")
            if isinstance(chunk_id, str):
                chunk_ids.append(chunk_id)
    return tuple(chunk_ids)


def _requested_k(event: TraceEvent) -> int:
    requested_k = event.payload.get("requested_k")
    if isinstance(requested_k, int):
        return requested_k
    return len(_returned_chunk_ids(event))


def _is_retrieval_event(event: TraceEvent) -> bool:
    return event.event_kind.startswith("retrieval_")


def _mean_overlap(events: tuple[ReplayRetrievalEvent, ...]) -> float:
    if not events:
        return 0.0
    return mean(event.retrieval_hit_overlap_at_k for event in events)


def _checkpoint_records(run_manager: RunManager, run_id: UUID) -> list[CheckpointRecord]:
    return [
        CheckpointRecord.model_validate_json(metadata_path.read_text(encoding="utf-8"))
        for metadata_path in run_manager.checkpoints_dir(run_id).glob("*/metadata.json")
    ]
