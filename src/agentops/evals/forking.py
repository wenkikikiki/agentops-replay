from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from agentops.evidence.retrieval import RetrievedEvidence
from agentops.runs.checkpoints import GitCheckpointManager
from agentops.runs.records import CheckpointRecord
from agentops.runs.run_manager import RunManager
from agentops.runs.traces import TraceRecorder


@dataclass(frozen=True)
class ForkReport:
    source_run_id: UUID
    target_run_id: UUID
    checkpoint_id: UUID
    initial_checkpoint: CheckpointRecord


class ForkService:
    def __init__(
        self, *, run_manager: RunManager, checkpoint_manager: GitCheckpointManager
    ) -> None:
        self.run_manager = run_manager
        self.checkpoint_manager = checkpoint_manager

    def fork(self, *, source_run_id: UUID, checkpoint_id: UUID) -> ForkReport:
        source_run = self.run_manager.load_manifest(source_run_id)
        source_checkpoint = self.checkpoint_manager.load_checkpoint(source_run_id, checkpoint_id)
        target_run = self.run_manager.create_run(
            task_id=source_run.task_id,
            sandbox_backend=source_run.sandbox_backend,
            retrieval_mode=source_run.retrieval_mode,
        )
        self.checkpoint_manager.fork_checkpoint(source_checkpoint, target_run.run_id)
        initial_checkpoint = self.checkpoint_manager.create_checkpoint(target_run.run_id)
        TraceRecorder(
            self.run_manager.traces_path(target_run.run_id), target_run.run_id
        ).append_event(
            event_kind="fork_created",
            checkpoint_id=initial_checkpoint.checkpoint_id,
            payload={
                "source_run_id": str(source_run_id),
                "source_checkpoint_id": str(checkpoint_id),
                "target_run_id": str(target_run.run_id),
                "checkpoint_id": str(initial_checkpoint.checkpoint_id),
            },
        )
        return ForkReport(
            source_run_id=source_run_id,
            target_run_id=target_run.run_id,
            checkpoint_id=checkpoint_id,
            initial_checkpoint=initial_checkpoint,
        )


def fork_leakage_violations(
    *,
    retrieved: list[RetrievedEvidence],
    forbidden_checkpoint_ids: set[UUID],
) -> int:
    return sum(
        1
        for result in retrieved
        if result.checkpoint_id is not None and result.checkpoint_id in forbidden_checkpoint_ids
    )
