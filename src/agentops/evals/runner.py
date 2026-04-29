from __future__ import annotations

from time import monotonic
from typing import cast
from uuid import UUID

from agentops.agents.deterministic_agent import DeterministicRepairAgent
from agentops.evals.metrics import EvalMetrics, EvalSuiteReport, write_eval_metrics
from agentops.evals.replay import ReplayService
from agentops.evals.suites import FixtureTask, load_suite, load_task
from agentops.evidence.embeddings import EmbeddingProvider, FakeEmbeddingProvider
from agentops.evidence.failure_parser import PytestFailure
from agentops.evidence.memory import (
    CommandEvidenceIndexer,
    FailureEvidenceIndexer,
    PatchEvidenceIndexer,
)
from agentops.evidence.retrieval import RepoIndexer, RetrievalService, RetrievedEvidence
from agentops.evidence.vector_store import FakeVectorStore, VectorStore
from agentops.runs.checkpoints import GitCheckpointManager
from agentops.runs.records import (
    CheckpointRecord,
    RetrievalMode,
    RunRecord,
    SandboxBackendName,
    TraceEvent,
    utc_now,
)
from agentops.runs.run_manager import RunManager
from agentops.runs.traces import TraceRecorder
from agentops.runtime.command_result import CommandResult
from agentops.runtime.sandbox_backend import SandboxBackend, SandboxHandle
from agentops.tools.file_tools import WorkspaceFileTools

EVAL_COMMAND_TIMEOUT_SECONDS = 120
EVAL_TEST_COMMAND_COUNT = 2


class EvalRuntimeError(RuntimeError):
    pass


class EvalRunner:
    def __init__(
        self,
        *,
        run_manager: RunManager,
        backend: SandboxBackend,
        vector_store: VectorStore | None = None,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> None:
        self.run_manager = run_manager
        self.backend = backend
        self.vector_store = vector_store if vector_store is not None else FakeVectorStore()
        self.embedding_provider = (
            embedding_provider if embedding_provider is not None else FakeEmbeddingProvider()
        )

    def run_suite(self, *, suite_name: str, retrieval_mode: RetrievalMode) -> EvalSuiteReport:
        suite = load_suite(suite_name)
        metrics = tuple(
            self.run_task(
                task_id=task.task_id, suite_name=suite.name, retrieval_mode=retrieval_mode
            )
            for task in suite.tasks
        )
        return EvalSuiteReport(
            suite_name=suite.name,
            retrieval_mode=retrieval_mode,
            run_ids=tuple(UUID(str(metric.metrics["run_id"])) for metric in metrics),
            metrics=metrics,
        )

    def run_task(
        self,
        *,
        task_id: str,
        suite_name: str,
        retrieval_mode: RetrievalMode,
    ) -> EvalMetrics:
        if self.backend.name != "sbx":
            msg = "fixture evals require SbxSandboxBackend; fake backends cannot write metrics"
            raise EvalRuntimeError(msg)
        task = load_task(task_id)
        run = self.run_manager.create_run(
            task_id=task.task_id,
            sandbox_backend=cast(SandboxBackendName, self.backend.name),
            retrieval_mode=retrieval_mode,
        )
        recorder = TraceRecorder(self.run_manager.traces_path(run.run_id), run.run_id)
        checkpoint_manager = GitCheckpointManager(self.run_manager)
        self._materialize_fixture(task=task, run_id=run.run_id)
        initial_checkpoint = checkpoint_manager.create_checkpoint(run.run_id)
        self._record_checkpoint(recorder, initial_checkpoint, tool_name="eval_fixture_materialized")
        handle = self.backend.create(run.run_id, self.run_manager.run_dir(run.run_id) / "workspace")
        started_at = monotonic()
        failed_test_runs = 0
        retrieval_precision = 0.0
        failures: list[PytestFailure] = []
        initial_result: CommandResult | None = None
        final_result: CommandResult | None = None
        try:
            retrieval_precision = max(
                retrieval_precision,
                self._maybe_retrieve_repo_context(
                    run_id=run.run_id,
                    task=task,
                    retrieval_mode=retrieval_mode,
                    checkpoint=initial_checkpoint,
                    recorder=recorder,
                ),
            )
            initial_event, initial_result = self._run_test_command(
                task=task,
                run_id=run.run_id,
                checkpoint=initial_checkpoint,
                recorder=recorder,
                handle=handle,
                role="initial_eval",
            )
            self._maybe_index_command_summary(
                run_id=run.run_id,
                retrieval_mode=retrieval_mode,
                checkpoint=initial_checkpoint,
                command_event_id=initial_event.event_id,
                result=initial_result,
                role="initial_eval",
            )
            if initial_result.exit_code != 0:
                failed_test_runs += 1
                failures = self._index_failure_output(
                    run_id=run.run_id,
                    checkpoint=initial_checkpoint,
                    command_event_id=initial_event.event_id,
                    output=f"{initial_result.stdout}\n{initial_result.stderr}",
                )
                retrieval_precision = max(
                    retrieval_precision,
                    self._maybe_retrieve_failure_context(
                        run_id=run.run_id,
                        retrieval_mode=retrieval_mode,
                        checkpoint=initial_checkpoint,
                        recorder=recorder,
                        command_event_id=initial_event.event_id,
                        task=task,
                    ),
                )
                self._maybe_retrieve_patch_cases(
                    run_id=run.run_id,
                    checkpoint=initial_checkpoint,
                    retrieval_mode=retrieval_mode,
                    recorder=recorder,
                    failures=failures,
                )
                self._maybe_retrieve_trace_context(
                    run_id=run.run_id,
                    retrieval_mode=retrieval_mode,
                    checkpoint=initial_checkpoint,
                    recorder=recorder,
                    query=f"{initial_result.stdout}\n{initial_result.stderr}",
                )
            file_tools = WorkspaceFileTools(
                run_manager=self.run_manager,
                checkpoint_manager=checkpoint_manager,
                trace_recorder=recorder,
            )
            repair_result = DeterministicRepairAgent().repair(
                run_id=run.run_id,
                task=task,
                file_tools=file_tools,
            )
            final_checkpoint = checkpoint_manager.create_checkpoint(run.run_id)
            self._record_checkpoint(recorder, final_checkpoint, tool_name="eval_final_patch")
            final_event, final_result = self._run_test_command(
                task=task,
                run_id=run.run_id,
                checkpoint=final_checkpoint,
                recorder=recorder,
                handle=handle,
                role="final_eval",
            )
            checkpoint_ancestry = checkpoint_manager.list_checkpoints(run.run_id)
            self._maybe_index_command_summary(
                run_id=run.run_id,
                retrieval_mode=retrieval_mode,
                checkpoint=final_checkpoint,
                command_event_id=final_event.event_id,
                result=final_result,
                role="final_eval",
                checkpoint_ancestry=checkpoint_ancestry,
            )
            if final_result.exit_code != 0:
                failed_test_runs += 1
            passed = final_result.exit_code == 0
            completed_run = run.model_copy(
                update={"status": "passed" if passed else "failed", "completed_at": utc_now()}
            )
            self.run_manager.write_manifest(completed_run)
            final_patch = checkpoint_manager.diff_between_checkpoints(
                base=initial_checkpoint,
                target=final_checkpoint,
            )
            self.run_manager.final_patch_path(run.run_id).write_text(final_patch, encoding="utf-8")
            self._index_patch_evidence(
                run=completed_run,
                final_checkpoint=final_checkpoint,
                checkpoint_ancestry=checkpoint_ancestry,
                task=task,
                failures=failures,
                final_patch=final_patch,
                passed=passed,
            )
            replay_report = ReplayService(run_manager=self.run_manager).replay(
                run_id=run.run_id,
                retrieval="recorded",
            )
            metrics = EvalMetrics(
                suite_name=suite_name,
                task_id=task.task_id,
                sandbox_backend=completed_run.sandbox_backend,
                retrieval_mode=retrieval_mode,
                passed=passed,
                command_count=EVAL_TEST_COMMAND_COUNT,
                failed_test_runs=failed_test_runs,
                files_touched=len(repair_result.touched_files),
                patch_bytes=len(final_patch.encode("utf-8")),
                policy_violations=0,
                duration_ms=_elapsed_ms(started_at, initial_result, final_result),
                retrieval_precision_at_5=retrieval_precision,
                checkpoint_count=len(checkpoint_ancestry),
                replay_success=replay_report.replay_success,
                fork_leakage_violations=0,
                metrics={
                    "run_id": str(run.run_id),
                    "initial_checkpoint_id": str(initial_checkpoint.checkpoint_id),
                    "final_checkpoint_id": str(final_checkpoint.checkpoint_id),
                    "retrieval_hit_overlap_at_k": replay_report.retrieval_hit_overlap_at_k,
                },
            )
            write_eval_metrics(self.run_manager.metrics_path(run.run_id), metrics)
            return metrics
        finally:
            self.backend.remove(handle.name)

    def _materialize_fixture(self, *, task: FixtureTask, run_id: UUID) -> None:
        workspace_repo = self.run_manager.workspace_repo_path(run_id)
        for relative_path, content in sorted(task.files.items()):
            destination = workspace_repo / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(content, encoding="utf-8")

    def _record_checkpoint(
        self,
        recorder: TraceRecorder,
        checkpoint: CheckpointRecord,
        *,
        tool_name: str,
    ) -> None:
        recorder.append_event(
            event_kind="checkpoint_created",
            checkpoint_id=checkpoint.checkpoint_id,
            payload={
                "tool": tool_name,
                "checkpoint_id": str(checkpoint.checkpoint_id),
                "git_commit": checkpoint.git_commit,
            },
        )

    def _run_test_command(
        self,
        *,
        task: FixtureTask,
        run_id: UUID,
        checkpoint: CheckpointRecord,
        recorder: TraceRecorder,
        handle: SandboxHandle,
        role: str,
    ) -> tuple[TraceEvent, CommandResult]:
        result = self.backend.exec(
            sandbox_name=handle.name,
            command=list(task.test_command),
            cwd=str(self.run_manager.workspace_repo_path(run_id)),
            timeout_seconds=EVAL_COMMAND_TIMEOUT_SECONDS,
        )
        result = result.model_copy(update={"checkpoint_id": checkpoint.checkpoint_id})
        event = recorder.append_event(
            event_kind="command_finished",
            checkpoint_id=checkpoint.checkpoint_id,
            payload={
                "role": role,
                "task_id": task.task_id,
                "result": result.model_dump(mode="json"),
            },
        )
        return event, result

    def _maybe_retrieve_repo_context(
        self,
        *,
        run_id: UUID,
        task: FixtureTask,
        retrieval_mode: RetrievalMode,
        checkpoint: CheckpointRecord,
        recorder: TraceRecorder,
    ) -> float:
        if retrieval_mode == "none":
            return 0.0
        RepoIndexer(self.vector_store, self.embedding_provider).index_repo(
            repo_path=self.run_manager.workspace_repo_path(run_id),
            run=self.run_manager.load_manifest(run_id),
            checkpoint=checkpoint,
        )
        results = RetrievalService(
            self.vector_store, self.embedding_provider, recorder
        ).retrieve_repo_context(
            query=task.prompt,
            k=5,
            run_id=run_id,
            current_checkpoint_seq=checkpoint.checkpoint_seq,
            checkpoints=[checkpoint],
        )
        return retrieval_precision_at_5(results, task.relevant_files)

    def _index_failure_output(
        self,
        *,
        run_id: UUID,
        checkpoint: CheckpointRecord,
        command_event_id: UUID,
        output: str,
    ) -> list[PytestFailure]:
        indexed = FailureEvidenceIndexer(
            self.vector_store, self.embedding_provider
        ).index_pytest_output(
            run=self.run_manager.load_manifest(run_id),
            checkpoint=checkpoint,
            command_event_id=command_event_id,
            output=output,
        )
        return indexed.failures

    def _maybe_index_command_summary(
        self,
        *,
        run_id: UUID,
        retrieval_mode: RetrievalMode,
        checkpoint: CheckpointRecord,
        command_event_id: UUID,
        result: CommandResult,
        role: str,
        checkpoint_ancestry: list[CheckpointRecord] | None = None,
    ) -> None:
        if retrieval_mode != "repo+failure+trace":
            return
        CommandEvidenceIndexer(self.vector_store, self.embedding_provider).index_command_result(
            run=self.run_manager.load_manifest(run_id),
            checkpoint=checkpoint,
            command_event_id=command_event_id,
            result=result,
            role=role,
            checkpoint_ancestry=checkpoint_ancestry,
        )

    def _maybe_retrieve_failure_context(
        self,
        *,
        run_id: UUID,
        retrieval_mode: RetrievalMode,
        checkpoint: CheckpointRecord,
        recorder: TraceRecorder,
        command_event_id: UUID,
        task: FixtureTask,
    ) -> float:
        if retrieval_mode not in {"repo+failure", "repo+failure+trace"}:
            return 0.0
        results = RetrievalService(
            self.vector_store,
            self.embedding_provider,
            recorder,
        ).retrieve_failure_context(
            command_event_id=command_event_id,
            k=5,
            run_id=run_id,
            current_checkpoint_seq=checkpoint.checkpoint_seq,
            checkpoints=[checkpoint],
        )
        return retrieval_precision_at_5(results, task.relevant_files)

    def _maybe_retrieve_patch_cases(
        self,
        *,
        run_id: UUID,
        checkpoint: CheckpointRecord,
        retrieval_mode: RetrievalMode,
        recorder: TraceRecorder,
        failures: list[PytestFailure],
    ) -> None:
        if retrieval_mode != "repo+failure+trace":
            return
        service = RetrievalService(self.vector_store, self.embedding_provider, recorder)
        for failure in failures:
            service.retrieve_similar_patch_cases(
                failure_signature=failure.failure_signature,
                k=5,
                run_id=run_id,
                current_checkpoint_seq=checkpoint.checkpoint_seq,
                checkpoints=[checkpoint],
            )

    def _maybe_retrieve_trace_context(
        self,
        *,
        run_id: UUID,
        retrieval_mode: RetrievalMode,
        checkpoint: CheckpointRecord,
        recorder: TraceRecorder,
        query: str,
    ) -> None:
        if retrieval_mode != "repo+failure+trace":
            return
        RetrievalService(
            self.vector_store, self.embedding_provider, recorder
        ).retrieve_trace_context(
            query=query,
            k=5,
            run_id=run_id,
            current_checkpoint_seq=checkpoint.checkpoint_seq,
            checkpoints=[checkpoint],
        )

    def _index_patch_evidence(
        self,
        *,
        run: RunRecord,
        final_checkpoint: CheckpointRecord,
        checkpoint_ancestry: list[CheckpointRecord],
        task: FixtureTask,
        failures: list[PytestFailure],
        final_patch: str,
        passed: bool,
    ) -> None:
        indexer = PatchEvidenceIndexer(self.vector_store, self.embedding_provider)
        indexer.index_diff_summary(
            run=run,
            checkpoint=final_checkpoint,
            diff_text=final_patch,
            checkpoint_ancestry=checkpoint_ancestry,
        )
        failure_signature = failures[0].failure_signature if failures else "no-failure-signature"
        indexer.index_patch_case(
            run=run,
            checkpoint=final_checkpoint,
            task_id=task.task_id,
            failure_signature=failure_signature,
            patch_text=final_patch,
            passed=passed,
            visibility="shared_benchmark",
            checkpoint_ancestry=checkpoint_ancestry,
        )


def retrieval_precision_at_5(
    results: list[RetrievedEvidence],
    relevant_files: tuple[str, ...],
) -> float:
    if not results:
        return 0.0
    relevant = set(relevant_files)
    top_results = results[:5]
    relevant_hits = sum(
        1
        for result in top_results
        if any(result.source_uri.startswith(f"repo://{path}") for path in relevant)
    )
    return relevant_hits / len(top_results)


def _elapsed_ms(
    started_at: float,
    initial_result: CommandResult | None,
    final_result: CommandResult | None,
) -> int:
    command_duration = sum(
        result.duration_ms for result in (initial_result, final_result) if result is not None
    )
    wall_duration = int((monotonic() - started_at) * 1000)
    return max(command_duration, wall_duration)
