from __future__ import annotations

import subprocess
from pathlib import Path
from time import monotonic
from uuid import UUID, uuid4

import pytest

from agentops.evals.forking import ForkService, fork_leakage_violations
from agentops.evals.metrics import EvalMetrics, read_eval_metrics, write_eval_metrics
from agentops.evals.replay import ReplayError, ReplayService, retrieval_hit_overlap_at_k
from agentops.evals.runner import EvalRunner, EvalRuntimeError
from agentops.evals.suites import (
    UnknownFixtureSuiteError,
    UnknownFixtureTaskError,
    load_suite,
    load_task,
)
from agentops.evidence.embeddings import FakeEmbeddingProvider
from agentops.evidence.retrieval import RetrievedEvidence
from agentops.evidence.vector_store import FakeVectorStore
from agentops.runs.checkpoints import GitCheckpointManager
from agentops.runs.records import RunRecord
from agentops.runs.run_manager import RunManager
from agentops.runs.traces import TraceRecorder
from agentops.runtime.command_result import CommandResult
from agentops.runtime.fake_backend import FakeSandboxBackend
from agentops.runtime.sandbox_backend import SandboxHandle

EXPECTED_EVAL_COMMAND_COUNT = 2
MIN_EXPECTED_CHECKPOINTS = 3
EXPECTED_HALF_OVERLAP = 0.5
EXPECTED_FIFTH_OVERLAP = 0.2
FIXTURE_12_TASK_COUNT = 12


def pytest_style_failure() -> str:
    return "\n".join(
        [
            "________________________ test_solution ________________________",
            "E       assert 20 == 14",
            "tests/test_solution.py:11: AssertionError",
            "FAILED tests/test_solution.py::test_solution - assert mismatch",
        ]
    )


class ScriptedSbxBackend:
    name = "sbx"

    def __init__(self, results: list[CommandResult]) -> None:
        self.results = results
        self.handles: dict[str, SandboxHandle] = {}
        self.removed: list[str] = []
        self.commands: list[list[str]] = []

    def create(self, run_id: UUID, workspace_path: Path) -> SandboxHandle:
        handle = SandboxHandle(
            name=f"agentops-{run_id}",
            run_id=run_id,
            workspace_path=workspace_path,
        )
        self.handles[handle.name] = handle
        return handle

    def exec(
        self,
        sandbox_name: str,
        command: list[str],
        cwd: str,
        timeout_seconds: int,
    ) -> CommandResult:
        _ = timeout_seconds
        assert sandbox_name in self.handles
        assert Path(cwd).name == "repo"
        self.commands.append(command)
        result = self.results.pop(0)
        return result.model_copy(update={"command": command, "cwd": cwd})

    def stop(self, sandbox_name: str) -> None:
        assert sandbox_name in self.handles

    def remove(self, sandbox_name: str) -> None:
        self.removed.append(sandbox_name)
        self.handles.pop(sandbox_name, None)


class LocalCommandSbxBackend:
    name = "sbx"

    def __init__(self) -> None:
        self.handles: dict[str, SandboxHandle] = {}

    def create(self, run_id: UUID, workspace_path: Path) -> SandboxHandle:
        handle = SandboxHandle(
            name=f"agentops-{run_id}",
            run_id=run_id,
            workspace_path=workspace_path,
        )
        self.handles[handle.name] = handle
        return handle

    def exec(
        self,
        sandbox_name: str,
        command: list[str],
        cwd: str,
        timeout_seconds: int,
    ) -> CommandResult:
        assert sandbox_name in self.handles
        started_at = monotonic()
        completed = subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        return CommandResult(
            command=command,
            cwd=cwd,
            stdout=completed.stdout,
            stderr=completed.stderr,
            exit_code=completed.returncode,
            duration_ms=int((monotonic() - started_at) * 1000),
            timeout_seconds=timeout_seconds,
        )

    def stop(self, sandbox_name: str) -> None:
        assert sandbox_name in self.handles

    def remove(self, sandbox_name: str) -> None:
        self.handles.pop(sandbox_name, None)


def test_fixture_eval_writes_sbx_metrics_and_replayable_trace(tmp_path: Path) -> None:
    run_manager = RunManager(tmp_path / ".agentops" / "runs")
    backend = ScriptedSbxBackend(
        [
            CommandResult(
                command=["placeholder"],
                cwd="/workspace/repo",
                stdout=pytest_style_failure(),
                stderr="",
                exit_code=1,
                duration_ms=12,
                timeout_seconds=120,
            ),
            CommandResult(
                command=["placeholder"],
                cwd="/workspace/repo",
                stdout="",
                stderr="",
                exit_code=0,
                duration_ms=9,
                timeout_seconds=120,
            ),
        ]
    )
    store = FakeVectorStore()
    provider = FakeEmbeddingProvider()

    metrics = EvalRunner(
        run_manager=run_manager,
        backend=backend,
        vector_store=store,
        embedding_provider=provider,
    ).run_task(
        task_id="calc_001_operator_precedence",
        suite_name="fixture_smoke",
        retrieval_mode="repo+failure",
    )

    run_id = UUID(str(metrics.metrics["run_id"]))
    saved_metrics = read_eval_metrics(run_manager.metrics_path(run_id))
    events = TraceRecorder(run_manager.traces_path(run_id), run_id).read_events()
    event_kinds = {event.event_kind for event in events}
    replay = ReplayService(run_manager=run_manager).replay(run_id=run_id, retrieval="recorded")
    recompute = ReplayService(
        run_manager=run_manager,
        vector_store=store,
        embedding_provider=provider,
    ).replay(run_id=run_id, retrieval="recompute")

    assert metrics.passed is True
    assert saved_metrics.sandbox_backend == "sbx"
    assert saved_metrics.failed_test_runs == 1
    assert saved_metrics.command_count == EXPECTED_EVAL_COMMAND_COUNT
    assert saved_metrics.patch_bytes > 0
    assert saved_metrics.checkpoint_count >= MIN_EXPECTED_CHECKPOINTS
    assert "retrieval_repo_context" in event_kinds
    assert "retrieval_failure_context" in event_kinds
    assert "command_finished" in event_kinds
    assert saved_metrics.replay_success is True
    assert replay.replay_success is True
    assert replay.retrieval_events
    assert recompute.replay_success is True
    assert recompute.retrieval_events
    assert backend.commands == [
        ["python3", "-B", "tests/test_solution.py"],
        ["python3", "-B", "tests/test_solution.py"],
    ]
    assert backend.removed


def test_fixture_eval_executes_without_bytecode_cache_or_trace_mode_gap(tmp_path: Path) -> None:
    run_manager = RunManager(tmp_path / ".agentops" / "runs")
    store = FakeVectorStore()
    provider = FakeEmbeddingProvider()

    metrics = EvalRunner(
        run_manager=run_manager,
        backend=LocalCommandSbxBackend(),
        vector_store=store,
        embedding_provider=provider,
    ).run_task(
        task_id="calc_001_operator_precedence",
        suite_name="fixture_smoke",
        retrieval_mode="repo+failure+trace",
    )

    run_id = UUID(str(metrics.metrics["run_id"]))
    events = TraceRecorder(run_manager.traces_path(run_id), run_id).read_events()
    event_kinds = {event.event_kind for event in events}
    workspace_repo = run_manager.workspace_repo_path(run_id)
    command_summary_hits = store.search(
        query_embedding=provider.embed_texts(["test failure command"])[0],
        k=5,
        run_id=run_id,
        source_kinds={"command_summary"},
    )
    recompute = ReplayService(
        run_manager=run_manager,
        vector_store=store,
        embedding_provider=provider,
    ).replay(run_id=run_id, retrieval="recompute")
    patch_replay_events = [
        event
        for event in recompute.retrieval_events
        if event.event_kind == "retrieval_similar_patch_cases"
    ]

    assert metrics.passed is True
    assert metrics.replay_success is True
    assert not list(workspace_repo.rglob("__pycache__"))
    assert "retrieval_trace_context" in event_kinds
    assert command_summary_hits
    assert patch_replay_events
    assert patch_replay_events[0].recorded_chunk_ids == ()
    assert patch_replay_events[0].recomputed_chunk_ids == ()


def test_fixture_eval_refuses_fake_backend_metrics(tmp_path: Path) -> None:
    with pytest.raises(EvalRuntimeError, match="SbxSandboxBackend"):
        EvalRunner(
            run_manager=RunManager(tmp_path / ".agentops" / "runs"),
            backend=FakeSandboxBackend(),
        ).run_task(
            task_id="calc_001_operator_precedence",
            suite_name="fixture_smoke",
            retrieval_mode="none",
        )


def test_fixture_suite_catalog_exposes_smoke_and_fixture_12() -> None:
    smoke = load_suite("fixture_smoke")
    fixture_12 = load_suite("fixture_12")

    assert len(smoke.tasks) == 1
    assert len(fixture_12.tasks) == FIXTURE_12_TASK_COUNT
    assert load_task("calc_001_operator_precedence").task_id == "calc_001_operator_precedence"
    with pytest.raises(UnknownFixtureSuiteError):
        load_suite("missing")
    with pytest.raises(UnknownFixtureTaskError):
        load_task("missing")


def test_replay_recompute_reports_hit_overlap(tmp_path: Path) -> None:
    run_manager = RunManager(tmp_path / ".agentops" / "runs")
    run = run_manager.create_run(
        task_id="replay",
        sandbox_backend="sbx",
        retrieval_mode="repo",
    )
    event = TraceRecorder(run_manager.traces_path(run.run_id), run.run_id).append_event(
        event_kind="retrieval_repo_context",
        payload={
            "query": "calc",
            "requested_k": 5,
            "filters": {"run_id": str(run.run_id)},
            "checkpoint_scope": {"current_checkpoint_seq": 0},
            "embedding_model": "fake",
            "returned_chunks": [
                {"chunk_id": "a", "content_hash": "ha", "rank": 1, "score": 1.0},
                {"chunk_id": "b", "content_hash": "hb", "rank": 2, "score": 0.5},
            ],
        },
    )
    write_eval_metrics(
        run_manager.metrics_path(run.run_id),
        EvalMetrics(
            task_id="replay",
            sandbox_backend="sbx",
            retrieval_mode="repo",
            passed=True,
            command_count=1,
            failed_test_runs=0,
            files_touched=1,
            patch_bytes=1,
            policy_violations=0,
            duration_ms=1,
        ),
    )

    with pytest.raises(ReplayError, match="requires vector_store"):
        ReplayService(run_manager=run_manager).replay(
            run_id=run.run_id,
            retrieval="recompute",
        )

    report = ReplayService(run_manager=run_manager).replay(
        run_id=run.run_id,
        retrieval="recompute",
        recomputed_hit_ids={event.event_id: ("b", "c")},
    )

    assert (
        retrieval_hit_overlap_at_k(("a", "b"), ("b", "c"), k=EXPECTED_EVAL_COMMAND_COUNT)
        == EXPECTED_HALF_OVERLAP
    )
    assert report.retrieval_hit_overlap_at_k == EXPECTED_FIFTH_OVERLAP
    assert report.retrieval_events[0].recorded_chunk_ids == ("a", "b")
    assert report.retrieval_events[0].recomputed_chunk_ids == ("b", "c")
    updated_metrics = read_eval_metrics(run_manager.metrics_path(run.run_id))
    assert updated_metrics.replay_success is True
    assert updated_metrics.metrics["retrieval_hit_overlap_at_k"] == EXPECTED_FIFTH_OVERLAP


def test_fork_service_materializes_checkpoint_without_future_files(tmp_path: Path) -> None:
    run_manager = RunManager(tmp_path / ".agentops" / "runs")
    checkpoint_manager = GitCheckpointManager(run_manager)
    source_run = run_manager.create_run(
        task_id="fork",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    source_file = run_manager.workspace_repo_path(source_run.run_id) / "value.txt"
    source_file.write_text("old\n", encoding="utf-8")
    fork_point = checkpoint_manager.create_checkpoint(source_run.run_id)
    source_file.write_text("future\n", encoding="utf-8")
    future_checkpoint = checkpoint_manager.create_checkpoint(source_run.run_id)

    report = ForkService(
        run_manager=run_manager,
        checkpoint_manager=checkpoint_manager,
    ).fork(source_run_id=source_run.run_id, checkpoint_id=fork_point.checkpoint_id)
    forked_file = run_manager.workspace_repo_path(report.target_run_id) / "value.txt"
    forbidden_hit = RetrievedEvidence(
        chunk_id=uuid4(),
        source_uri="repo://value.txt",
        content_hash="hash",
        checkpoint_id=future_checkpoint.checkpoint_id,
        source_kind="repo_code",
        rank=1,
        score=1.0,
        embedding_model="fake",
        content="future",
        metadata={},
    )

    assert forked_file.read_text(encoding="utf-8") == "old\n"
    assert (
        fork_leakage_violations(
            retrieved=[forbidden_hit],
            forbidden_checkpoint_ids={future_checkpoint.checkpoint_id},
        )
        == 1
    )
    assert isinstance(run_manager.load_manifest(report.target_run_id), RunRecord)
