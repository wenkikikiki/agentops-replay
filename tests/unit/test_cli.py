from __future__ import annotations

from pathlib import Path
from uuid import UUID, uuid4

import pytest
from typer.testing import CliRunner

from agentops.cli import app
from agentops.config import AgentOpsEnvironment, AgentOpsSettings
from agentops.evals.forking import ForkReport
from agentops.evals.metrics import EvalMetrics, EvalSuiteReport, write_eval_metrics
from agentops.evals.replay import ReplayReport
from agentops.evidence.embeddings import FakeEmbeddingProvider
from agentops.evidence.vector_store import EvidenceChunk, FakeVectorStore
from agentops.runs.records import CheckpointRecord, RunRecord
from agentops.runs.run_manager import RunManager
from agentops.runtime.sbx_diagnostics import SbxDoctorReport, SbxSmokeReport


def test_help_exits_zero() -> None:
    runner = CliRunner()

    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "AgentOps Replay" in result.stdout
    assert "eval" in result.stdout
    assert "replay" in result.stdout


def test_version_exits_zero() -> None:
    runner = CliRunner()

    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert "agentops 0.2.0" in result.stdout


def test_init_creates_agentops_runs_directory(tmp_path: Path) -> None:
    runner = CliRunner()

    result = runner.invoke(app, ["init", "--root", str(tmp_path)])

    assert result.exit_code == 0
    assert (tmp_path / ".agentops" / "runs").is_dir()


def test_doctor_requires_at_least_one_check() -> None:
    runner = CliRunner()

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "Select at least one check" in result.stdout


def test_doctor_sbx_runs_diagnostic(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runner = CliRunner()

    def fake_settings() -> AgentOpsSettings:
        return AgentOpsSettings(env=AgentOpsEnvironment.DEVELOPMENT, sandbox_backend="sbx")

    def fake_doctor(root: Path, *, backend_name: str = "sbx") -> SbxDoctorReport:
        assert backend_name == "sbx"
        return SbxDoctorReport(
            run_id=uuid4(),
            workspace_path=root / ".agentops" / "doctor" / "workspace",
            sandbox_name="agentops-test",
        )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("agentops.cli.load_settings", fake_settings)
    monkeypatch.setattr("agentops.cli.run_sbx_doctor", fake_doctor)

    result = runner.invoke(app, ["doctor", "--sbx"])

    assert result.exit_code == 0
    assert "sbx doctor passed: agentops-test" in result.stdout


def test_doctor_rag_requires_pgvector_dsn(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()
    monkeypatch.delenv("AGENTOPS_PGVECTOR_DSN", raising=False)

    result = runner.invoke(app, ["doctor", "--rag"])

    assert result.exit_code == 1
    assert "AGENTOPS_PGVECTOR_DSN is required" in result.stdout


def test_sandbox_smoke_runs_smoke_check(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runner = CliRunner()

    def fake_smoke(root: Path) -> SbxSmokeReport:
        return SbxSmokeReport(
            run_id=uuid4(),
            workspace_repo_path=root / ".agentops" / "runs" / "run" / "workspace" / "repo",
            sandbox_name="agentops-test",
            smoke_file=root / ".agentops" / "runs" / "run" / "workspace" / "repo" / ".smoke",
        )

    monkeypatch.setattr("agentops.cli.run_sbx_smoke", fake_smoke)

    result = runner.invoke(app, ["sandbox", "smoke", "--root", str(tmp_path)])

    assert result.exit_code == 0
    assert "sbx smoke passed: agentops-test" in result.stdout


def test_index_repo_requires_pgvector_dsn(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runner = CliRunner()
    monkeypatch.delenv("AGENTOPS_PGVECTOR_DSN", raising=False)

    result = runner.invoke(app, ["index", "repo", str(uuid4()), "--root", str(tmp_path)])

    assert result.exit_code == 1
    assert "AGENTOPS_PGVECTOR_DSN or --dsn is required" in result.stdout


def test_eval_retrieval_requires_pgvector_dsn(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    runner = CliRunner()
    monkeypatch.delenv("AGENTOPS_PGVECTOR_DSN", raising=False)

    result = runner.invoke(
        app,
        [
            "eval",
            "--suite",
            "fixture_smoke",
            "--retrieval",
            "repo+failure",
            "--root",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 1
    assert "AGENTOPS_PGVECTOR_DSN or --dsn is required" in result.stdout


def test_run_cli_invokes_deterministic_eval(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    runner = CliRunner()
    run_id = uuid4()

    class FakeEvalRunner:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def run_task(
            self,
            *,
            task_id: str,
            suite_name: str,
            retrieval_mode: str,
        ) -> EvalMetrics:
            assert task_id == "calc_001_operator_precedence"
            assert suite_name == "adhoc"
            assert retrieval_mode == "none"
            return EvalMetrics(
                task_id=task_id,
                sandbox_backend="sbx",
                retrieval_mode="none",
                passed=True,
                command_count=2,
                failed_test_runs=1,
                files_touched=1,
                patch_bytes=10,
                policy_violations=0,
                duration_ms=20,
                metrics={"run_id": str(run_id)},
            )

    monkeypatch.setattr("agentops.cli.EvalRunner", FakeEvalRunner)
    monkeypatch.setattr("agentops.cli.SbxSandboxBackend", object)

    result = runner.invoke(
        app,
        [
            "run",
            "calc_001_operator_precedence",
            "--retrieval",
            "none",
            "--root",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0
    assert str(run_id) in result.stdout


def test_eval_cli_prints_suite_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    runner = CliRunner()
    run_id = uuid4()

    class FakeEvalRunner:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def run_suite(self, *, suite_name: str, retrieval_mode: str) -> EvalSuiteReport:
            assert retrieval_mode == "none"
            metric = EvalMetrics(
                suite_name=suite_name,
                task_id="calc_001_operator_precedence",
                sandbox_backend="sbx",
                retrieval_mode="none",
                passed=True,
                command_count=2,
                failed_test_runs=1,
                files_touched=1,
                patch_bytes=10,
                policy_violations=0,
                duration_ms=20,
                metrics={"run_id": str(run_id)},
            )
            return EvalSuiteReport(
                suite_name=suite_name,
                retrieval_mode="none",
                run_ids=(run_id,),
                metrics=(metric,),
            )

    monkeypatch.setattr("agentops.cli.EvalRunner", FakeEvalRunner)
    monkeypatch.setattr("agentops.cli.SbxSandboxBackend", object)

    result = runner.invoke(
        app,
        ["eval", "--suite", "fixture_smoke", "--retrieval", "none", "--root", str(tmp_path)],
    )

    assert result.exit_code == 0
    assert "1/1 tasks passed" in result.stdout
    assert str(run_id) in result.stdout


def test_replay_cli_reports_recorded_overlap(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    runner = CliRunner()
    run_id = uuid4()

    class FakeReplayService:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def replay(self, *, run_id: UUID, retrieval: str) -> ReplayReport:
            assert retrieval == "recorded"
            return ReplayReport(
                run_id=run_id,
                retrieval="recorded",
                replay_success=True,
                retrieval_hit_overlap_at_k=1.0,
                retrieval_events=(),
            )

    monkeypatch.setattr("agentops.cli.ReplayService", FakeReplayService)

    result = runner.invoke(
        app,
        ["replay", str(run_id), "--retrieval", "recorded", "--root", str(tmp_path)],
    )

    assert result.exit_code == 0
    assert "Replay recorded succeeded" in result.stdout


def test_fork_cli_reports_target_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    runner = CliRunner()
    source_run_id = uuid4()
    target_run_id = uuid4()
    checkpoint = CheckpointRecord(run_id=source_run_id, checkpoint_seq=0, git_commit="commit")

    class FakeForkService:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def fork(self, *, source_run_id: UUID, checkpoint_id: UUID) -> ForkReport:
            return ForkReport(
                source_run_id=source_run_id,
                target_run_id=target_run_id,
                checkpoint_id=checkpoint_id,
                initial_checkpoint=checkpoint,
            )

    monkeypatch.setattr("agentops.cli.ForkService", FakeForkService)

    result = runner.invoke(
        app,
        [
            "fork",
            str(source_run_id),
            "--checkpoint",
            str(checkpoint.checkpoint_id),
            "--root",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0
    assert str(target_run_id) in result.stdout


def test_compare_cli_reads_metrics(tmp_path: Path) -> None:
    runner = CliRunner()
    run_manager = RunManager(tmp_path / ".agentops" / "runs")
    first = run_manager.create_run(task_id="a", sandbox_backend="sbx", retrieval_mode="none")
    second = run_manager.create_run(task_id="b", sandbox_backend="sbx", retrieval_mode="none")
    for run in (first, second):
        write_eval_metrics(
            run_manager.metrics_path(run.run_id),
            EvalMetrics(
                task_id=run.task_id,
                sandbox_backend="sbx",
                retrieval_mode="none",
                passed=True,
                command_count=1,
                failed_test_runs=0,
                files_touched=1,
                patch_bytes=1,
                policy_violations=0,
                duration_ms=1,
            ),
        )

    result = runner.invoke(
        app,
        ["compare", str(first.run_id), str(second.run_id), "--root", str(tmp_path)],
    )

    assert result.exit_code == 0
    assert str(first.run_id) in result.stdout
    assert str(second.run_id) in result.stdout


def test_memory_search_and_inspect_use_checkpoint_scope(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    runner = CliRunner()
    run_manager = RunManager(tmp_path / ".agentops" / "runs")
    run = run_manager.create_run(task_id="memory", sandbox_backend="sbx", retrieval_mode="repo")
    checkpoint = CheckpointRecord(run_id=run.run_id, checkpoint_seq=0, git_commit="commit")
    checkpoint_dir = (
        run_manager.checkpoints_dir(run.run_id)
        / f"{checkpoint.checkpoint_seq}_{checkpoint.checkpoint_id}"
    )
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "metadata.json").write_text(
        f"{checkpoint.model_dump_json(indent=2)}\n",
        encoding="utf-8",
    )
    provider = FakeEmbeddingProvider()
    store = FakeVectorStore()
    chunk = EvidenceChunk(
        run_id=run.run_id,
        checkpoint_id=checkpoint.checkpoint_id,
        source_kind="repo_code",
        source_uri="repo://src/solution.py#L1-L2",
        content_hash="hash",
        content="def solve():\n    return 14\n",
        metadata={},
        embedding=provider.embed_texts(["solution"])[0],
        embedding_model=provider.model_name,
    )
    store.insert_chunk(chunk)

    def fake_dependencies(_dsn: str | None) -> tuple[FakeVectorStore, FakeEmbeddingProvider]:
        return store, provider

    monkeypatch.setattr("agentops.cli._required_pgvector_dependencies", fake_dependencies)

    search = runner.invoke(
        app,
        [
            "memory",
            "search",
            "--query",
            "solution",
            "--run-id",
            str(run.run_id),
            "--root",
            str(tmp_path),
        ],
    )
    inspect = runner.invoke(
        app,
        [
            "memory",
            "inspect",
            str(chunk.chunk_id),
            "--run-id",
            str(run.run_id),
            "--checkpoint-seq",
            "0",
            "--root",
            str(tmp_path),
        ],
    )

    assert search.exit_code == 0
    assert str(chunk.chunk_id) in search.stdout
    assert inspect.exit_code == 0
    assert "def solve" in inspect.stdout


def test_index_repo_uses_checkpoint_snapshot_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runner = CliRunner()
    run_manager = RunManager(tmp_path / ".agentops" / "runs")
    run = run_manager.create_run(
        task_id="index_cli",
        sandbox_backend="fake",
        retrieval_mode="repo",
    )
    checkpoint = CheckpointRecord(
        run_id=run.run_id,
        checkpoint_seq=0,
        git_commit="commit",
    )
    checkpoint_dir = (
        run_manager.checkpoints_dir(run.run_id)
        / f"{checkpoint.checkpoint_seq}_{checkpoint.checkpoint_id}"
    )
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "metadata.json").write_text(
        f"{checkpoint.model_dump_json(indent=2)}\n",
        encoding="utf-8",
    )
    called: dict[str, str] = {}

    class FakeRepoIndexer:
        def __init__(self, _vector_store: object, _embedding_provider: object) -> None:
            called["constructed"] = "yes"

        def index_checkpoint(
            self,
            *,
            checkpoint_manager: object,
            run: RunRecord,
            checkpoint: CheckpointRecord,
        ) -> list[object]:
            called["run_id"] = str(run.run_id)
            called["checkpoint_id"] = str(checkpoint.checkpoint_id)
            called["checkpoint_manager"] = type(checkpoint_manager).__name__
            return []

    def fake_pgvector_store(_dsn: str) -> object:
        return object()

    monkeypatch.setenv("AGENTOPS_PGVECTOR_DSN", "postgresql://example.invalid/db")
    monkeypatch.setattr("agentops.cli.PgVectorStore", fake_pgvector_store)
    monkeypatch.setattr("agentops.cli.LocalEmbeddingProvider", object)
    monkeypatch.setattr("agentops.cli.RepoIndexer", FakeRepoIndexer)

    result = runner.invoke(app, ["index", "repo", str(run.run_id), "--root", str(tmp_path)])

    assert result.exit_code == 0
    assert "Indexed 0 repo chunks" in result.stdout
    assert called == {
        "constructed": "yes",
        "run_id": str(run.run_id),
        "checkpoint_id": str(checkpoint.checkpoint_id),
        "checkpoint_manager": "GitCheckpointManager",
    }
