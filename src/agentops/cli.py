from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Annotated, cast
from uuid import UUID

import psycopg
import typer
from rich.console import Console

from agentops import __version__
from agentops.config import load_settings
from agentops.evals.forking import ForkService
from agentops.evals.metrics import read_eval_metrics
from agentops.evals.replay import ReplayRetrievalMode, ReplayService
from agentops.evals.runner import EvalRunner
from agentops.evals.suites import retrieval_modes
from agentops.evidence.embeddings import LocalEmbeddingProvider
from agentops.evidence.pgvector_store import PgVectorStore
from agentops.evidence.retrieval import RepoIndexer, RetrievalService, checkpoint_scope_ids
from agentops.evidence.vector_store import EvidenceSourceKind
from agentops.runs.checkpoints import GitCheckpointManager
from agentops.runs.records import CheckpointRecord, RetrievalMode
from agentops.runs.run_manager import RunManager
from agentops.runtime.sbx_backend import SbxSandboxBackend
from agentops.runtime.sbx_diagnostics import SbxDiagnosticError, run_sbx_doctor, run_sbx_smoke

console = Console()
NOT_IMPLEMENTED_EXIT_CODE = 2
app = typer.Typer(
    help="AgentOps Replay: microVM-backed coding-agent runtime.",
    no_args_is_help=True,
)
doctor_app = typer.Typer(help="Validate local AgentOps dependencies.")
sandbox_app = typer.Typer(help="Manage and validate sandbox execution.")
index_app = typer.Typer(help="Index run evidence.")
memory_app = typer.Typer(help="Search and inspect evidence memory.")
app.add_typer(doctor_app, name="doctor")
app.add_typer(sandbox_app, name="sandbox")
app.add_typer(index_app, name="index")
app.add_typer(memory_app, name="memory")


def version_callback(value: bool) -> None:
    if value:
        console.print(f"agentops {__version__}")
        raise typer.Exit


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=version_callback,
            help="Show the AgentOps Replay version and exit.",
        ),
    ] = False,
) -> None:
    """Run AgentOps Replay commands."""


@app.command()
def init(
    root: Annotated[
        Path | None,
        typer.Option(
            "--root",
            file_okay=False,
            dir_okay=True,
            resolve_path=True,
            help="Repository root where .agentops should be initialized.",
        ),
    ] = None,
) -> None:
    """Initialize local AgentOps runtime directories."""
    target_root = root if root is not None else Path.cwd()
    agentops_dir = target_root / ".agentops"
    runs_dir = agentops_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    console.print(f"Initialized {agentops_dir}")


@doctor_app.callback(invoke_without_command=True)
def doctor(
    sbx: Annotated[
        bool,
        typer.Option("--sbx", help="Validate Docker Sandboxes sbx availability."),
    ] = False,
    rag: Annotated[
        bool,
        typer.Option("--rag", help="Validate retrieval and vector-store dependencies."),
    ] = False,
) -> None:
    """Run dependency checks."""
    if not sbx and not rag:
        console.print("Select at least one check: --sbx or --rag.")
        raise typer.Exit(code=1)
    if sbx:
        try:
            settings = load_settings()
            report = run_sbx_doctor(Path.cwd(), backend_name=settings.sandbox_backend)
        except SbxDiagnosticError as exc:
            console.print(f"sbx doctor failed: {exc}")
            raise typer.Exit(code=1) from exc
        console.print(f"sbx doctor passed: {report.sandbox_name}")
    if rag:
        try:
            _run_rag_doctor()
        except RuntimeError as exc:
            console.print(f"rag doctor failed: {exc}")
            raise typer.Exit(code=1) from exc
        console.print("rag doctor passed.")


@sandbox_app.command()
def smoke(
    root: Annotated[
        Path | None,
        typer.Option(
            "--root",
            file_okay=False,
            dir_okay=True,
            resolve_path=True,
            help="Repository root where the sbx smoke run should be created.",
        ),
    ] = None,
) -> None:
    """Run an sbx smoke test."""
    target_root = root if root is not None else Path.cwd()
    try:
        report = run_sbx_smoke(target_root)
    except SbxDiagnosticError as exc:
        console.print(f"sbx smoke failed: {exc}")
        raise typer.Exit(code=1) from exc
    console.print(f"sbx smoke passed: {report.sandbox_name}")


@index_app.command(name="repo")
def index_repo(
    run_id: UUID,
    root: Annotated[
        Path | None,
        typer.Option(
            "--root",
            file_okay=False,
            dir_okay=True,
            resolve_path=True,
            help="Repository root containing .agentops runs.",
        ),
    ] = None,
    dsn: Annotated[
        str | None,
        typer.Option("--dsn", help="PostgreSQL pgvector DSN. Defaults to AGENTOPS_PGVECTOR_DSN."),
    ] = None,
) -> None:
    """Index a run workspace repository at the latest checkpoint."""
    target_root = root if root is not None else Path.cwd()
    database_dsn = dsn if dsn is not None else os.environ.get("AGENTOPS_PGVECTOR_DSN")
    if database_dsn is None:
        console.print("AGENTOPS_PGVECTOR_DSN or --dsn is required for repo indexing.")
        raise typer.Exit(code=1)
    run_manager = RunManager(target_root / ".agentops" / "runs")
    run = run_manager.load_manifest(run_id)
    checkpoint = _latest_checkpoint(run_manager, run_id)
    workspace_repo = run_manager.workspace_repo_path(run_id)
    if not workspace_repo.is_dir():
        console.print(f"Workspace repo not found for run {run_id}: {workspace_repo}")
        raise typer.Exit(code=1)
    chunks = RepoIndexer(PgVectorStore(database_dsn), LocalEmbeddingProvider()).index_checkpoint(
        checkpoint_manager=GitCheckpointManager(run_manager),
        run=run,
        checkpoint=checkpoint,
    )
    console.print(f"Indexed {len(chunks)} repo chunks for checkpoint {checkpoint.checkpoint_id}.")


@app.command(name="run")
def run_task(
    task_id: str,
    agent: Annotated[
        str,
        typer.Option("--agent", help="Agent implementation to run."),
    ] = "deterministic",
    retrieval: Annotated[
        str,
        typer.Option("--retrieval", help="Retrieval mode."),
    ] = "repo+failure",
    root: Annotated[
        Path | None,
        typer.Option("--root", file_okay=False, dir_okay=True, resolve_path=True),
    ] = None,
    dsn: Annotated[
        str | None,
        typer.Option("--dsn", help="PostgreSQL pgvector DSN. Defaults to AGENTOPS_PGVECTOR_DSN."),
    ] = None,
) -> None:
    """Run one deterministic fixture task."""
    if agent != "deterministic":
        console.print("Only --agent deterministic is implemented for fixture runs.")
        raise typer.Exit(code=1)
    mode = _retrieval_mode(retrieval)
    vector_store, embedding_provider = _retrieval_dependencies(mode, dsn)
    runner = EvalRunner(
        run_manager=_run_manager(root),
        backend=SbxSandboxBackend(),
        vector_store=vector_store,
        embedding_provider=embedding_provider,
    )
    try:
        metrics = runner.run_task(task_id=task_id, suite_name="adhoc", retrieval_mode=mode)
    except (RuntimeError, ValueError) as exc:
        console.print(f"run failed: {exc}")
        raise typer.Exit(code=1) from exc
    console.print(
        f"Run {metrics.metrics['run_id']} completed: {'passed' if metrics.passed else 'failed'}"
    )


@app.command(name="eval")
def eval_suite(
    suite: Annotated[str, typer.Option("--suite", help="Fixture suite name.")],
    retrieval: Annotated[str, typer.Option("--retrieval", help="Retrieval mode.")],
    root: Annotated[
        Path | None,
        typer.Option("--root", file_okay=False, dir_okay=True, resolve_path=True),
    ] = None,
    dsn: Annotated[
        str | None,
        typer.Option("--dsn", help="PostgreSQL pgvector DSN. Defaults to AGENTOPS_PGVECTOR_DSN."),
    ] = None,
) -> None:
    """Run a fixture eval suite."""
    mode = _retrieval_mode(retrieval)
    vector_store, embedding_provider = _retrieval_dependencies(mode, dsn)
    runner = EvalRunner(
        run_manager=_run_manager(root),
        backend=SbxSandboxBackend(),
        vector_store=vector_store,
        embedding_provider=embedding_provider,
    )
    try:
        report = runner.run_suite(suite_name=suite, retrieval_mode=mode)
    except (RuntimeError, ValueError) as exc:
        console.print(f"eval failed: {exc}")
        raise typer.Exit(code=1) from exc
    console.print(f"Eval {suite} {mode}: {report.passed_count}/{len(report.metrics)} tasks passed.")
    for run_id in report.run_ids:
        console.print(f"run_id={run_id}")


@app.command()
def replay(
    run_id: UUID,
    retrieval: Annotated[
        str,
        typer.Option("--retrieval", help="Replay retrieval mode: recorded or recompute."),
    ] = "recorded",
    root: Annotated[
        Path | None,
        typer.Option("--root", file_okay=False, dir_okay=True, resolve_path=True),
    ] = None,
    dsn: Annotated[
        str | None,
        typer.Option("--dsn", help="PostgreSQL pgvector DSN for recompute mode."),
    ] = None,
) -> None:
    """Replay retrieval evidence for a run."""
    replay_mode = _replay_mode(retrieval)
    vector_store = None
    embedding_provider = None
    if replay_mode == "recompute":
        vector_store, embedding_provider = _required_pgvector_dependencies(dsn)
    try:
        report = ReplayService(
            run_manager=_run_manager(root),
            vector_store=vector_store,
            embedding_provider=embedding_provider,
        ).replay(run_id=run_id, retrieval=replay_mode)
    except (RuntimeError, FileNotFoundError) as exc:
        console.print(f"replay failed: {exc}")
        raise typer.Exit(code=1) from exc
    console.print(
        f"Replay {replay_mode} succeeded: {len(report.retrieval_events)} retrieval events, "
        f"overlap@k={report.retrieval_hit_overlap_at_k:.3f}"
    )


@app.command(name="fork")
def fork_run(
    run_id: UUID,
    checkpoint: Annotated[UUID, typer.Option("--checkpoint", help="Checkpoint to fork from.")],
    root: Annotated[
        Path | None,
        typer.Option("--root", file_okay=False, dir_okay=True, resolve_path=True),
    ] = None,
) -> None:
    """Fork a run workspace from a checkpoint."""
    run_manager = _run_manager(root)
    checkpoint_manager = GitCheckpointManager(run_manager)
    try:
        report = ForkService(
            run_manager=run_manager,
            checkpoint_manager=checkpoint_manager,
        ).fork(source_run_id=run_id, checkpoint_id=checkpoint)
    except RuntimeError as exc:
        console.print(f"fork failed: {exc}")
        raise typer.Exit(code=1) from exc
    console.print(
        f"Forked {report.source_run_id} at {report.checkpoint_id} into {report.target_run_id}."
    )


@app.command()
def compare(
    run_id_a: UUID,
    run_id_b: UUID,
    root: Annotated[
        Path | None,
        typer.Option("--root", file_okay=False, dir_okay=True, resolve_path=True),
    ] = None,
) -> None:
    """Compare two run metrics files."""
    run_manager = _run_manager(root)
    metrics_a = read_eval_metrics(run_manager.metrics_path(run_id_a))
    metrics_b = read_eval_metrics(run_manager.metrics_path(run_id_b))
    console.print(
        f"{run_id_a}: passed={metrics_a.passed} commands={metrics_a.command_count} "
        f"failed_tests={metrics_a.failed_test_runs}"
    )
    console.print(
        f"{run_id_b}: passed={metrics_b.passed} commands={metrics_b.command_count} "
        f"failed_tests={metrics_b.failed_test_runs}"
    )


def _latest_checkpoint(run_manager: RunManager, run_id: UUID) -> CheckpointRecord:
    records = [
        CheckpointRecord.model_validate_json(metadata_path.read_text(encoding="utf-8"))
        for metadata_path in run_manager.checkpoints_dir(run_id).glob("*/metadata.json")
    ]
    if not records:
        console.print(f"No checkpoints found for run {run_id}.")
        raise typer.Exit(code=1)
    return max(records, key=lambda record: record.checkpoint_seq)


@memory_app.command(name="search")
def memory_search(
    query: Annotated[str, typer.Option("--query", help="Search query.")],
    run_id: Annotated[UUID, typer.Option("--run-id", help="Run id for current-run scope.")],
    scope: Annotated[str, typer.Option("--scope", help="Memory scope.")] = "current-run",
    kind: Annotated[
        str,
        typer.Option("--kind", help="Comma-separated evidence kinds."),
    ] = "repo_code,repo_test,test_failure",
    checkpoint_seq: Annotated[
        int | None,
        typer.Option("--checkpoint-seq", help="Current checkpoint sequence."),
    ] = None,
    dsn: Annotated[
        str | None,
        typer.Option("--dsn", help="PostgreSQL pgvector DSN. Defaults to AGENTOPS_PGVECTOR_DSN."),
    ] = None,
    root: Annotated[
        Path | None,
        typer.Option("--root", file_okay=False, dir_okay=True, resolve_path=True),
    ] = None,
) -> None:
    """Search evidence memory."""
    if scope != "current-run":
        console.print("Only --scope current-run is supported.")
        raise typer.Exit(code=1)
    run_manager = _run_manager(root)
    checkpoint = (
        _latest_checkpoint(run_manager, run_id)
        if checkpoint_seq is None
        else _checkpoint_by_sequence(run_manager, run_id, checkpoint_seq)
    )
    checkpoints = _checkpoint_records(run_manager, run_id)
    checkpoint_ids = checkpoint_scope_ids(
        run_id=run_id,
        current_checkpoint_seq=checkpoint.checkpoint_seq,
        checkpoints=checkpoints,
    )
    vector_store, embedding_provider = _required_pgvector_dependencies(dsn)
    source_kinds = _source_kinds(kind)
    query_embedding = embedding_provider.embed_texts([query])[0]
    results = vector_store.search(
        query_embedding=query_embedding,
        k=8,
        run_id=run_id,
        checkpoint_ids=checkpoint_ids,
        source_kinds=source_kinds,
    )
    for result in results:
        console.print(
            f"{result.rank}. {result.chunk.chunk_id} "
            f"{result.chunk.source_kind} score={result.score:.3f} "
            f"{result.chunk.source_uri}"
        )


@memory_app.command(name="inspect")
def memory_inspect(
    chunk_id: UUID,
    run_id: Annotated[UUID, typer.Option("--run-id", help="Run id for current-run scope.")],
    checkpoint_seq: Annotated[int, typer.Option("--checkpoint-seq", help="Checkpoint sequence.")],
    dsn: Annotated[
        str | None,
        typer.Option("--dsn", help="PostgreSQL pgvector DSN. Defaults to AGENTOPS_PGVECTOR_DSN."),
    ] = None,
    root: Annotated[
        Path | None,
        typer.Option("--root", file_okay=False, dir_okay=True, resolve_path=True),
    ] = None,
) -> None:
    """Inspect one evidence chunk."""
    run_manager = _run_manager(root)
    vector_store, embedding_provider = _required_pgvector_dependencies(dsn)
    result = RetrievalService(vector_store, embedding_provider).inspect_evidence(
        chunk_id=chunk_id,
        run_id=run_id,
        current_checkpoint_seq=checkpoint_seq,
        checkpoints=_checkpoint_records(run_manager, run_id),
    )
    if result is None:
        console.print(f"Evidence chunk not found: {chunk_id}")
        raise typer.Exit(code=1)
    console.print(result.content)


def _run_manager(root: Path | None) -> RunManager:
    target_root = root if root is not None else Path.cwd()
    return RunManager(target_root / ".agentops" / "runs")


def _retrieval_mode(raw_mode: str) -> RetrievalMode:
    if raw_mode not in retrieval_modes():
        console.print(f"Unknown retrieval mode: {raw_mode}")
        raise typer.Exit(code=1)
    return cast(RetrievalMode, raw_mode)


def _replay_mode(raw_mode: str) -> ReplayRetrievalMode:
    if raw_mode not in {"recorded", "recompute"}:
        console.print(f"Unknown replay retrieval mode: {raw_mode}")
        raise typer.Exit(code=1)
    return cast(ReplayRetrievalMode, raw_mode)


def _retrieval_dependencies(
    retrieval_mode: RetrievalMode,
    dsn: str | None,
) -> tuple[PgVectorStore | None, LocalEmbeddingProvider | None]:
    if retrieval_mode == "none":
        return None, None
    return _required_pgvector_dependencies(dsn)


def _required_pgvector_dependencies(
    dsn: str | None,
) -> tuple[PgVectorStore, LocalEmbeddingProvider]:
    database_dsn = dsn if dsn is not None else os.environ.get("AGENTOPS_PGVECTOR_DSN")
    if database_dsn is None:
        console.print("AGENTOPS_PGVECTOR_DSN or --dsn is required for retrieval.")
        raise typer.Exit(code=1)
    return PgVectorStore(database_dsn), LocalEmbeddingProvider()


def _run_rag_doctor() -> None:
    database_dsn = os.environ.get("AGENTOPS_PGVECTOR_DSN")
    if database_dsn is None:
        raise RuntimeError("AGENTOPS_PGVECTOR_DSN is required")
    if importlib.util.find_spec("sentence_transformers") is None:
        raise RuntimeError("sentence-transformers is not importable")
    with psycopg.connect(database_dsn) as connection, connection.cursor() as cursor:
        cursor.execute("SELECT 1")
        if cursor.fetchone() is None:
            raise RuntimeError("pgvector database did not return a health-check row")


def _checkpoint_records(run_manager: RunManager, run_id: UUID) -> list[CheckpointRecord]:
    return [
        CheckpointRecord.model_validate_json(metadata_path.read_text(encoding="utf-8"))
        for metadata_path in run_manager.checkpoints_dir(run_id).glob("*/metadata.json")
    ]


def _checkpoint_by_sequence(
    run_manager: RunManager,
    run_id: UUID,
    checkpoint_seq: int,
) -> CheckpointRecord:
    for checkpoint in _checkpoint_records(run_manager, run_id):
        if checkpoint.checkpoint_seq == checkpoint_seq:
            return checkpoint
    console.print(f"No checkpoint seq {checkpoint_seq} found for run {run_id}.")
    raise typer.Exit(code=1)


def _source_kinds(raw_kinds: str) -> set[EvidenceSourceKind]:
    allowed = {
        "repo_code",
        "repo_test",
        "test_failure",
        "command_summary",
        "diff_summary",
        "patch_case",
        "policy_doc",
    }
    values = {kind.strip() for kind in raw_kinds.split(",") if kind.strip()}
    unknown = values - allowed
    if unknown:
        console.print(f"Unknown evidence kind(s): {', '.join(sorted(unknown))}")
        raise typer.Exit(code=1)
    return cast(set[EvidenceSourceKind], values)
