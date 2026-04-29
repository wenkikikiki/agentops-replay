from __future__ import annotations

from pathlib import Path
from uuid import UUID, uuid4

import pytest

from agentops.evidence import pgvector_store
from agentops.evidence.chunking import chunk_file
from agentops.evidence.embeddings import FakeEmbeddingProvider
from agentops.evidence.retrieval import (
    CheckpointScopeError,
    EvidenceProvenanceError,
    RepoIndexer,
    RetrievalService,
)
from agentops.evidence.vector_store import EMBEDDING_DIMENSION, EvidenceChunk, FakeVectorStore
from agentops.runs.checkpoints import GitCheckpointManager
from agentops.runs.records import CheckpointRecord, RunRecord
from agentops.runs.run_manager import RunManager
from agentops.runs.traces import TraceRecorder
from agentops.runs.workspace import WorkspaceManager


def run_record(run_id: UUID) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        task_id="calc_001_operator_precedence",
        sandbox_backend="fake",
        retrieval_mode="repo",
    )


def checkpoint(
    run_id: UUID,
    sequence: int,
    parent_checkpoint_id: UUID | None = None,
) -> CheckpointRecord:
    return CheckpointRecord(
        run_id=run_id,
        parent_checkpoint_id=parent_checkpoint_id,
        checkpoint_seq=sequence,
        git_commit=f"commit-{sequence}",
    )


def test_python_chunker_extracts_function_line_range() -> None:
    checkpoint_id = uuid4()
    expected_start_line = 3
    expected_end_line = 4
    content = "\n".join(
        [
            "import math",
            "",
            "def add(a, b):",
            "    return a + b",
            "",
            "class Calculator:",
            "    def value(self):",
            "        return 1",
            "",
        ]
    )

    chunks = chunk_file(Path("src/calc.py"), content, checkpoint_id)
    add_chunk = next(chunk for chunk in chunks if chunk.metadata.get("symbol") == "add")

    assert add_chunk.source_uri == "repo://src/calc.py#L3-L4"
    assert add_chunk.metadata["line_start"] == expected_start_line
    assert add_chunk.metadata["line_end"] == expected_end_line
    assert add_chunk.metadata["symbol_kind"] == "function"
    assert add_chunk.content == "def add(a, b):\n    return a + b\n"


def test_markdown_chunker_uses_80_line_windows_with_overlap() -> None:
    checkpoint_id = uuid4()
    content = "".join(f"line {line}\n" for line in range(1, 101))

    chunks = chunk_file(Path("README.md"), content, checkpoint_id)

    assert [(chunk.metadata["line_start"], chunk.metadata["line_end"]) for chunk in chunks] == [
        (1, 80),
        (61, 100),
    ]


def test_chunk_ids_are_deterministic_for_checkpoint_and_content() -> None:
    checkpoint_id = uuid4()
    content = "def add(a, b):\n    return a + b\n"

    first = chunk_file(Path("src/calc.py"), content, checkpoint_id)
    second = chunk_file(Path("src/calc.py"), content, checkpoint_id)

    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]


def test_repo_retrieval_is_scoped_to_current_or_earlier_checkpoint(tmp_path: Path) -> None:
    run_id = uuid4()
    run = run_record(run_id)
    checkpoints = [checkpoint(run_id, sequence) for sequence in range(3)]
    repo_path = tmp_path / "repo"
    repo_path.mkdir()
    (repo_path / "calc.py").write_text("def old():\n    return 'old'\n", encoding="utf-8")
    store = FakeVectorStore()
    provider = FakeEmbeddingProvider()
    indexer = RepoIndexer(store, provider)
    old_chunks = indexer.index_repo(
        repo_path=repo_path,
        run=run,
        checkpoint=checkpoints[0],
    )
    (repo_path / "calc.py").write_text("def current():\n    return 'current'\n", encoding="utf-8")
    current_chunks = indexer.index_repo(
        repo_path=repo_path,
        run=run,
        checkpoint=checkpoints[1],
    )
    (repo_path / "calc.py").write_text("def future():\n    return 'future'\n", encoding="utf-8")
    future_chunks = indexer.index_repo(
        repo_path=repo_path,
        run=run,
        checkpoint=checkpoints[2],
    )

    results = RetrievalService(store, provider).retrieve_repo_context(
        query="calc function",
        k=10,
        run_id=run_id,
        current_checkpoint_seq=1,
        checkpoints=checkpoints,
    )

    returned_checkpoint_ids = {result.checkpoint_id for result in results}
    assert checkpoints[0].checkpoint_id in returned_checkpoint_ids
    assert checkpoints[1].checkpoint_id in returned_checkpoint_ids
    assert checkpoints[2].checkpoint_id not in returned_checkpoint_ids
    assert {chunk.chunk_id for chunk in future_chunks}.isdisjoint(
        {result.chunk_id for result in results}
    )
    assert old_chunks and current_chunks


def test_inspect_evidence_returns_source_metadata(tmp_path: Path) -> None:
    run_id = uuid4()
    run = run_record(run_id)
    current_checkpoint = checkpoint(run_id, 0)
    repo_path = tmp_path / "repo"
    repo_path.mkdir()
    (repo_path / "tests").mkdir()
    (repo_path / "tests" / "test_calc.py").write_text(
        "def test_add():\n    assert 1 + 1 == 2\n",
        encoding="utf-8",
    )
    store = FakeVectorStore()
    provider = FakeEmbeddingProvider()
    chunks = RepoIndexer(store, provider).index_repo(
        repo_path=repo_path,
        run=run,
        checkpoint=current_checkpoint,
    )

    inspected = RetrievalService(store, provider).inspect_evidence(
        chunk_id=chunks[0].chunk_id,
        run_id=run_id,
        current_checkpoint_seq=current_checkpoint.checkpoint_seq,
        checkpoints=[current_checkpoint],
    )

    assert inspected is not None
    assert inspected.source_kind == "repo_test"
    assert inspected.source_uri == chunks[0].source_uri
    assert inspected.content_hash == chunks[0].content_hash
    assert inspected.embedding_model == provider.model_name


def test_retrieve_repo_context_records_retrieval_hits(tmp_path: Path) -> None:
    run_id = uuid4()
    run = run_record(run_id)
    current_checkpoint = checkpoint(run_id, 0)
    repo_path = tmp_path / "repo"
    repo_path.mkdir()
    (repo_path / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    store = FakeVectorStore()
    provider = FakeEmbeddingProvider()
    RepoIndexer(store, provider).index_repo(
        repo_path=repo_path,
        run=run,
        checkpoint=current_checkpoint,
    )
    recorder = TraceRecorder(tmp_path / "traces.jsonl", run_id)

    results = RetrievalService(store, provider, recorder).retrieve_repo_context(
        query="addition function",
        k=3,
        run_id=run_id,
        current_checkpoint_seq=current_checkpoint.checkpoint_seq,
        checkpoints=[current_checkpoint],
    )

    events = recorder.read_events()
    assert len(events) == 1
    assert events[0].event_kind == "retrieval_repo_context"
    assert events[0].checkpoint_id == current_checkpoint.checkpoint_id
    assert events[0].payload["query"] == "addition function"
    assert events[0].payload["embedding_model"] == provider.model_name
    assert events[0].payload["checkpoint_scope"] == {
        "current_checkpoint_id": str(current_checkpoint.checkpoint_id),
        "current_checkpoint_seq": current_checkpoint.checkpoint_seq,
    }
    assert events[0].payload["returned_chunks"] == [
        {
            "chunk_id": str(results[0].chunk_id),
            "content_hash": results[0].content_hash,
            "rank": results[0].rank,
            "score": results[0].score,
        }
    ]


def test_index_checkpoint_uses_checkpoint_snapshot_not_live_workspace(tmp_path: Path) -> None:
    source_repo = tmp_path / "source"
    source_repo.mkdir()
    (source_repo / "calc.py").write_text("def value():\n    return 'old'\n", encoding="utf-8")
    run_manager = RunManager(tmp_path / ".agentops" / "runs")
    run = run_manager.create_run(
        task_id="snapshot_index",
        sandbox_backend="fake",
        retrieval_mode="repo",
    )
    WorkspaceManager(run_manager).copy_source_repo(source_repo=source_repo, run_id=run.run_id)
    checkpoint_manager = GitCheckpointManager(run_manager)
    checkpoint_manager.init_repo(run.run_id)
    checkpoint_record = checkpoint_manager.create_checkpoint(run.run_id)
    workspace_repo = run_manager.workspace_repo_path(run.run_id)
    (workspace_repo / "calc.py").write_text(
        "def value():\n    return 'future'\n",
        encoding="utf-8",
    )

    chunks = RepoIndexer(FakeVectorStore(), FakeEmbeddingProvider()).index_checkpoint(
        checkpoint_manager=checkpoint_manager,
        run=run,
        checkpoint=checkpoint_record,
    )

    assert any("return 'old'" in chunk.content for chunk in chunks)
    assert all("return 'future'" not in chunk.content for chunk in chunks)


def test_index_repo_rejects_run_checkpoint_mismatch(tmp_path: Path) -> None:
    run = run_record(uuid4())
    repo_path = tmp_path / "repo"
    repo_path.mkdir()

    with pytest.raises(EvidenceProvenanceError):
        RepoIndexer(FakeVectorStore(), FakeEmbeddingProvider()).index_repo(
            repo_path=repo_path,
            run=run,
            checkpoint=checkpoint(uuid4(), 0),
        )


def test_index_repo_requires_ancestry_for_parented_checkpoint(tmp_path: Path) -> None:
    run_id = uuid4()
    run = run_record(run_id)
    parent = checkpoint(run_id, 0)
    child = checkpoint(run_id, 1, parent_checkpoint_id=parent.checkpoint_id)
    repo_path = tmp_path / "repo"
    repo_path.mkdir()
    (repo_path / "calc.py").write_text("def add():\n    return 2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="checkpoint_ancestry"):
        RepoIndexer(FakeVectorStore(), FakeEmbeddingProvider()).index_repo(
            repo_path=repo_path,
            run=run,
            checkpoint=child,
        )

    chunks = RepoIndexer(FakeVectorStore(), FakeEmbeddingProvider()).index_repo(
        repo_path=repo_path,
        run=run,
        checkpoint=child,
        checkpoint_ancestry=[parent, child],
    )

    assert chunks


def test_retrieval_requires_exact_current_checkpoint(tmp_path: Path) -> None:
    run_id = uuid4()
    run = run_record(run_id)
    first_checkpoint = checkpoint(run_id, 0)
    repo_path = tmp_path / "repo"
    repo_path.mkdir()
    (repo_path / "calc.py").write_text("def add():\n    return 1\n", encoding="utf-8")
    store = FakeVectorStore()
    provider = FakeEmbeddingProvider()
    RepoIndexer(store, provider).index_repo(
        repo_path=repo_path,
        run=run,
        checkpoint=first_checkpoint,
    )

    with pytest.raises(CheckpointScopeError):
        RetrievalService(store, provider).retrieve_repo_context(
            query="calc",
            run_id=run_id,
            current_checkpoint_seq=1,
            checkpoints=[first_checkpoint],
        )


def test_inspect_evidence_is_checkpoint_scoped(tmp_path: Path) -> None:
    run_id = uuid4()
    run = run_record(run_id)
    checkpoints = [checkpoint(run_id, sequence) for sequence in range(2)]
    repo_path = tmp_path / "repo"
    repo_path.mkdir()
    store = FakeVectorStore()
    provider = FakeEmbeddingProvider()
    (repo_path / "calc.py").write_text("def current():\n    return 1\n", encoding="utf-8")
    current_chunks = RepoIndexer(store, provider).index_repo(
        repo_path=repo_path,
        run=run,
        checkpoint=checkpoints[0],
    )
    (repo_path / "calc.py").write_text("def future():\n    return 2\n", encoding="utf-8")
    future_chunks = RepoIndexer(store, provider).index_repo(
        repo_path=repo_path,
        run=run,
        checkpoint=checkpoints[1],
    )

    service = RetrievalService(store, provider)

    assert (
        service.inspect_evidence(
            chunk_id=future_chunks[0].chunk_id,
            run_id=run_id,
            current_checkpoint_seq=0,
            checkpoints=checkpoints,
        )
        is None
    )
    assert (
        service.inspect_evidence(
            chunk_id=current_chunks[0].chunk_id,
            run_id=run_id,
            current_checkpoint_seq=0,
            checkpoints=checkpoints,
        )
        is not None
    )


def test_failed_inspect_evidence_attempt_is_traced(tmp_path: Path) -> None:
    run_id = uuid4()
    current_checkpoint = checkpoint(run_id, 0)
    store = FakeVectorStore()
    provider = FakeEmbeddingProvider()
    recorder = TraceRecorder(tmp_path / "traces.jsonl", run_id)
    missing_chunk_id = uuid4()

    result = RetrievalService(store, provider, recorder).inspect_evidence(
        chunk_id=missing_chunk_id,
        run_id=run_id,
        current_checkpoint_seq=0,
        checkpoints=[current_checkpoint],
    )

    events = recorder.read_events()
    assert result is None
    assert len(events) == 1
    assert events[0].event_kind == "inspect_evidence"
    assert events[0].payload["chunk_id"] == str(missing_chunk_id)
    assert events[0].payload["found"] is False
    assert events[0].payload["content_hash"] is None


def test_pgvector_checkpoint_sync_orders_parent_before_child() -> None:
    run_id = uuid4()
    parent = checkpoint(run_id, 0)
    child = CheckpointRecord(
        run_id=run_id,
        parent_checkpoint_id=parent.checkpoint_id,
        checkpoint_seq=1,
        git_commit="child",
    )

    ordered = pgvector_store._ordered_checkpoint_sync_records(child, [child, parent])

    assert ordered == [parent, child]


def test_pgvector_checkpoint_sync_rejects_missing_parent() -> None:
    run_id = uuid4()
    child = CheckpointRecord(
        run_id=run_id,
        parent_checkpoint_id=uuid4(),
        checkpoint_seq=1,
        git_commit="child",
    )

    with pytest.raises(ValueError, match="parent checkpoints"):
        pgvector_store._ordered_checkpoint_sync_records(child, [child])


def test_pgvector_replacement_scope_validation_rejects_bad_chunk_kind() -> None:
    run_id = uuid4()
    run = run_record(run_id)
    current_checkpoint = checkpoint(run_id, 0)
    chunk = EvidenceChunk(
        run_id=run_id,
        checkpoint_id=current_checkpoint.checkpoint_id,
        source_kind="test_failure",
        source_uri="repo://failure",
        content_hash="hash",
        content="failure",
        metadata={},
        embedding=tuple([0.0] * EMBEDDING_DIMENSION),
        embedding_model="fake",
    )

    with pytest.raises(ValueError, match="source_kind"):
        pgvector_store._validate_checkpoint_chunk_scope(
            run=run,
            checkpoint=current_checkpoint,
            checkpoint_ancestry=[current_checkpoint],
            source_kinds={"repo_code", "repo_test"},
            chunks=[chunk],
        )
