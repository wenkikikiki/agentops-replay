from __future__ import annotations

from pathlib import Path
from typing import cast
from uuid import UUID, uuid4

import pytest

from agentops.evidence.embeddings import FakeEmbeddingProvider
from agentops.evidence.failure_parser import compute_failure_signature, parse_pytest_failures
from agentops.evidence.memory import FailureEvidenceIndexer, PatchEvidenceIndexer
from agentops.evidence.redaction import SecretContentError, SecretPathError
from agentops.evidence.retrieval import RepoIndexer, RetrievalService
from agentops.evidence.vector_store import EMBEDDING_DIMENSION, EvidenceChunk, FakeVectorStore
from agentops.runs.records import (
    CheckpointRecord,
    JsonValue,
    RunRecord,
    RunStatus,
    SandboxBackendName,
)
from agentops.runs.traces import TraceRecorder

SHA256_HEX_LENGTH = 64


def run_record(
    run_id: UUID,
    *,
    sandbox_backend: str = "fake",
    status: str = "running",
) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        task_id="calc_001_operator_precedence",
        sandbox_backend=cast(SandboxBackendName, sandbox_backend),
        retrieval_mode="repo+failure",
        status=cast(RunStatus, status),
    )


def checkpoint(
    run_id: UUID,
    sequence: int = 0,
    parent_checkpoint_id: UUID | None = None,
) -> CheckpointRecord:
    return CheckpointRecord(
        run_id=run_id,
        parent_checkpoint_id=parent_checkpoint_id,
        checkpoint_seq=sequence,
        git_commit=f"commit-{sequence}",
    )


def pytest_failure_output() -> str:
    return "\n".join(
        [
            "________________________ test_operator_precedence ________________________",
            "",
            "    def test_operator_precedence():",
            ">       assert evaluate('2 + 3 * 4') == 14",
            "E       assert 20 == 14",
            "",
            "tests/test_calc.py:7: AssertionError",
            "FAILED tests/test_calc.py::test_operator_precedence - assert 20 == 14",
        ]
    )


def test_parse_pytest_assertion_failure() -> None:
    command_event_id = uuid4()
    checkpoint_id = uuid4()

    failures = parse_pytest_failures(
        pytest_failure_output(),
        command_event_id=command_event_id,
        checkpoint_id=checkpoint_id,
    )

    assert len(failures) == 1
    assert failures[0].framework == "pytest"
    assert failures[0].test_name == "test_operator_precedence"
    assert failures[0].assertion_kind == "assert_equal"
    assert failures[0].top_project_stack_frame == "tests/test_calc.py:7"
    assert failures[0].normalized_error_message == "expected 14 got 20"
    assert failures[0].command_event_id == command_event_id


def test_failure_signature_is_stable() -> None:
    first = compute_failure_signature(
        framework="pytest",
        test_name="test_operator_precedence",
        assertion_kind="assert_equal",
        top_project_stack_frame="tests/test_calc.py:7",
        normalized_error_message="expected 14 got 20",
    )
    second = compute_failure_signature(
        framework="pytest",
        test_name="test_operator_precedence",
        assertion_kind="assert_equal",
        top_project_stack_frame="tests/test_calc.py:7",
        normalized_error_message="expected 14 got 20",
    )

    assert first == second
    assert len(first) == SHA256_HEX_LENGTH


def test_indexes_failed_command_output_as_test_failure() -> None:
    run_id = uuid4()
    run = run_record(run_id)
    current_checkpoint = checkpoint(run_id)
    command_event_id = uuid4()
    store = FakeVectorStore()
    provider = FakeEmbeddingProvider()

    indexed = FailureEvidenceIndexer(store, provider).index_pytest_output(
        run=run,
        checkpoint=current_checkpoint,
        command_event_id=command_event_id,
        output=pytest_failure_output(),
    )

    assert len(indexed.failures) == 1
    assert len(indexed.chunks) == 1
    assert indexed.chunks[0].source_kind == "test_failure"
    assert indexed.chunks[0].metadata["command_event_id"] == str(command_event_id)
    assert indexed.chunks[0].metadata["failure_signature"] == indexed.failures[0].failure_signature


def test_memory_indexers_require_ancestry_for_parented_checkpoints() -> None:
    run_id = uuid4()
    run = run_record(run_id)
    patch_run = run_record(run_id, sandbox_backend="sbx", status="passed")
    parent = checkpoint(run_id)
    child = checkpoint(run_id, sequence=1, parent_checkpoint_id=parent.checkpoint_id)

    with pytest.raises(ValueError, match="checkpoint_ancestry"):
        FailureEvidenceIndexer(FakeVectorStore(), FakeEmbeddingProvider()).index_pytest_output(
            run=run,
            checkpoint=child,
            command_event_id=uuid4(),
            output=pytest_failure_output(),
        )

    with pytest.raises(ValueError, match="checkpoint_ancestry"):
        PatchEvidenceIndexer(FakeVectorStore(), FakeEmbeddingProvider()).index_diff_summary(
            run=run,
            checkpoint=child,
            diff_text="diff --git a/src/calc.py b/src/calc.py\n+return 14\n",
        )

    with pytest.raises(ValueError, match="checkpoint_ancestry"):
        PatchEvidenceIndexer(FakeVectorStore(), FakeEmbeddingProvider()).index_patch_case(
            run=patch_run,
            checkpoint=child,
            task_id="calc_001_operator_precedence",
            failure_signature="failure-signature",
            patch_text="diff --git a/src/calc.py b/src/calc.py\n",
            passed=True,
            visibility="shared_benchmark",
        )

    indexed = PatchEvidenceIndexer(FakeVectorStore(), FakeEmbeddingProvider()).index_diff_summary(
        run=run,
        checkpoint=child,
        diff_text="diff --git a/src/calc.py b/src/calc.py\n+return 14\n",
        checkpoint_ancestry=[parent, child],
    )

    assert indexed.checkpoint_id == child.checkpoint_id


def test_refuses_secret_bearing_failure_output() -> None:
    run_id = uuid4()
    run = run_record(run_id)
    secret_output = "\n".join(
        [
            "____________________________ test_secret ____________________________",
            "E       assert 'sk-proj-" + ("A" * 24) + "' == 'safe'",
            "tests/test_secret.py:3: AssertionError",
        ]
    )

    with pytest.raises(SecretContentError):
        FailureEvidenceIndexer(FakeVectorStore(), FakeEmbeddingProvider()).index_pytest_output(
            run=run,
            checkpoint=checkpoint(run_id),
            command_event_id=uuid4(),
            output=secret_output,
        )


def test_retrieves_failure_context_and_relevant_repo_file(tmp_path: Path) -> None:
    run_id = uuid4()
    run = run_record(run_id)
    current_checkpoint = checkpoint(run_id)
    command_event_id = uuid4()
    repo_path = tmp_path / "repo"
    repo_path.mkdir()
    (repo_path / "src").mkdir()
    (repo_path / "src" / "calc.py").write_text(
        "def evaluate(expression):\n    return 20\n",
        encoding="utf-8",
    )
    store = FakeVectorStore()
    provider = FakeEmbeddingProvider()
    RepoIndexer(store, provider).index_repo(
        repo_path=repo_path,
        run=run,
        checkpoint=current_checkpoint,
    )
    FailureEvidenceIndexer(store, provider).index_pytest_output(
        run=run,
        checkpoint=current_checkpoint,
        command_event_id=command_event_id,
        output=pytest_failure_output(),
    )
    FailureEvidenceIndexer(store, provider).index_pytest_output(
        run=run,
        checkpoint=current_checkpoint,
        command_event_id=uuid4(),
        output=pytest_failure_output(),
    )

    recorder = TraceRecorder(tmp_path / "traces.jsonl", run_id)
    results = RetrievalService(store, provider, recorder).retrieve_failure_context(
        command_event_id=command_event_id,
        k=5,
        run_id=run_id,
        current_checkpoint_seq=current_checkpoint.checkpoint_seq,
        checkpoints=[current_checkpoint],
    )

    assert "test_failure" in {result.source_kind for result in results}
    assert "repo_code" in {result.source_kind for result in results}
    assert [
        result.metadata["command_event_id"]
        for result in results
        if result.source_kind == "test_failure"
    ] == [str(command_event_id)]
    assert [result.rank for result in results] == list(range(1, len(results) + 1))
    events = recorder.read_events()
    filters = cast("dict[str, JsonValue]", events[0].payload["filters"])
    assert events[0].event_kind == "retrieval_failure_context"
    assert filters["command_event_id"] == str(command_event_id)


def test_patch_case_is_indexed_only_after_passed_eval() -> None:
    run_id = uuid4()
    fake_run = run_record(run_id, status="passed")
    failed_run = run_record(run_id, sandbox_backend="sbx", status="failed")
    run = run_record(run_id, sandbox_backend="sbx", status="passed")
    current_checkpoint = checkpoint(run_id)
    store = FakeVectorStore()
    provider = FakeEmbeddingProvider()
    indexer = PatchEvidenceIndexer(store, provider)

    skipped = indexer.index_patch_case(
        run=run,
        checkpoint=current_checkpoint,
        task_id="calc_001_operator_precedence",
        failure_signature="failure-signature",
        patch_text="diff --git a/src/calc.py b/src/calc.py\n",
        passed=False,
        visibility="shared_benchmark",
    )
    unshared = indexer.index_patch_case(
        run=run,
        checkpoint=current_checkpoint,
        task_id="calc_001_operator_precedence",
        failure_signature="failure-signature",
        patch_text="diff --git a/src/calc.py b/src/calc.py\n",
        passed=True,
    )
    failed_run_patch = indexer.index_patch_case(
        run=failed_run,
        checkpoint=current_checkpoint,
        task_id="calc_001_operator_precedence",
        failure_signature="failure-signature",
        patch_text="diff --git a/src/calc.py b/src/calc.py\n",
        passed=True,
        visibility="shared_benchmark",
    )
    indexed = indexer.index_patch_case(
        run=run,
        checkpoint=current_checkpoint,
        task_id="calc_001_operator_precedence",
        failure_signature="failure-signature",
        patch_text="diff --git a/src/calc.py b/src/calc.py\n",
        passed=True,
        visibility="shared_benchmark",
    )

    assert skipped is None
    assert unshared is None
    assert failed_run_patch is None
    assert indexed is not None
    assert indexed.source_kind == "patch_case"
    assert indexed.metadata["visibility"] == "shared_benchmark"
    with pytest.raises(ValueError, match="sandbox_backend='sbx'"):
        indexer.index_patch_case(
            run=fake_run,
            checkpoint=current_checkpoint,
            task_id="calc_001_operator_precedence",
            failure_signature="failure-signature",
            patch_text="diff --git a/src/calc.py b/src/calc.py\n",
            passed=True,
            visibility="shared_benchmark",
        )


def test_retrieves_only_shared_similar_patch_cases(tmp_path: Path) -> None:
    run_id = uuid4()
    run = run_record(run_id, sandbox_backend="sbx", status="passed")
    current_checkpoint = checkpoint(run_id)
    store = FakeVectorStore()
    provider = FakeEmbeddingProvider()
    indexer = PatchEvidenceIndexer(store, provider)
    shared = indexer.index_patch_case(
        run=run,
        checkpoint=current_checkpoint,
        task_id="shared",
        failure_signature="signature",
        patch_text="diff --git a/src/calc.py b/src/calc.py\n",
        passed=True,
        visibility="shared_benchmark",
    )
    private = EvidenceChunk(
        run_id=run_id,
        checkpoint_id=current_checkpoint.checkpoint_id,
        source_kind="patch_case",
        source_uri="patch-case://private/signature",
        content_hash="private-hash",
        content="private patch signature",
        metadata={"visibility": "private", "failure_signature": "signature"},
        embedding=tuple([0.0] * EMBEDDING_DIMENSION),
        embedding_model=provider.model_name,
    )
    store.insert_chunk(private)

    recorder = TraceRecorder(tmp_path / "patch_traces.jsonl", run_id)
    results = RetrievalService(store, provider, recorder).retrieve_similar_patch_cases(
        failure_signature="signature",
        k=5,
    )
    events = recorder.read_events()
    filters = cast("dict[str, JsonValue]", events[0].payload["filters"])

    assert events[0].event_kind == "retrieval_similar_patch_cases"
    assert filters["visibility"] == "shared_benchmark"

    assert shared is not None
    assert [result.chunk_id for result in results] == [shared.chunk_id]


def test_indexes_diff_summary() -> None:
    run_id = uuid4()
    run = run_record(run_id)
    current_checkpoint = checkpoint(run_id)

    chunk = PatchEvidenceIndexer(FakeVectorStore(), FakeEmbeddingProvider()).index_diff_summary(
        run=run,
        checkpoint=current_checkpoint,
        diff_text="diff --git a/src/calc.py b/src/calc.py\n+return 14\n",
    )

    assert chunk.source_kind == "diff_summary"
    assert chunk.metadata["checkpoint_id"] == str(current_checkpoint.checkpoint_id)


def test_refuses_secret_diff_paths_and_content() -> None:
    run_id = uuid4()
    run = run_record(run_id)
    indexer = PatchEvidenceIndexer(FakeVectorStore(), FakeEmbeddingProvider())

    with pytest.raises(SecretPathError):
        indexer.index_diff_summary(
            run=run,
            checkpoint=checkpoint(run_id),
            diff_text="diff --git a/.env b/.env\n+TOKEN=safe-ish\n",
        )
    secret_path_diffs = [
        "--- .env\n+++ .env\n+TOKEN=safe-ish\n",
        '--- "a/.env"\t2026-01-01\n+++ "b/.env"\t2026-01-01\n+TOKEN=safe-ish\n',
        "rename from .env\nrename to src/config.txt\n",
        'rename from ".env"\nrename to src/config.txt\n',
        "copy from src/template.py\ncopy to credentials.txt\n",
    ]
    for diff_text in secret_path_diffs:
        with pytest.raises(SecretPathError):
            indexer.index_diff_summary(
                run=run,
                checkpoint=checkpoint(run_id),
                diff_text=diff_text,
            )

    with pytest.raises(SecretContentError):
        indexer.index_diff_summary(
            run=run,
            checkpoint=checkpoint(run_id),
            diff_text="diff --git a/src/calc.py b/src/calc.py\n+AWS_ACCESS_KEY_ID="
            + ("A" * 20)
            + "\n",
        )
