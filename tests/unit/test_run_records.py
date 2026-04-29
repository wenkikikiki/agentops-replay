from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import pytest

from agentops.runs.records import CheckpointRecord, TraceEvent
from agentops.runs.run_manager import RunAlreadyExistsError, RunManager
from agentops.runs.traces import (
    CorruptTraceFileError,
    DuplicateTraceEventSequenceError,
    OutOfOrderTraceEventSequenceError,
    TraceRecorder,
)
from agentops.runtime.command_result import CommandResult


def test_run_manager_creates_manifest_and_run_layout(tmp_path: Path) -> None:
    manager = RunManager(tmp_path / ".agentops" / "runs")
    run_id = uuid4()

    record = manager.create_run(
        run_id=run_id,
        task_id="calc_001_operator_precedence",
        sandbox_backend="fake",
        retrieval_mode="repo+failure",
    )

    assert record.run_id == run_id
    assert manager.manifest_path(run_id).is_file()
    assert manager.workspace_repo_path(run_id).is_dir()
    assert manager.artifacts_dir(run_id).is_dir()
    assert manager.checkpoints_dir(run_id).is_dir()
    assert manager.traces_path(run_id).is_file()
    assert manager.metrics_path(run_id).read_text(encoding="utf-8") == "{}\n"
    assert manager.final_patch_path(run_id).is_file()
    assert manager.load_manifest(run_id) == record


def test_run_manager_rejects_existing_run_id(tmp_path: Path) -> None:
    manager = RunManager(tmp_path / ".agentops" / "runs")
    run_id = uuid4()
    manager.create_run(
        run_id=run_id,
        task_id="calc_001_operator_precedence",
        sandbox_backend="fake",
        retrieval_mode="none",
    )

    with pytest.raises(RunAlreadyExistsError) as exc_info:
        manager.create_run(
            run_id=run_id,
            task_id="other_task",
            sandbox_backend="fake",
            retrieval_mode="repo",
        )

    assert exc_info.value.run_id == run_id


def test_trace_recorder_appends_ordered_events(tmp_path: Path) -> None:
    run_id = uuid4()
    recorder = TraceRecorder(tmp_path / "traces.jsonl", run_id)

    first = recorder.append_event(event_kind="run_started", payload={"task_id": "calc"})
    second = recorder.append_event(
        event_kind="command_finished",
        payload={"command": "pytest", "exit_code": 0},
    )

    assert first.event_seq == 0
    assert second.event_seq == 1
    assert recorder.read_events() == [first, second]


def test_trace_recorder_rejects_duplicate_event_sequence(tmp_path: Path) -> None:
    run_id = uuid4()
    recorder = TraceRecorder(tmp_path / "traces.jsonl", run_id)
    recorder.append_event(event_kind="run_started", payload={})
    duplicate = TraceEvent(run_id=run_id, event_seq=0, event_kind="duplicate", payload={})

    with pytest.raises(DuplicateTraceEventSequenceError) as exc_info:
        recorder.append(duplicate)

    assert exc_info.value.event_seq == 0


def test_trace_recorder_rejects_out_of_order_event_sequence(tmp_path: Path) -> None:
    run_id = uuid4()
    recorder = TraceRecorder(tmp_path / "traces.jsonl", run_id)
    out_of_order = TraceEvent(run_id=run_id, event_seq=1, event_kind="gap", payload={})

    with pytest.raises(OutOfOrderTraceEventSequenceError) as exc_info:
        recorder.append(out_of_order)

    assert exc_info.value.event_seq == 1
    assert exc_info.value.expected_event_seq == 0


def test_trace_recorder_serializes_concurrent_appends(tmp_path: Path) -> None:
    run_id = uuid4()
    event_count = 12
    trace_path = tmp_path / "traces.jsonl"

    def append_event(index: int) -> int:
        recorder = TraceRecorder(trace_path, run_id)
        event = recorder.append_event(event_kind="parallel_event", payload={"index": index})
        return event.event_seq

    with ThreadPoolExecutor(max_workers=event_count) as executor:
        event_sequences = list(executor.map(append_event, range(event_count)))

    recorder = TraceRecorder(trace_path, run_id)
    assert sorted(event_sequences) == list(range(event_count))
    assert [event.event_seq for event in recorder.read_events()] == list(range(event_count))


def test_trace_recorder_rejects_event_for_other_run(tmp_path: Path) -> None:
    recorder = TraceRecorder(tmp_path / "traces.jsonl", uuid4())
    other_run_event = TraceEvent(run_id=uuid4(), event_seq=0, event_kind="wrong_run", payload={})

    with pytest.raises(ValueError, match="does not match recorder run_id"):
        recorder.append(other_run_event)


def test_trace_recorder_rejects_corrupt_existing_sequence_gap(tmp_path: Path) -> None:
    run_id = uuid4()
    trace_path = tmp_path / "traces.jsonl"
    first = TraceEvent(run_id=run_id, event_seq=0, event_kind="first", payload={})
    gap = TraceEvent(run_id=run_id, event_seq=2, event_kind="gap", payload={})
    trace_path.write_text(f"{first.model_dump_json()}\n{gap.model_dump_json()}\n", encoding="utf-8")
    recorder = TraceRecorder(trace_path, run_id)

    with pytest.raises(CorruptTraceFileError, match="not contiguous"):
        recorder.append_event(event_kind="after_gap", payload={})


def test_trace_recorder_rejects_corrupt_existing_foreign_run_id(tmp_path: Path) -> None:
    run_id = uuid4()
    trace_path = tmp_path / "traces.jsonl"
    foreign_event = TraceEvent(run_id=uuid4(), event_seq=0, event_kind="foreign", payload={})
    trace_path.write_text(f"{foreign_event.model_dump_json()}\n", encoding="utf-8")
    recorder = TraceRecorder(trace_path, run_id)

    with pytest.raises(CorruptTraceFileError, match="does not match recorder run_id"):
        recorder.read_events()


def test_trace_event_rejects_non_finite_float_payload() -> None:
    with pytest.raises(ValueError, match="non-finite float"):
        TraceEvent(
            run_id=uuid4(), event_seq=0, event_kind="bad_score", payload={"score": float("nan")}
        )


def test_trace_recorder_revalidates_mutated_payload_before_append(tmp_path: Path) -> None:
    run_id = uuid4()
    recorder = TraceRecorder(tmp_path / "traces.jsonl", run_id)
    event = TraceEvent(run_id=run_id, event_seq=0, event_kind="mutated", payload={"score": 1.0})
    event.payload["score"] = float("nan")

    with pytest.raises(ValueError, match="non-finite float"):
        recorder.append(event)


def test_command_result_round_trips_json() -> None:
    checkpoint_id = uuid4()
    result = CommandResult(
        command=["bash", "-lc", "pytest"],
        cwd="/workspace/repo",
        stdout="1 passed",
        stderr="",
        exit_code=0,
        duration_ms=123,
        timeout_seconds=30,
        checkpoint_id=checkpoint_id,
    )

    loaded = CommandResult.from_json(result.to_json())

    assert loaded == result
    assert loaded.checkpoint_id == checkpoint_id


def test_checkpoint_record_validates_required_fields() -> None:
    run_id = uuid4()
    checkpoint = CheckpointRecord(run_id=run_id, checkpoint_seq=0, git_commit="abc123")

    assert checkpoint.run_id == run_id
    assert checkpoint.checkpoint_seq == 0
