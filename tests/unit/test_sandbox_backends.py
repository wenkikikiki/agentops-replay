from __future__ import annotations

import importlib.util
from pathlib import Path
from uuid import uuid4

import pytest

import agentops.runtime
from agentops.config import AgentOpsEnvironment, AgentOpsSettings
from agentops.evals.metrics import EvalMetrics
from agentops.runs.records import JsonValue
from agentops.runs.traces import TraceRecorder
from agentops.runtime.backend_selection import (
    FakeBackendNotAllowedError,
    UnsupportedSandboxBackendError,
    select_sandbox_backend,
)
from agentops.runtime.fake_backend import FakeSandboxBackend


def test_fake_backend_exec_result_can_be_recorded_in_trace(tmp_path: Path) -> None:
    run_id = uuid4()
    backend = FakeSandboxBackend()
    handle = backend.create(run_id, tmp_path / "workspace")

    result = backend.exec(
        sandbox_name=handle.name,
        command=["python", "-m", "pytest"],
        cwd="/workspace/repo",
        timeout_seconds=30,
    )
    recorder = TraceRecorder(tmp_path / "traces.jsonl", run_id)
    event = recorder.append_event(
        event_kind="command_finished",
        payload={"result": result.model_dump(mode="json")},
    )

    assert backend.name == "fake"
    assert event.event_seq == 0
    result_payload = recorder.read_events()[0].payload["result"]
    assert isinstance(result_payload, dict)
    command_payload: JsonValue = result_payload["command"]
    assert command_payload == ["python", "-m", "pytest"]


def test_fake_backend_selection_requires_test_environment() -> None:
    settings = AgentOpsSettings(
        env=AgentOpsEnvironment.DEVELOPMENT,
        sandbox_backend="fake",
    )

    with pytest.raises(FakeBackendNotAllowedError):
        select_sandbox_backend(settings)


def test_fake_backend_selection_allowed_in_test_environment() -> None:
    settings = AgentOpsSettings(env=AgentOpsEnvironment.TEST, sandbox_backend="fake")

    backend = select_sandbox_backend(settings)

    assert backend.name == "fake"


def test_unknown_backend_selection_fails() -> None:
    settings = AgentOpsSettings(env=AgentOpsEnvironment.TEST, sandbox_backend="container")

    with pytest.raises(UnsupportedSandboxBackendError):
        select_sandbox_backend(settings)


def test_eval_metrics_reject_fake_backend() -> None:
    with pytest.raises(ValueError, match="sandbox_backend='sbx'"):
        EvalMetrics(
            task_id="calc_001_operator_precedence",
            sandbox_backend="fake",
            retrieval_mode="none",
            passed=True,
            command_count=1,
            failed_test_runs=0,
            files_touched=1,
            patch_bytes=10,
            policy_violations=0,
            duration_ms=50,
        )


def test_eval_metrics_accept_sbx_backend() -> None:
    metrics = EvalMetrics(
        task_id="calc_001_operator_precedence",
        sandbox_backend="sbx",
        retrieval_mode="repo",
        passed=True,
        command_count=1,
        failed_test_runs=0,
        files_touched=1,
        patch_bytes=10,
        policy_violations=0,
        duration_ms=50,
    )

    assert metrics.sandbox_backend == "sbx"


def test_container_sandbox_backend_does_not_exist() -> None:
    assert not hasattr(agentops.runtime, "ContainerSandboxBackend")
    assert importlib.util.find_spec("agentops.runtime.container_backend") is None
