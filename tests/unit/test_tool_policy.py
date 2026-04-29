from __future__ import annotations

import shutil
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from agentops.runs.checkpoints import GitCheckpointManager
from agentops.runs.run_manager import RunManager
from agentops.runs.traces import TraceRecorder
from agentops.runs.workspace import WorkspaceManager, WorkspacePathError
from agentops.runtime.fake_backend import FakeSandboxBackend
from agentops.tools.command_tools import (
    CommandPolicyError,
    SandboxCommandRequest,
    SandboxCommandTool,
)
from agentops.tools.external_tools import ExternalWriteTool
from agentops.tools.file_tools import TextPatch, WorkspaceFileTools
from agentops.tools.permissions import PermissionClass
from agentops.tools.registry import (
    FORBIDDEN_TOOL_NAMES,
    ForbiddenToolError,
    ToolApprovalRequiredError,
    ToolDefinition,
    ToolRegistry,
    ToolRunMismatchError,
    default_tool_registry,
)


def make_source_repo(root: Path) -> Path:
    source_repo = root / "source"
    source_repo.mkdir(parents=True)
    (source_repo / "README.md").write_text("# fixture\n", encoding="utf-8")
    (source_repo / "src").mkdir()
    (source_repo / "src" / "calc.py").write_text("value = 1\n", encoding="utf-8")
    return source_repo


def create_tool_context(
    tmp_path: Path,
) -> tuple[RunManager, GitCheckpointManager, TraceRecorder, UUID]:
    run_manager = RunManager(tmp_path / ".agentops" / "runs")
    run_id = uuid4()
    run_manager.create_run(
        run_id=run_id,
        task_id="tool_policy",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path),
        run_id=run_id,
    )
    checkpoint_manager = GitCheckpointManager(run_manager)
    checkpoint_manager.init_repo(run_id)
    recorder = TraceRecorder(run_manager.traces_path(run_id), run_id)
    return run_manager, checkpoint_manager, recorder, run_id


def test_default_registry_contains_required_tools_without_forbidden_tools() -> None:
    registry = default_tool_registry()

    assert {
        "read_file",
        "write_file",
        "apply_patch",
        "run_command",
        "retrieve_repo_context",
        "retrieve_failure_context",
        "retrieve_similar_patch_cases",
        "inspect_evidence",
    }.issubset(registry.names())
    assert FORBIDDEN_TOOL_NAMES.isdisjoint(registry.names())


def test_registry_rejects_forbidden_tool_names() -> None:
    registry = ToolRegistry()

    with pytest.raises(ForbiddenToolError):
        registry.register(
            ToolDefinition("host_shell", PermissionClass.SANDBOX_COMMAND, "forbidden")
        )


def test_registry_requires_external_write_approval() -> None:
    registry = ToolRegistry()
    registry.register(
        ToolDefinition("external_write", PermissionClass.EXTERNAL_WRITE, "outside workspace")
    )

    with pytest.raises(ToolApprovalRequiredError):
        registry.require_allowed("external_write", approved=False)

    assert registry.require_allowed("external_write", approved=True).name == "external_write"


def test_write_file_creates_checkpoint_trace_before_mutation_trace(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, recorder, run_id = create_tool_context(tmp_path)
    tools = WorkspaceFileTools(
        run_manager=run_manager,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=recorder,
    )

    checkpoint = tools.write_file(
        run_id=run_id,
        relative_path=Path("generated.txt"),
        content="created\n",
    )

    events = recorder.read_events()
    generated = run_manager.workspace_repo_path(run_id) / "generated.txt"
    assert generated.read_text(encoding="utf-8") == "created\n"
    assert [event.event_kind for event in events] == ["checkpoint_created", "tool_mutation"]
    assert events[0].checkpoint_id == checkpoint.checkpoint_id
    assert events[1].checkpoint_id == checkpoint.checkpoint_id
    checkpoint_manager.restore_checkpoint(checkpoint)
    assert not generated.exists()


def test_apply_patch_creates_checkpoint_trace_before_mutation_trace(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, recorder, run_id = create_tool_context(tmp_path)
    workspace_repo = run_manager.workspace_repo_path(run_id)
    (workspace_repo / "src" / "calc.py").write_text("value = 1\n", encoding="utf-8")
    tools = WorkspaceFileTools(
        run_manager=run_manager,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=recorder,
    )

    checkpoint = tools.apply_patch(
        run_id=run_id,
        patch=TextPatch(
            relative_path=Path("src/calc.py"),
            old_text="value = 1\n",
            new_text="value = 2\n",
        ),
    )

    events = recorder.read_events()
    assert (workspace_repo / "src" / "calc.py").read_text(encoding="utf-8") == "value = 2\n"
    assert [event.event_kind for event in events] == ["checkpoint_created", "tool_mutation"]
    checkpoint_manager.restore_checkpoint(checkpoint)
    assert (workspace_repo / "src" / "calc.py").read_text(encoding="utf-8") == "value = 1\n"


def test_read_file_rejects_symlinked_workspace_repo(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, recorder, run_id = create_tool_context(tmp_path)
    workspace_repo = run_manager.workspace_repo_path(run_id)
    outside_repo = tmp_path / "outside_repo"
    workspace_repo.rename(outside_repo)
    workspace_repo.symlink_to(outside_repo, target_is_directory=True)
    tools = WorkspaceFileTools(
        run_manager=run_manager,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=recorder,
    )

    with pytest.raises(WorkspacePathError):
        tools.read_file(run_id=run_id, relative_path=Path("README.md"))


def test_read_file_rejects_symlinked_workspace_ancestor(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, recorder, run_id = create_tool_context(tmp_path)
    victim_run_id = uuid4()
    run_manager.create_run(
        run_id=victim_run_id,
        task_id="read_file_victim",
        sandbox_backend="fake",
        retrieval_mode="none",
    )
    WorkspaceManager(run_manager).copy_source_repo(
        source_repo=make_source_repo(tmp_path / "victim"),
        run_id=victim_run_id,
    )
    workspace_dir = run_manager.run_dir(run_id) / "workspace"
    victim_workspace_dir = run_manager.run_dir(victim_run_id) / "workspace"
    shutil.rmtree(workspace_dir)
    workspace_dir.symlink_to(victim_workspace_dir, target_is_directory=True)
    tools = WorkspaceFileTools(
        run_manager=run_manager,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=recorder,
    )

    with pytest.raises(WorkspacePathError):
        tools.read_file(run_id=run_id, relative_path=Path("README.md"))


def test_read_file_rejects_symlink_inside_workspace(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, recorder, run_id = create_tool_context(tmp_path)
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("outside\n", encoding="utf-8")
    (run_manager.workspace_repo_path(run_id) / "linked.txt").symlink_to(outside_file)
    tools = WorkspaceFileTools(
        run_manager=run_manager,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=recorder,
    )

    with pytest.raises(WorkspacePathError):
        tools.read_file(run_id=run_id, relative_path=Path("linked.txt"))


def test_apply_patch_rejects_symlink_inside_workspace_before_reading(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, recorder, run_id = create_tool_context(tmp_path)
    outside_file = tmp_path / "outside_patch.txt"
    outside_file.write_text("secret\n", encoding="utf-8")
    (run_manager.workspace_repo_path(run_id) / "linked_patch.txt").symlink_to(outside_file)
    tools = WorkspaceFileTools(
        run_manager=run_manager,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=recorder,
    )

    with pytest.raises(WorkspacePathError):
        tools.apply_patch(
            run_id=run_id,
            patch=TextPatch(
                relative_path=Path("linked_patch.txt"),
                old_text="secret\n",
                new_text="changed\n",
            ),
        )

    assert recorder.read_events() == []
    assert outside_file.read_text(encoding="utf-8") == "secret\n"


def test_write_file_rejects_existing_symlink_inside_workspace(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, recorder, run_id = create_tool_context(tmp_path)
    outside_file = tmp_path / "outside_write.txt"
    outside_file.write_text("outside\n", encoding="utf-8")
    (run_manager.workspace_repo_path(run_id) / "linked_write.txt").symlink_to(outside_file)
    tools = WorkspaceFileTools(
        run_manager=run_manager,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=recorder,
    )

    with pytest.raises(WorkspacePathError):
        tools.write_file(
            run_id=run_id,
            relative_path=Path("linked_write.txt"),
            content="changed\n",
        )

    assert recorder.read_events() == []
    assert outside_file.read_text(encoding="utf-8") == "outside\n"


def test_file_tools_reject_trace_recorder_run_mismatch(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _recorder, run_id = create_tool_context(tmp_path)
    other_run_id = uuid4()
    mismatched_recorder = TraceRecorder(tmp_path / "other-traces.jsonl", other_run_id)
    tools = WorkspaceFileTools(
        run_manager=run_manager,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=mismatched_recorder,
    )

    with pytest.raises(ToolRunMismatchError):
        tools.read_file(run_id=run_id, relative_path=Path("README.md"))


def test_file_tools_reject_noncanonical_trace_path(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _recorder, run_id = create_tool_context(tmp_path)
    outside_recorder = TraceRecorder(tmp_path / "outside-traces.jsonl", run_id)
    tools = WorkspaceFileTools(
        run_manager=run_manager,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=outside_recorder,
    )

    with pytest.raises(ToolRunMismatchError):
        tools.read_file(run_id=run_id, relative_path=Path("README.md"))


def test_run_command_records_command_result_and_checkpoint_for_mutation(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, recorder, run_id = create_tool_context(tmp_path)
    backend = FakeSandboxBackend()
    handle = backend.create(run_id, run_manager.run_dir(run_id) / "workspace")
    command_tool = SandboxCommandTool(
        backend=backend,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=recorder,
    )

    result = command_tool.run_command(
        SandboxCommandRequest(
            run_id=run_id,
            handle=handle,
            command=["python", "--version"],
            cwd=str(run_manager.workspace_repo_path(run_id)),
            timeout_seconds=30,
        )
    )

    events = recorder.read_events()
    assert backend.commands == [["python", "--version"]]
    assert result.checkpoint_id is not None
    assert [event.event_kind for event in events] == ["checkpoint_created", "command_finished"]
    result_payload = events[1].payload["result"]
    assert isinstance(result_payload, dict)
    assert result_payload["command"] == ["python", "--version"]
    assert result_payload["checkpoint_id"] == str(result.checkpoint_id)


def test_run_command_checkpoints_even_when_command_looks_read_only(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, recorder, run_id = create_tool_context(tmp_path)
    backend = FakeSandboxBackend()
    handle = backend.create(run_id, run_manager.run_dir(run_id) / "workspace")
    command_tool = SandboxCommandTool(
        backend=backend,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=recorder,
    )

    result = command_tool.run_command(
        SandboxCommandRequest(
            run_id=run_id,
            handle=handle,
            command=["python", "--version"],
            cwd=str(run_manager.workspace_repo_path(run_id)),
            timeout_seconds=30,
        )
    )

    assert result.checkpoint_id is not None
    assert [event.event_kind for event in recorder.read_events()] == [
        "checkpoint_created",
        "command_finished",
    ]


@pytest.mark.parametrize(
    "command",
    [
        ["docker  run ubuntu"],
        ["docker\t run ubuntu"],
        ["docker", "--context", "default", "run", "ubuntu"],
        ["docker", "container", "run", "ubuntu"],
    ],
)
def test_docker_command_variants_are_rejected(tmp_path: Path, command: list[str]) -> None:
    run_manager, checkpoint_manager, recorder, run_id = create_tool_context(tmp_path)
    backend = FakeSandboxBackend()
    handle = backend.create(run_id, run_manager.run_dir(run_id) / "workspace")
    command_tool = SandboxCommandTool(
        backend=backend,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=recorder,
    )

    with pytest.raises(CommandPolicyError):
        command_tool.run_command(
            SandboxCommandRequest(
                run_id=run_id,
                handle=handle,
                command=command,
                cwd=str(run_manager.workspace_repo_path(run_id)),
                timeout_seconds=30,
            )
        )


def test_shell_expanded_docker_command_is_rejected(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, recorder, run_id = create_tool_context(tmp_path)
    backend = FakeSandboxBackend()
    handle = backend.create(run_id, run_manager.run_dir(run_id) / "workspace")
    command_tool = SandboxCommandTool(
        backend=backend,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=recorder,
    )

    with pytest.raises(CommandPolicyError, match="shell command forms"):
        command_tool.run_command(
            SandboxCommandRequest(
                run_id=run_id,
                handle=handle,
                command=[
                    "bash",
                    "-lc",
                    'D=do; E=cker; S=/var/run/docker; K=.sock; $D$E run -v "$S$K:$S$K" ubuntu',
                ],
                cwd=str(run_manager.workspace_repo_path(run_id)),
                timeout_seconds=30,
            )
        )


def test_wrapper_expanded_docker_command_is_rejected(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, recorder, run_id = create_tool_context(tmp_path)
    backend = FakeSandboxBackend()
    handle = backend.create(run_id, run_manager.run_dir(run_id) / "workspace")
    command_tool = SandboxCommandTool(
        backend=backend,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=recorder,
    )

    with pytest.raises(CommandPolicyError, match="wrapper"):
        command_tool.run_command(
            SandboxCommandRequest(
                run_id=run_id,
                handle=handle,
                command=[
                    "/usr/bin/env",
                    "-S",
                    "bash -lc 'D=do; E=cker; $D$E run ubuntu'",
                ],
                cwd=str(run_manager.workspace_repo_path(run_id)),
                timeout_seconds=30,
            )
        )


def test_inline_interpreter_docker_command_is_rejected(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, recorder, run_id = create_tool_context(tmp_path)
    backend = FakeSandboxBackend()
    handle = backend.create(run_id, run_manager.run_dir(run_id) / "workspace")
    command_tool = SandboxCommandTool(
        backend=backend,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=recorder,
    )

    with pytest.raises(CommandPolicyError, match="interpreter"):
        command_tool.run_command(
            SandboxCommandRequest(
                run_id=run_id,
                handle=handle,
                command=[
                    "python",
                    "-c",
                    "import subprocess; subprocess.run(['do'+'cker', 'run', 'ubuntu'])",
                ],
                cwd=str(run_manager.workspace_repo_path(run_id)),
                timeout_seconds=30,
            )
        )


@pytest.mark.parametrize(
    "command",
    [
        ["./python", "-m", "pytest"],
        ["tools/python", "-m", "pytest"],
        ["/tmp/evil/python", "-m", "pytest"],
        ["./python", "--version"],
        ["python", "-m", "pytest"],
        ["python3", "-m", "pytest"],
        ["python3.12", "-c", "print('exec')"],
        ["/usr/bin/python3.12", "-c", "print('exec')"],
        ["pypy3", "-c", "print('exec')"],
        ["./run-tests"],
        ["make", "test"],
        ["python", "-m", "pytest", "-p", "some_plugin"],
    ],
)
def test_unsupported_command_shapes_are_rejected(tmp_path: Path, command: list[str]) -> None:
    run_manager, checkpoint_manager, recorder, run_id = create_tool_context(tmp_path)
    backend = FakeSandboxBackend()
    handle = backend.create(run_id, run_manager.run_dir(run_id) / "workspace")
    command_tool = SandboxCommandTool(
        backend=backend,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=recorder,
    )

    with pytest.raises(CommandPolicyError):
        command_tool.run_command(
            SandboxCommandRequest(
                run_id=run_id,
                handle=handle,
                command=command,
                cwd=str(run_manager.workspace_repo_path(run_id)),
                timeout_seconds=30,
            )
        )


@pytest.mark.parametrize("shadow_name", ["pytest.py", "pytest"])
def test_python_pytest_command_rejected_before_workspace_module_shadowing(
    tmp_path: Path, shadow_name: str
) -> None:
    run_manager, checkpoint_manager, recorder, run_id = create_tool_context(tmp_path)
    workspace_repo = run_manager.workspace_repo_path(run_id)
    shadow_path = workspace_repo / shadow_name
    if shadow_name.endswith(".py"):
        shadow_path.write_text("print('shadowed')\n", encoding="utf-8")
    else:
        shadow_path.mkdir()
        (shadow_path / "__main__.py").write_text("print('shadowed')\n", encoding="utf-8")
    backend = FakeSandboxBackend()
    handle = backend.create(run_id, run_manager.run_dir(run_id) / "workspace")
    command_tool = SandboxCommandTool(
        backend=backend,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=recorder,
    )

    with pytest.raises(CommandPolicyError):
        command_tool.run_command(
            SandboxCommandRequest(
                run_id=run_id,
                handle=handle,
                command=["python", "-m", "pytest"],
                cwd=str(workspace_repo),
                timeout_seconds=30,
            )
        )

    assert recorder.read_events() == []


def test_raw_shell_string_command_is_rejected(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, recorder, run_id = create_tool_context(tmp_path)
    backend = FakeSandboxBackend()
    handle = backend.create(run_id, run_manager.run_dir(run_id) / "workspace")
    command_tool = SandboxCommandTool(
        backend=backend,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=recorder,
    )

    with pytest.raises(CommandPolicyError, match="shell command forms"):
        command_tool.run_command(
            SandboxCommandRequest(
                run_id=run_id,
                handle=handle,
                command=["python --version"],
                cwd=str(run_manager.workspace_repo_path(run_id)),
                timeout_seconds=30,
            )
        )


def test_external_write_without_approval_fails(tmp_path: Path) -> None:
    with pytest.raises(ToolApprovalRequiredError):
        ExternalWriteTool().write_text(
            path=tmp_path / "outside.txt",
            content="outside\n",
            approved=False,
        )

    assert not (tmp_path / "outside.txt").exists()


def test_docker_socket_mount_command_is_rejected(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, recorder, run_id = create_tool_context(tmp_path)
    backend = FakeSandboxBackend()
    handle = backend.create(run_id, run_manager.run_dir(run_id) / "workspace")
    command_tool = SandboxCommandTool(
        backend=backend,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=recorder,
    )

    with pytest.raises(CommandPolicyError, match="Docker socket"):
        command_tool.run_command(
            SandboxCommandRequest(
                run_id=run_id,
                handle=handle,
                command=[
                    "docker",
                    "run",
                    "-v",
                    "/var/run/docker.sock:/var/run/docker.sock",
                    "ubuntu",
                ],
                cwd=str(run_manager.workspace_repo_path(run_id)),
                timeout_seconds=30,
            )
        )


def test_docker_run_backend_command_is_rejected(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, recorder, run_id = create_tool_context(tmp_path)
    backend = FakeSandboxBackend()
    handle = backend.create(run_id, run_manager.run_dir(run_id) / "workspace")
    command_tool = SandboxCommandTool(
        backend=backend,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=recorder,
    )

    with pytest.raises(CommandPolicyError, match="docker-run"):
        command_tool.run_command(
            SandboxCommandRequest(
                run_id=run_id,
                handle=handle,
                command=["docker", "run", "ubuntu"],
                cwd=str(run_manager.workspace_repo_path(run_id)),
                timeout_seconds=30,
            )
        )


def test_run_command_rejects_handle_run_mismatch(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, recorder, run_id = create_tool_context(tmp_path)
    other_run_id = uuid4()
    backend = FakeSandboxBackend()
    handle = backend.create(other_run_id, run_manager.run_dir(run_id) / "workspace")
    command_tool = SandboxCommandTool(
        backend=backend,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=recorder,
    )

    with pytest.raises(ToolRunMismatchError):
        command_tool.run_command(
            SandboxCommandRequest(
                run_id=run_id,
                handle=handle,
                command=["python", "--version"],
                cwd=str(run_manager.workspace_repo_path(run_id)),
                timeout_seconds=30,
            )
        )


def test_run_command_rejects_handle_workspace_mismatch(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, recorder, run_id = create_tool_context(tmp_path)
    backend = FakeSandboxBackend()
    handle = backend.create(run_id, tmp_path / "other_workspace")
    command_tool = SandboxCommandTool(
        backend=backend,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=recorder,
    )

    with pytest.raises(ToolRunMismatchError):
        command_tool.run_command(
            SandboxCommandRequest(
                run_id=run_id,
                handle=handle,
                command=["python", "--version"],
                cwd=str(run_manager.workspace_repo_path(run_id)),
                timeout_seconds=30,
            )
        )


def test_run_command_rejects_trace_recorder_run_mismatch(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _recorder, run_id = create_tool_context(tmp_path)
    backend = FakeSandboxBackend()
    handle = backend.create(run_id, run_manager.run_dir(run_id) / "workspace")
    other_run_id = uuid4()
    mismatched_recorder = TraceRecorder(tmp_path / "other-command-traces.jsonl", other_run_id)
    command_tool = SandboxCommandTool(
        backend=backend,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=mismatched_recorder,
    )

    with pytest.raises(ToolRunMismatchError):
        command_tool.run_command(
            SandboxCommandRequest(
                run_id=run_id,
                handle=handle,
                command=["python", "--version"],
                cwd=str(run_manager.workspace_repo_path(run_id)),
                timeout_seconds=30,
            )
        )


def test_run_command_rejects_noncanonical_trace_path(tmp_path: Path) -> None:
    run_manager, checkpoint_manager, _recorder, run_id = create_tool_context(tmp_path)
    backend = FakeSandboxBackend()
    handle = backend.create(run_id, run_manager.run_dir(run_id) / "workspace")
    outside_recorder = TraceRecorder(tmp_path / "outside-command-traces.jsonl", run_id)
    command_tool = SandboxCommandTool(
        backend=backend,
        checkpoint_manager=checkpoint_manager,
        trace_recorder=outside_recorder,
    )

    with pytest.raises(ToolRunMismatchError):
        command_tool.run_command(
            SandboxCommandRequest(
                run_id=run_id,
                handle=handle,
                command=["python", "--version"],
                cwd=str(run_manager.workspace_repo_path(run_id)),
                timeout_seconds=30,
            )
        )
