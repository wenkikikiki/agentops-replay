from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from uuid import UUID

import pytest

from agentops.runtime.sbx_backend import (
    RelativeWorkspacePathError,
    SandboxRemovalError,
    SandboxWorkdirError,
    SbxCommandError,
    SbxCommandOutput,
    SbxSandboxBackend,
    UnknownSandboxError,
)
from agentops.runtime.sbx_diagnostics import SbxDiagnosticError, run_sbx_doctor, run_sbx_smoke


class RecordingSbxRunner:
    WORKDIR_ARG_INDEX = 3

    def __init__(
        self,
        exit_code: int = 0,
        *,
        fail_version: bool = False,
        write_smoke_marker: bool = False,
        fail_create: bool = False,
        fail_exec: bool = False,
        fail_remove: bool = False,
    ) -> None:
        self.exit_code = exit_code
        self.fail_version = fail_version
        self.write_smoke_marker = write_smoke_marker
        self.fail_create = fail_create
        self.fail_exec = fail_exec
        self.fail_remove = fail_remove
        self.calls: list[tuple[list[str], int]] = []

    def run(self, args: Sequence[str], timeout_seconds: int) -> SbxCommandOutput:
        args_list = list(args)
        self.calls.append((args_list, timeout_seconds))
        exit_code = self.exit_code
        stderr = ""
        if self.fail_exec and args_list[:2] == ["sbx", "exec"]:
            exit_code = 1
            stderr = "exec failed"
        if self.fail_version and args_list == ["sbx", "version"]:
            exit_code = 1
            stderr = "version failed"
        if self.fail_create and args_list[:3] == ["sbx", "create", "shell"]:
            exit_code = 1
            stderr = "create failed"
        if self.fail_remove and args_list[:2] == ["sbx", "rm"]:
            exit_code = 1
            stderr = "remove failed"
        if self.write_smoke_marker and args_list[:2] == ["sbx", "exec"]:
            self._write_smoke_marker(args_list)
        return SbxCommandOutput(
            args=args_list,
            stdout=f"{self._cwd_from_args(args_list)}\n",
            stderr=stderr,
            exit_code=exit_code,
            duration_ms=1,
        )

    @staticmethod
    def _cwd_from_args(args: list[str]) -> str:
        if len(args) > RecordingSbxRunner.WORKDIR_ARG_INDEX and args[:3] == ["sbx", "exec", "-w"]:
            return args[RecordingSbxRunner.WORKDIR_ARG_INDEX]
        return ""

    @staticmethod
    def _write_smoke_marker(args: list[str]) -> None:
        if args[-1] == "printf agentops-sbx-smoke > .agentops_sbx_smoke":
            cwd = Path(args[RecordingSbxRunner.WORKDIR_ARG_INDEX])
            (cwd / ".agentops_sbx_smoke").write_text("agentops-sbx-smoke", encoding="utf-8")


def test_sbx_create_builds_exact_command(tmp_path: Path) -> None:
    runner = RecordingSbxRunner()
    backend = SbxSandboxBackend(runner=runner)
    run_id = UUID("00000000-0000-4000-8000-000000000001")
    workspace_path = tmp_path / "workspace"

    handle = backend.create(run_id, workspace_path)

    assert handle.name == f"agentops-{run_id}"
    assert handle.workspace_path == workspace_path
    assert runner.calls == [
        (
            [
                "sbx",
                "create",
                "shell",
                "--name",
                f"agentops-{run_id}",
                "--cpus",
                "2",
                "--memory",
                "4g",
                str(workspace_path),
            ],
            120,
        )
    ]


def test_sbx_create_rejects_relative_workspace_path() -> None:
    backend = SbxSandboxBackend(runner=RecordingSbxRunner())

    with pytest.raises(RelativeWorkspacePathError, match="workspace path must be absolute"):
        backend.create(UUID("00000000-0000-4000-8000-000000000001"), Path("relative/workspace"))


def test_sbx_exec_builds_exact_command(tmp_path: Path) -> None:
    runner = RecordingSbxRunner()
    backend = SbxSandboxBackend(runner=runner)
    run_id = UUID("00000000-0000-4000-8000-000000000001")
    workspace_path = tmp_path / "workspace"
    _ = backend.create(run_id, workspace_path)
    cwd = str(workspace_path / "repo")

    result = backend.exec(f"agentops-{run_id}", ["pytest", "-q"], cwd, timeout_seconds=45)

    assert result.exit_code == 0
    assert result.command == ["pytest", "-q"]
    assert runner.calls[1:] == [
        (
            ["sbx", "exec", "-w", cwd, f"agentops-{run_id}", "bash", "-lc", "pytest -q"],
            45,
        )
    ]


def test_sbx_exec_single_shell_string_preserves_redirection(tmp_path: Path) -> None:
    runner = RecordingSbxRunner()
    backend = SbxSandboxBackend(runner=runner)
    run_id = UUID("00000000-0000-4000-8000-000000000001")
    workspace_path = tmp_path / "workspace"
    _ = backend.create(run_id, workspace_path)
    cwd = str(workspace_path / "repo")

    backend.exec(
        f"agentops-{run_id}",
        ["printf smoke > .agentops_sbx_smoke"],
        cwd,
        timeout_seconds=30,
    )

    assert runner.calls[1][0] == [
        "sbx",
        "exec",
        "-w",
        cwd,
        f"agentops-{run_id}",
        "bash",
        "-lc",
        "printf smoke > .agentops_sbx_smoke",
    ]


def test_sbx_exec_rejects_relative_workdir() -> None:
    backend = SbxSandboxBackend(runner=RecordingSbxRunner())

    with pytest.raises(RelativeWorkspacePathError, match="workspace path must be absolute"):
        backend.exec("agentops-test", ["pwd"], "relative/repo", timeout_seconds=30)


def test_sbx_exec_rejects_unknown_sandbox(tmp_path: Path) -> None:
    backend = SbxSandboxBackend(runner=RecordingSbxRunner())
    cwd = str(tmp_path / "workspace" / "repo")

    with pytest.raises(UnknownSandboxError):
        backend.exec("agentops-test", ["pwd"], cwd, timeout_seconds=30)


def test_sbx_exec_rejects_workdir_outside_created_workspace(tmp_path: Path) -> None:
    backend = SbxSandboxBackend(runner=RecordingSbxRunner())
    run_id = UUID("00000000-0000-4000-8000-000000000001")
    handle = backend.create(run_id, tmp_path / "workspace")

    with pytest.raises(SandboxWorkdirError):
        backend.exec(handle.name, ["pwd"], str(tmp_path / "other" / "repo"), timeout_seconds=30)


def test_sbx_exec_rejects_workdir_traversal_outside_workspace(tmp_path: Path) -> None:
    backend = SbxSandboxBackend(runner=RecordingSbxRunner())
    run_id = UUID("00000000-0000-4000-8000-000000000001")
    handle = backend.create(run_id, tmp_path / "workspace")
    traversal = tmp_path / "workspace" / "repo" / ".." / ".." / "outside"

    with pytest.raises(SandboxWorkdirError):
        backend.exec(handle.name, ["pwd"], str(traversal), timeout_seconds=30)


def test_sbx_remove_builds_exact_command() -> None:
    runner = RecordingSbxRunner()
    backend = SbxSandboxBackend(runner=runner)
    run_id = UUID("00000000-0000-4000-8000-000000000001")
    handle = backend.create(run_id, Path("/tmp/agentops-workspace"))

    backend.remove(handle.name)

    assert runner.calls[-1] == (["sbx", "rm", handle.name], 120)


def test_sbx_remove_rejects_unknown_sandbox() -> None:
    backend = SbxSandboxBackend(runner=RecordingSbxRunner())

    with pytest.raises(SandboxRemovalError):
        backend.remove("agentops-test")


def test_sbx_required_command_failure_raises() -> None:
    backend = SbxSandboxBackend(runner=RecordingSbxRunner(fail_remove=True))
    run_id = UUID("00000000-0000-4000-8000-000000000001")
    handle = backend.create(run_id, Path("/tmp/agentops-workspace"))

    with pytest.raises(SbxCommandError):
        backend.remove(handle.name)


def test_sbx_doctor_runs_version_create_exec_and_remove(tmp_path: Path) -> None:
    runner = RecordingSbxRunner()

    report = run_sbx_doctor(tmp_path, runner=runner)

    assert report.workspace_path.is_absolute()
    assert runner.calls[0] == (["sbx", "version"], 120)
    assert runner.calls[1][0][:5] == ["sbx", "create", "shell", "--name", report.sandbox_name]
    assert runner.calls[2][0] == [
        "sbx",
        "exec",
        "-w",
        str(report.workspace_path / "repo"),
        report.sandbox_name,
        "bash",
        "-lc",
        "pwd",
    ]
    assert runner.calls[3] == (["sbx", "rm", report.sandbox_name], 120)


def test_sbx_doctor_removes_sandbox_after_exec_failure(tmp_path: Path) -> None:
    runner = RecordingSbxRunner(fail_exec=True)

    with pytest.raises(SbxDiagnosticError):
        run_sbx_doctor(tmp_path, runner=runner)

    sandbox_name = runner.calls[1][0][4]
    assert runner.calls[-1] == (["sbx", "rm", sandbox_name], 120)


def test_sbx_doctor_attempts_cleanup_after_create_failure(tmp_path: Path) -> None:
    runner = RecordingSbxRunner(fail_create=True)

    with pytest.raises(SbxDiagnosticError, match="create failed"):
        run_sbx_doctor(tmp_path, runner=runner)

    sandbox_name = runner.calls[1][0][4]
    assert runner.calls[-1] == (["sbx", "rm", sandbox_name], 120)


def test_sbx_doctor_does_not_cleanup_when_version_fails_before_create(tmp_path: Path) -> None:
    runner = RecordingSbxRunner(fail_version=True)

    with pytest.raises(SbxDiagnosticError, match="version failed"):
        run_sbx_doctor(tmp_path, runner=runner)

    assert runner.calls == [(["sbx", "version"], 120)]


def test_sbx_doctor_wraps_cleanup_failure(tmp_path: Path) -> None:
    runner = RecordingSbxRunner(fail_remove=True)

    with pytest.raises(SbxDiagnosticError, match="cleanup failed"):
        run_sbx_doctor(tmp_path, runner=runner)


def test_sbx_doctor_preserves_original_failure_when_cleanup_also_fails(tmp_path: Path) -> None:
    runner = RecordingSbxRunner(fail_exec=True, fail_remove=True)

    with pytest.raises(SbxDiagnosticError, match="sbx exec failed") as exc_info:
        run_sbx_doctor(tmp_path, runner=runner)

    assert "Cleanup also failed" in exc_info.value.__notes__[0]


def test_sbx_doctor_rejects_non_sbx_backend(tmp_path: Path) -> None:
    with pytest.raises(SbxDiagnosticError, match="requires sandbox backend 'sbx'"):
        run_sbx_doctor(tmp_path, runner=RecordingSbxRunner(), backend_name="fake")


def test_sbx_smoke_uses_per_run_workspace_and_removes_sandbox(tmp_path: Path) -> None:
    runner = RecordingSbxRunner(write_smoke_marker=True)

    report = run_sbx_smoke(tmp_path, runner=runner)

    assert (
        report.workspace_repo_path
        == tmp_path / ".agentops" / "runs" / str(report.run_id) / "workspace" / "repo"
    )
    assert runner.calls[0][0][:5] == ["sbx", "create", "shell", "--name", report.sandbox_name]
    assert runner.calls[-1] == (["sbx", "rm", report.sandbox_name], 120)
    assert report.smoke_file.read_text(encoding="utf-8") == "agentops-sbx-smoke"


def test_sbx_smoke_rejects_missing_host_marker(tmp_path: Path) -> None:
    runner = RecordingSbxRunner(write_smoke_marker=False)

    with pytest.raises(SbxDiagnosticError, match="marker was not written"):
        run_sbx_smoke(tmp_path, runner=runner)


def test_sbx_smoke_wraps_create_failure_and_attempts_cleanup(tmp_path: Path) -> None:
    runner = RecordingSbxRunner(fail_create=True)

    with pytest.raises(SbxDiagnosticError, match="create failed"):
        run_sbx_smoke(tmp_path, runner=runner)

    sandbox_name = runner.calls[0][0][4]
    assert runner.calls[-1] == (["sbx", "rm", sandbox_name], 120)


def test_source_contains_no_docker_fallback_backend_or_commands() -> None:
    source_root = Path("src")
    source_text = "\n".join(path.read_text(encoding="utf-8") for path in source_root.rglob("*.py"))

    assert "ContainerSandboxBackend" not in source_text
    assert "docker run" not in source_text
    assert "/var/run/docker.sock" not in source_text
