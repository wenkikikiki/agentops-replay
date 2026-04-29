from __future__ import annotations

import shlex

# Bandit suppression rationale: subprocess is required to invoke the sbx CLI with shell disabled.
import subprocess  # nosec B404
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Protocol
from uuid import UUID

from agentops.runtime.command_result import CommandResult
from agentops.runtime.sandbox_backend import SandboxHandle

SBX_COMMAND_TIMEOUT_SECONDS = 120
SBX_TIMEOUT_EXIT_CODE = 124


@dataclass(frozen=True)
class SbxCommandOutput:
    args: list[str]
    stdout: str
    stderr: str
    exit_code: int
    duration_ms: int
    timed_out: bool = False


class SbxCommandRunner(Protocol):
    def run(self, args: Sequence[str], timeout_seconds: int) -> SbxCommandOutput: ...


class SbxBackendError(RuntimeError):
    pass


class SbxExecutableNotFoundError(SbxBackendError):
    def __init__(self) -> None:
        super().__init__("sbx executable was not found on PATH")


class RelativeWorkspacePathError(SbxBackendError):
    def __init__(self, workspace_path: Path) -> None:
        super().__init__(f"workspace path must be absolute: {workspace_path}")
        self.workspace_path = workspace_path


class UnknownSandboxError(SbxBackendError):
    def __init__(self, sandbox_name: str) -> None:
        super().__init__(f"unknown sbx sandbox: {sandbox_name}")
        self.sandbox_name = sandbox_name


class SandboxRemovalError(SbxBackendError):
    def __init__(self, sandbox_name: str) -> None:
        super().__init__(f"cannot remove unknown sbx sandbox: {sandbox_name}")
        self.sandbox_name = sandbox_name


class SandboxWorkdirError(SbxBackendError):
    def __init__(self, sandbox_name: str, cwd: Path, workspace_repo: Path) -> None:
        super().__init__(
            f"workdir for {sandbox_name} must be inside the sandbox workspace repo: "
            f"{cwd} is outside {workspace_repo}"
        )
        self.sandbox_name = sandbox_name
        self.cwd = cwd
        self.workspace_repo = workspace_repo


class SbxCommandError(SbxBackendError):
    def __init__(self, output: SbxCommandOutput) -> None:
        command = shlex.join(output.args)
        super().__init__(
            f"sbx command failed with exit code {output.exit_code}: {command}\n"
            f"stdout: {output.stdout}\nstderr: {output.stderr}"
        )
        self.output = output


class SubprocessSbxCommandRunner:
    def run(self, args: Sequence[str], timeout_seconds: int) -> SbxCommandOutput:
        started_at = monotonic()
        args_list = list(args)
        try:
            # Bandit suppression rationale: argv is constructed here and shell stays disabled.
            completed = subprocess.run(  # nosec B603
                args_list,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except FileNotFoundError as exc:
            raise SbxExecutableNotFoundError() from exc
        except subprocess.TimeoutExpired as exc:
            return SbxCommandOutput(
                args=args_list,
                stdout=_coerce_output(exc.stdout),
                stderr=_coerce_output(exc.stderr),
                exit_code=SBX_TIMEOUT_EXIT_CODE,
                duration_ms=_duration_ms(started_at),
                timed_out=True,
            )
        return SbxCommandOutput(
            args=args_list,
            stdout=completed.stdout,
            stderr=completed.stderr,
            exit_code=completed.returncode,
            duration_ms=_duration_ms(started_at),
        )


class SbxSandboxBackend:
    name = "sbx"

    def __init__(self, runner: SbxCommandRunner | None = None) -> None:
        self.runner = runner if runner is not None else SubprocessSbxCommandRunner()
        self.handles: dict[str, SandboxHandle] = {}

    def create(self, run_id: UUID, workspace_path: Path) -> SandboxHandle:
        workspace_path = self._absolute_path(workspace_path)
        sandbox_name = self.sandbox_name(run_id)
        self._run_required(
            [
                "sbx",
                "create",
                "shell",
                "--name",
                sandbox_name,
                "--cpus",
                "2",
                "--memory",
                "4g",
                str(workspace_path),
            ],
            timeout_seconds=SBX_COMMAND_TIMEOUT_SECONDS,
        )
        handle = SandboxHandle(name=sandbox_name, run_id=run_id, workspace_path=workspace_path)
        self.handles[sandbox_name] = handle
        return handle

    def exec(
        self,
        sandbox_name: str,
        command: list[str],
        cwd: str,
        timeout_seconds: int,
    ) -> CommandResult:
        cwd_path = self._absolute_path(Path(cwd))
        self._validate_sandbox_workdir(sandbox_name, cwd_path)
        output = self.runner.run(
            [
                "sbx",
                "exec",
                "-w",
                str(cwd_path),
                sandbox_name,
                "bash",
                "-lc",
                self._shell_command(command),
            ],
            timeout_seconds=timeout_seconds,
        )
        return CommandResult(
            command=command,
            cwd=str(cwd_path),
            stdout=output.stdout,
            stderr=output.stderr,
            exit_code=output.exit_code,
            duration_ms=output.duration_ms,
            timeout_seconds=timeout_seconds,
            timed_out=output.timed_out,
        )

    def stop(self, sandbox_name: str) -> None:
        _ = sandbox_name

    def remove(self, sandbox_name: str) -> None:
        if sandbox_name not in self.handles:
            raise SandboxRemovalError(sandbox_name)
        try:
            self._run_required(
                ["sbx", "rm", sandbox_name],
                timeout_seconds=SBX_COMMAND_TIMEOUT_SECONDS,
            )
        finally:
            self.handles.pop(sandbox_name, None)

    @staticmethod
    def sandbox_name(run_id: UUID) -> str:
        return f"agentops-{run_id}"

    def _run_required(self, args: list[str], timeout_seconds: int) -> SbxCommandOutput:
        output = self.runner.run(args, timeout_seconds)
        if output.exit_code != 0:
            raise SbxCommandError(output)
        return output

    def _validate_sandbox_workdir(self, sandbox_name: str, cwd: Path) -> None:
        handle = self.handles.get(sandbox_name)
        if handle is None:
            raise UnknownSandboxError(sandbox_name)
        workspace_repo = (handle.workspace_path / "repo").resolve(strict=False)
        resolved_cwd = cwd.resolve(strict=False)
        if not _is_relative_to(resolved_cwd, workspace_repo):
            raise SandboxWorkdirError(sandbox_name, resolved_cwd, workspace_repo)

    @staticmethod
    def _absolute_path(path: Path) -> Path:
        if not path.is_absolute():
            raise RelativeWorkspacePathError(path)
        return path.resolve(strict=False)

    @staticmethod
    def _shell_command(command: list[str]) -> str:
        if len(command) == 1:
            return command[0]
        return shlex.join(command)


def _duration_ms(started_at: float) -> int:
    return max(0, int((monotonic() - started_at) * 1000))


def _coerce_output(output: bytes | str | None) -> str:
    if output is None:
        return ""
    if isinstance(output, bytes):
        return output.decode(errors="replace")
    return output


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True
