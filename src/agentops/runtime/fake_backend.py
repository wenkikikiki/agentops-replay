from __future__ import annotations

from pathlib import Path
from uuid import UUID

from agentops.runtime.command_result import CommandResult
from agentops.runtime.sandbox_backend import SandboxHandle


class FakeSandboxBackend:
    name = "fake"

    def __init__(self) -> None:
        self.handles: dict[str, SandboxHandle] = {}
        self.commands: list[list[str]] = []
        self.stopped: list[str] = []
        self.removed: list[str] = []

    def create(self, run_id: UUID, workspace_path: Path) -> SandboxHandle:
        handle = SandboxHandle(
            name=f"agentops-fake-{run_id}",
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
        if sandbox_name not in self.handles:
            msg = f"unknown fake sandbox: {sandbox_name}"
            raise ValueError(msg)
        self.commands.append(command)
        return CommandResult(
            command=command,
            cwd=cwd,
            stdout="",
            stderr="",
            exit_code=0,
            duration_ms=0,
            timeout_seconds=timeout_seconds,
        )

    def stop(self, sandbox_name: str) -> None:
        self.stopped.append(sandbox_name)

    def remove(self, sandbox_name: str) -> None:
        self.removed.append(sandbox_name)
        self.handles.pop(sandbox_name, None)
