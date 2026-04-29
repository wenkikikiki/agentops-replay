from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from uuid import UUID

from agentops.runtime.command_result import CommandResult


@dataclass(frozen=True)
class SandboxHandle:
    name: str
    run_id: UUID
    workspace_path: Path


class SandboxBackend(Protocol):
    name: str

    def create(self, run_id: UUID, workspace_path: Path) -> SandboxHandle: ...

    def exec(
        self,
        sandbox_name: str,
        command: list[str],
        cwd: str,
        timeout_seconds: int,
    ) -> CommandResult: ...

    def stop(self, sandbox_name: str) -> None: ...

    def remove(self, sandbox_name: str) -> None: ...
